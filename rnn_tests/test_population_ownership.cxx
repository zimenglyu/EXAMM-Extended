#include <cstdlib>
#include <iostream>
#include <memory>

#include "common/log.hxx"
#include "examm/island_speciation_strategy.hxx"
#include "examm/species.hxx"
#include "rnn/generate_nn.hxx"

namespace {
using std::unique_ptr;

void require(bool condition, const string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

// Use the same topology throughout. A better score forces duplicate replacement,
// and single-member islands make it easy to trigger repeated extinction.
void check_repopulation(RNN_Genome* seed, const string& method) {
    minstd_rand0 generator(42);
    uniform_real_distribution<double> uniform(0, 1);
    int crossovers = 0;
    function<void(int32_t, RNN_Genome*)> mutate = [](int32_t, RNN_Genome*) {};
    function<RNN_Genome*(RNN_Genome*, RNN_Genome*)> crossover = [&](RNN_Genome* a, RNN_Genome* b) {
        require(a != b && a->get_group_id() != b->get_group_id(), "expected two distinct donor islands");
        ++crossovers;
        return a->copy();
    };

    unique_ptr<SpeciationStrategy> strategy(new IslandSpeciationStrategy(
        5, 1, 1.0, 0.0, 0.0, seed, "EraseWorst", method, 20, 1, 1, 500, true, false, false, "", 0, false
    ));
    strategy->initialize_population(mutate);
    for (int i = 0; i < 400; ++i) {
        unique_ptr<RNN_Genome> candidate(strategy->generate_genome(uniform, generator, mutate, crossover));
        vector<double> weights;
        candidate->get_weights(weights);
        candidate->set_best_parameters(weights);
        const double score = 500 - i;
        candidate->set_validation_metrics({score, score});
        strategy->insert_genome(candidate.get());
        const auto id = candidate->get_generation_id();
        candidate.reset();
        require(strategy->get_global_best_genome()->get_generation_id() == id, method + " lost the best genome");
    }
    const bool uses_parents = method == "bestParents" || method == "randomParents";
    require(uses_parents ? crossovers > 1 : crossovers == 0, "unexpected crossover count in " + method);
}

void check_species_pruning(RNN_Genome* seed) {
    Species species(0);
    for (int id = 1; id <= 16; ++id) {
        seed->set_generation_id(id);
        const double score = id == 16 ? 100 : 1;
        seed->set_validation_metrics({score, score});
        species.insert_genome(seed);
    }
    function<double(RNN_Genome*, RNN_Genome*)> distance = [](RNN_Genome*, RNN_Genome*) { return 0.0; };
    species.fitness_sharing_remove(1.0, distance);
    require(species.size() == 15, "expected to remove only the fitness outlier");
    require(species.get_latested_genome()->get_generation_id() == 15, "incorrect species representative");
    species.erase_species();
    require(species.size() == 0 && species.get_latested_genome() == nullptr, "species retained a member");
    species.insert_genome(seed);
}
}  // namespace

int main() {
    const vector<string> args{"test",
                              "--std_message_level",
                              "NONE",
                              "--file_message_level",
                              "NONE",
                              "--output_directory",
                              "population_test_logs"};
    Log::initialize(args);
    Log::set_id("population");
    WeightRules rules(args);
    vector<string> inputs{"x"}, outputs{"y"};
    unique_ptr<RNN_Genome> seed(create_ff(inputs, 0, 0, outputs, 0, &rules));
    seed->initialize_randomly();
    seed->set_best_parameters(seed->get_initial_parameters());
    for (const char* method : {"bestGenome", "bestIsland", "bestParents", "randomParents"}) {
        check_repopulation(seed.get(), method);
    }
    check_species_pruning(seed.get());
    Log::release_id("population");
}
