#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>

#include "common/log.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/rnn_genome.hxx"
#include "time_series/time_series.hxx"

namespace {
using std::unique_ptr;
using Series = vector<vector<double>>;

void check(bool condition, const string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

void close_to(double actual, double expected, double tolerance = 1e-12) {
    check(
        std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
        "expected " + std::to_string(expected) + ", got " + std::to_string(actual)
    );
}

void check_forward_and_backward(RNN_Genome& genome, const Series& inputs, const Series& targets) {
    vector<double> weights;
    genome.get_weights(weights);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = -0.23 + 0.071 * i;
    }
    genome.set_initial_parameters(weights);
    genome.set_best_parameters(weights);
    unique_ptr<RNN> network(genome.get_rnn());
    vector<double> gradient;
    double reported = 0;
    network->get_analytic_gradient(weights, inputs, targets, reported, gradient, false, true, 0.0);
    check(gradient.size() == weights.size() && !gradient.empty(), "missing gradients");

    // Recompute the loss from forward predictions, independent of the BPTT implementation.
    auto mse = [&]() {
        network->set_weights(weights);
        const auto predictions = network->get_predictions(inputs, targets, false, 0.0);
        check(predictions.size() == targets[0].size(), "wrong prediction count");
        double sum = 0;
        for (size_t i = 0; i < predictions.size(); ++i) {
            const double error = predictions[i] - targets[0][i];
            sum += error * error;
        }
        return sum / predictions.size();
    };
    close_to(reported, mse());
    // EXAMM's MSE loss differentiates 0.5 * MSE^2.
    const double step = 1e-6;
    for (size_t i = 0; i < weights.size(); ++i) {
        const double original = weights[i];
        weights[i] = original + step;
        const double upper = mse();
        weights[i] = original - step;
        const double lower = mse();
        weights[i] = original;
        close_to(gradient[i], (upper * upper - lower * lower) / (4 * step), 2e-5);
    }
}

void check_output_activation(TimeSeriesSets* data, const vector<string>& options, bool linear) {
    WeightRules rules;
    unique_ptr<RNN_Genome> seed(get_seed_genome(options, data, &rules));
    // Two input biases, one output bias and two input edges. Inputs still use tanh.
    const vector<double> weights{0, 0, 0.25, 3, 0};
    seed->set_initial_parameters(weights);
    seed->set_best_parameters(weights);
    seed->set_weights(weights);
    const auto verify = [&](RNN_Genome& genome) {
        unique_ptr<RNN> network(genome.get_rnn());
        network->set_weights(genome.get_best_parameters());
        network->forward_pass({{-2, 2}, {0, 0}}, false, false, 0);
        const auto values = network->get_output_values();
        for (int t = 0; t < 2; ++t) {
            const double z = 0.25 + 3 * std::tanh(t == 0 ? -2.0 : 2.0);
            close_to(values.at(0).at(t), linear ? z : std::tanh(z));
        }
    };
    verify(*seed);
    unique_ptr<RNN_Genome> copy(seed->copy());
    verify(*copy);
    char* bytes = nullptr;
    int32_t length = 0;
    copy->write_to_array(&bytes, length);
    RNN_Genome restored(bytes, length);
    std::free(bytes);
    verify(restored);
}
}  // namespace

int main() {
    const vector<string> args{"test", "--std_message_level", "NONE",         "--file_message_level",
                              "NONE", "--output_directory",  "standard_logs"};
    Log::initialize(args);
    Log::set_id("standard");
    std::ofstream("train1.csv") << "x,c,y\n0,7,2\n4,7,4\n4,7,8\n";
    std::ofstream("train2.csv") << "x,c,y\n4,7,10\n";
    std::ofstream("heldout.csv") << "x,c,y\n17,8,-8\n";
    auto load = [](vector<string> options, string mode = "standard") {
        options.insert(
            options.end(), {"--input_parameter_names", "x", "c", "--output_parameter_names", "y", "--normalize", mode}
        );
        return unique_ptr<TimeSeriesSets>(TimeSeriesSets::generate_from_arguments(options));
    };
    auto data =
        load({"test", "--training_filenames", "train1.csv", "train2.csv", "--validation_filenames", "heldout.csv"});
    const auto means = data->get_normalize_avgs();
    const auto scales = data->get_normalize_std_devs();
    check(data->get_normalize_type() == "standard", "wrong normalization type");
    close_to(means.at("x"), 3);
    close_to(scales.at("x"), 2);
    close_to(means.at("y"), 6);
    close_to(scales.at("y"), std::sqrt(40.0 / 3));
    close_to(scales.at("c"), 1);
    vector<Series> inputs, targets;
    data->export_training_series(0, inputs, targets);
    check(inputs[0] == Series{{-1.5, 0.5, 0.5}, {0, 0, 0}}, "training or constant column transform");
    close_to(targets[0][0][0], -4 / std::sqrt(40.0 / 3));
    vector<string> in{"x", "c"}, out{"y"};
    WeightRules rules;
    unique_ptr<RNN_Genome> genome(create_ff(in, 1, 1, out, 1, &rules));
    check_forward_and_backward(*genome, inputs[0], targets[0]);

    unique_ptr<RNN_Genome> linear(create_ff(in, 1, 1, out, 1, &rules, OutputActivation::LINEAR));
    check_forward_and_backward(*linear, inputs[0], targets[0]);
    check_output_activation(data.get(), {}, true);
    check_output_activation(data.get(), {"--output_activation", "tanh"}, false);
    for (const string mode : {"min_max", "none"}) {
        auto other = load({"test", "--filenames", "train1.csv"}, mode);
        check_output_activation(other.get(), {}, false);
        check_output_activation(other.get(), {"--output_activation", "linear"}, true);
    }

    data->export_test_series(0, inputs, targets);
    close_to(inputs[0][0][0], 7);
    close_to(inputs[0][1][0], 1);
    close_to(data->denormalize("y", targets[0][0][0]), -8);
    close_to(data->denormalize("c", inputs[0][1][0]), 8);

    genome->set_normalize_bounds("standard", {}, {}, means, scales);
    char* bytes = nullptr;
    int32_t length = 0;
    genome->write_to_array(&bytes, length);
    RNN_Genome received(bytes, length);
    std::free(bytes);
    unique_ptr<TimeSeriesSets> test(TimeSeriesSets::generate_test({"heldout.csv"}, in, out));
    received.normalize_data(*test);
    vector<Series> replay_inputs, replay_targets;
    test->export_test_series(0, replay_inputs, replay_targets);
    check(inputs == replay_inputs && targets == replay_targets, "normalization changed across MPI serialization");

    std::ofstream("heldout.csv") << "x,c,y\n-200,0,100\n";
    auto indexed = load(
        {"test", "--filenames", "train2.csv", "heldout.csv", "train1.csv", "--training_indexes", "2", "0",
         "--test_indexes", "1"},
        "avg_std_dev"
    );
    check(
        indexed->get_normalize_type() == "standard" && indexed->get_normalize_avgs() == means
            && indexed->get_normalize_std_devs() == scales,
        "validation rows affected training statistics"
    );
    auto single = load({"test", "--filenames", "train2.csv"});
    close_to(single->get_normalize_std_devs().at("x"), 1);
    close_to(single->denormalize("x", 0), 4);

    genome->set_normalize_bounds(
        "avg_std_dev",
        {
            {"x", 0}
    },
        {{"x", 4}}, {{"x", 3}}, {{"x", 4}}
    );
    unique_ptr<TimeSeriesSets> legacy(TimeSeriesSets::generate_test({"train1.csv"}, {"x"}, {"x"}));
    genome->normalize_data(*legacy);
    legacy->export_test_series(0, inputs, targets);
    close_to(inputs[0][0][0], -3);
    close_to(legacy->denormalize("x", -3), 0);
    Log::release_id("standard");
}
