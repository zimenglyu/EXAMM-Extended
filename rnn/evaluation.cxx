#include <cmath>
using std::isfinite;

#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
using std::make_shared;
using std::shared_ptr;

#include <stdexcept>
#include <string>
using std::string;

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "rnn/evaluation.hxx"
#include "rnn/rnn.hxx"

string MSELoss::name() const {
    return "mse";
}

LossEvaluation MSELoss::evaluate(RNN& rnn, const vector<vector<double>>& expected_outputs) const {
    return {rnn.calculate_error_mse(expected_outputs)};
}

double MSELoss::optimization_objective(double reported_value) const {
    return 0.5 * reported_value * reported_value;
}

void MSELoss::backward(
    RNN& rnn, const vector<vector<double>>& expected_outputs, const LossEvaluation& evaluation, bool using_dropout,
    bool training, double dropout_probability
) const {
    rnn.backward_pass(
        evaluation.reported_value * (1.0 / expected_outputs[0].size()) * 2.0, using_dropout, training,
        dropout_probability
    );
}

string MinimumValidationMSECheckpointPolicy::name() const {
    return "minimum_validation_mse";
}

bool MinimumValidationMSECheckpointPolicy::should_replace(
    const ValidationMetrics& candidate, const ValidationMetrics& current_best
) const {
    if (!isfinite(candidate.mse)) {
        return false;
    }
    return candidate.mse < current_best.mse;
}

string MinimumValidationMAECheckpointPolicy::name() const {
    return "minimum_validation_mae";
}

bool MinimumValidationMAECheckpointPolicy::should_replace(
    const ValidationMetrics& candidate, const ValidationMetrics& current_best
) const {
    if (!isfinite(candidate.mae)) {
        return false;
    }
    return candidate.mae < current_best.mae;
}

string ValidationMSEFitnessPolicy::name() const {
    return "validation_mse";
}

double ValidationMSEFitnessPolicy::score(const ValidationMetrics& metrics) const {
    return metrics.mse;
}

string ValidationMAEFitnessPolicy::name() const {
    return "validation_mae";
}

double ValidationMAEFitnessPolicy::score(const ValidationMetrics& metrics) const {
    return metrics.mae;
}

EvaluationPlan::EvaluationPlan(
    shared_ptr<const TrainingLoss> training_loss, shared_ptr<const CheckpointPolicy> checkpoint_policy,
    shared_ptr<const FitnessPolicy> fitness_policy
)
    : training_loss_value(training_loss),
      checkpoint_policy_value(checkpoint_policy),
      fitness_policy_value(fitness_policy) {
    if (!training_loss_value || !checkpoint_policy_value || !fitness_policy_value) {
        throw std::invalid_argument(
            "An evaluation plan requires a training loss, checkpoint policy and fitness policy"
        );
    }
}

const TrainingLoss& EvaluationPlan::training_loss() const {
    return *training_loss_value;
}

const CheckpointPolicy& EvaluationPlan::checkpoint_policy() const {
    return *checkpoint_policy_value;
}

const FitnessPolicy& EvaluationPlan::fitness_policy() const {
    return *fitness_policy_value;
}

shared_ptr<const TrainingLoss> EvaluationPlan::training_loss_handle() const {
    return training_loss_value;
}

shared_ptr<const FitnessPolicy> EvaluationPlan::fitness_policy_handle() const {
    return fitness_policy_value;
}

EvaluationPlan EvaluationPlan::with_training_loss(shared_ptr<const TrainingLoss> loss) const {
    return {loss, checkpoint_policy_value, fitness_policy_value};
}

EvaluationPlan EvaluationPlan::with_checkpoint_policy(shared_ptr<const CheckpointPolicy> policy) const {
    return {training_loss_value, policy, fitness_policy_value};
}

EvaluationPlan EvaluationPlan::with_fitness_policy(shared_ptr<const FitnessPolicy> policy) const {
    return {training_loss_value, checkpoint_policy_value, policy};
}

namespace {
// Only construct the selected implementation. A factory can capture additional run options.
template <typename Policy>
using ObjectiveChoices = std::map<string, std::function<shared_ptr<const Policy>()>>;

template <typename Policy>
shared_ptr<const Policy> select_objective(
    const vector<string>& arguments, const string& option, const string& default_name,
    const ObjectiveChoices<Policy>& choices
) {
    if (!arguments.empty() && arguments.back() == option) {
        Log::fatal("ERROR: missing value for %s.\n", option.c_str());
        exit(1);
    }
    string name = default_name;
    get_argument(arguments, option, false, name);
    auto selected = choices.find(name);
    if (selected == choices.end()) {
        string supported;
        for (const auto& choice : choices) {
            if (!supported.empty()) {
                supported += ", ";
            }
            supported += choice.first;
        }
        Log::fatal("ERROR: unsupported %s '%s'. Valid options: %s.\n", option.c_str(), name.c_str(), supported.c_str());
        exit(1);
    }
    return selected->second();
}

EvaluationPlan make_evaluation_plan(const vector<string>& arguments) {
    const ObjectiveChoices<TrainingLoss> losses{
        {"mse", [] { return make_shared<MSELoss>(); }},
    };
    const ObjectiveChoices<CheckpointPolicy> checkpoints{
        {"mse", [] { return make_shared<MinimumValidationMSECheckpointPolicy>(); }},
        {"mae", [] { return make_shared<MinimumValidationMAECheckpointPolicy>(); }},
    };
    const ObjectiveChoices<FitnessPolicy> fitness{
        {"mse", [] { return make_shared<ValidationMSEFitnessPolicy>(); }},
        {"mae", [] { return make_shared<ValidationMAEFitnessPolicy>(); }},
    };
    return {
        select_objective(arguments, "--training_loss", "mse", losses),
        select_objective(arguments, "--checkpoint_metric", "mse", checkpoints),
        select_objective(arguments, "--fitness_metric", "mse", fitness)
    };
}
}  // namespace

const EvaluationPlan& default_evaluation_plan() {
    static const EvaluationPlan plan = make_evaluation_plan({});
    return plan;
}

shared_ptr<const EvaluationPlan> evaluation_plan_from_arguments(const vector<string>& arguments) {
    auto plan = make_shared<const EvaluationPlan>(make_evaluation_plan(arguments));
    Log::info(
        "Evaluation plan: training loss '%s', checkpoint policy '%s', fitness '%s'\n",
        plan->training_loss().name().c_str(), plan->checkpoint_policy().name().c_str(),
        plan->fitness_policy().name().c_str()
    );
    return plan;
}
