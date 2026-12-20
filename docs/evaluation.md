# Reviewing EXAMM evaluation objectives

An [`EvaluationPlan`](../rnn/evaluation.hxx#L132) answers three independent questions. Each option defaults to `mse`.

| Question | Interface | Command-line option | Built-in choices |
| --- | --- | --- | --- |
| Which gradients should the optimizer use? | [`TrainingLoss`](../rnn/evaluation.hxx#L35) | `--training_loss` | `mse` |
| Which weights should this genome keep? | [`CheckpointPolicy`](../rnn/evaluation.hxx#L77) | `--checkpoint_metric` | `mse`, `mae` |
| How should evolution rank the retained weights? | [`FitnessPolicy`](../rnn/evaluation.hxx#L100) | `--fitness_metric` | `mse`, `mae` |

**The refactor fixes a silent reset.** Previously, attaching a plan saved only its fitness policy. Calling `backpropagate_stochastic` without a plan then reinstated all three defaults. A genome now retains the full plan. The existing loss formulas, default choices and genome file format are unchanged.

## When checkpoint and fitness disagree

The [regression test](../rnn_tests/test_loss_checkpoint_fitness.cxx#L749) uses validation targets `[0, 0, 1]`. One training step changes the constant prediction from 0 to 0.2.

| Weights | Predictions | Validation MSE | Validation MAE |
| --- | --- | ---: | ---: |
| Initial | `[0, 0, 0]` | 1/3 | **1/3** |
| After one step | `[0.2, 0.2, 0.2]` | **0.24** | 0.40 |

With `--checkpoint_metric mse --fitness_metric mae`, the genome keeps the updated weights and receives fitness **0.40**. With `--checkpoint_metric mae --fitness_metric mse`, it keeps the initial weights and receives fitness **1/3**. The two validation values always describe the same selected checkpoint. Selecting the best value of each column independently would invent a result that neither set of weights achieved.

## Where the plan takes effect

| Step | Code to review | Expected behavior |
| --- | --- | --- |
| Configure | [`make_evaluation_plan`](../rnn/evaluation.cxx#L161) | Select one implementation from each of the three tables. The default plan and the CLI use the same defaults. |
| Attach | [`set_evaluation_plan` and training overloads](../rnn/rnn_genome.cxx#L974) | Training without a plan uses the attached one. Passing an explicit plan replaces it for this call and subsequent calls. |
| Compute gradients | [`get_rnn`](../rnn/rnn_genome.cxx#L881) and [gradient methods](../rnn/rnn.cxx#L691) | A new RNN keeps the loss selected at construction. Analytic and numerical gradients use that loss unless the caller supplies an explicit override for that calculation. |
| Retain a checkpoint | [Initial measurement](../rnn/rnn_genome.cxx#L1045) and [epoch comparison](../rnn/rnn_genome.cxx#L1105) | Start with the initial weights. After each epoch the built-in policies accept a strictly lower finite value of the selected metric. Ties keep the earlier checkpoint. Save the weights and both metrics together. |
| Rank genomes | [`get_fitness`](../rnn/rnn_genome.cxx#L946) | Score the stored metrics. Evolution minimizes one scalar. Reading fitness does not run another forward pass. |
| Create offspring | [Copy](../rnn/rnn_genome.cxx#L199) and [crossover](../examm/examm.cxx#L1032) | Copies retain the plan. Crossover takes the first parent's plan. A run assumes the same objectives across the population. |
| Transfer or reload | [MPI initialization](../mpi/examm_mpi.cxx#L267), [receive](../mpi/examm_mpi.cxx#L103) and [binary reader](../rnn/rnn_genome.cxx#L3319) | Each rank builds its own plan from the arguments and reattaches it after receiving a genome. Files store the two metrics and weights. Loading a file by itself defaults to MSE fitness. |

## Changing one objective in C++

Each `with_*` method returns a new plan. Start with the attached plan to preserve the other choices, then attach the result before training or creating an RNN.

```cpp
auto plan = genome->get_evaluation_plan();
plan = plan.with_checkpoint_policy(std::make_shared<MinimumValidationMAECheckpointPolicy>());
genome->set_evaluation_plan(plan);
```

Use `with_training_loss` or `with_fitness_policy` the same way. Replacing fitness changes how the stored metrics are scored immediately. Replacing the checkpoint policy cannot recover earlier weights that training discarded. Recreate an existing RNN to pick up a changed loss.

Plans share their policy objects across genome copies. Keep per-example state on the RNN or in local variables. For MPI, configure custom choices on every rank through the command line. A change made only to the coordinator's genome will not travel with the serialized weights.

## Adding a training loss

1. Implement [`TrainingLoss`](../rnn/evaluation.hxx#L35). If you add a separate source file, include it in [`examm_nn`](../rnn/CMakeLists.txt) and make the declaration visible to `evaluation.cxx`.
2. In `evaluate`, read the current forward pass using `rnn.get_output_values()` and return a `LossEvaluation` containing the reported scalar. Predictions and targets use `[output][timestep]` order. Validate matching, nonempty shapes before indexing.
3. In `backward`, compute the derivative with respect to each output at each timestep. Pass the resulting matrix and the original dropout and training arguments to [`rnn.backward_pass`](../rnn/rnn.cxx#L463). This starts backpropagation through time. The [weighted loss example](../rnn_tests/test_loss_checkpoint_fitness.cxx#L86) shows the complete implementation.
4. The numerical gradient check differentiates `optimization_objective(reported_value)`. It defaults to the reported value. Override it only when the optimized quantity differs. For example, [legacy MSE](../rnn/evaluation.cxx#L24) reports MSE and differentiates `0.5 * MSE²`. Training logs still record MSE as a diagnostic for every loss.
5. In C++, use `plan = plan.with_training_loss(std::make_shared<MyLoss>())` and attach the resulting plan. For command-line use, add one entry to `losses` in [`make_evaluation_plan`](../rnn/evaluation.cxx#L161), rebuild, and select `--training_loss my_loss`.

```cpp
{"my_loss", [] { return make_shared<MyLoss>(); }},
```

For a different checkpoint rule, implement `should_replace(candidate, current_best)` and add an entry to `checkpoints`. For a new ranking rule, implement `score(metrics)` and add an entry to `fitness`. Both interfaces also require `name()`.

**A new validation measurement needs additional work.** Both policies currently receive only MSE and MAE. To use a new measurement, extend [`ValidationMetrics`](../rnn/evaluation.hxx#L25), compute it for initial and later checkpoints, and preserve it through genome copies and serialization. Check compatibility with existing genome files and test the MPI round trip.

## How to verify a change

From the repository root, run the focused test in a configured build directory.

```sh
cmake --build build --target test_loss_checkpoint_fitness
ctest --test-dir build -R '^rnn\.loss_checkpoint_fitness$' --output-on-failure
```

- Compare analytic gradients against independent finite differences with dropout disabled. Include multiple outputs and recurrent connections. See [custom gradient coverage](../rnn_tests/test_loss_checkpoint_fitness.cxx#L397).
- Change one objective at a time. Check the retained weights and their two metrics before checking fitness. See [independent changes](../rnn_tests/test_loss_checkpoint_fitness.cxx#L597) and [training with a copied plan](../rnn_tests/test_loss_checkpoint_fitness.cxx#L781).
- Serialize and reload a genome. Confirm both metrics survive, then reattach the plan and check the expected fitness. See [the MPI serialization test](../rnn_tests/test_loss_checkpoint_fitness.cxx#L553).

### Verification recorded for the refactor

These results cover the evaluation changes relative to `95ae492` on `zimeng/refactor-code`. The full build succeeded. All three CTests passed in regular and AddressSanitizer/UndefinedBehaviorSanitizer builds. Both standalone trainers ran with MAE checkpoint selection and MAE fitness.

The following four-rank MPI runs used 101 data rows each from coal burners 0 and 10, a one-step offset, 50-step windows, standard normalization, three training epochs, and homeostasis disabled. Each run saved 100 population members and one global best.

| Training loss | Checkpoint | Fitness | Genome limit | Worker results | Nonfinite results skipped | Saved models matching both metrics on reload |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MSE | MSE | MSE | 1,500 | 1,405 | 4 | 101/101 |
| MSE | MSE | MAE | 1,500 | 1,400 | 0 | 101/101 |
| MSE | MAE | MSE | 1,500 | 1,397 | 0 | 101/101 |
| MSE | MAE | MAE | 1,500 | 1,402 | 3 | 101/101 |
| Temporary custom loss | MAE | MSE | 500 | 402 | 0 | 101/101 |

All three workers executed the custom loss in a temporary build. The repository ships only `mse` as a training loss. The genome limit counts [initialization copies](../examm/island_speciation_strategy.cxx#L375) as well as worker insertions, so it differs from the worker result count.

**Open numerical issues.** Seven worker results hit the [nonfinite-gradient guard](../rnn/rnn_genome.cxx#L1082), which discards any earlier checkpoint and records NaN. Separately, a NaN initial checkpoint blocks later replacements because comparisons against NaN are false. The refactor preserved both behaviors. The replay results cover saved models only.
