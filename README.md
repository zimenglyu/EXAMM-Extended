![EXAMM Architecture](images/examm.png)

# Table of Contents

- [Table of Contents](#table-of-contents)
- [EXAMM and EXA-GP Overview](#examm-and-exa-gp-overview)
- [Installation and Setup](#installation-and-setup)
  - [OSX and Linux Setup](#osx-and-linux-setup)
  - [Ubuntu / WSL Setup](#ubuntu--wsl-setup)
  - [Building](#building)
- [Quickstart](#quickstart)
  - [MPI Version](#mpi-version)
- [Managing Datasets](#managing-datasets)
- [Running EXAMM and EXA-GP](#running-examm-and-exa-gp)
  - [Evolution Strategy Hyperparameters](#evolution-strategy-hyperparameters)
    - [Island Speciation](#island-speciation)
    - [NEAT Speciation](#neat-speciation)
  - [Weight Initialization](#weight-initialization)
  - [Training Hyperparameters](#training-hyperparameters)
    - [Choosing evaluation objectives](#choosing-evaluation-objectives)
    - [Adding a training loss](docs/evaluation.md#adding-a-training-loss)
    - [Training Optimizers](#training-optimizers)
  - [Tracking and Managing Evolved Networks](#tracking-and-managing-evolved-networks)
  - [Using Evolved Neural Networks for Inference](#using-evolved-neural-networks-for-inference)


# EXAMM and EXA-GP Overview

EXAMM (Evolutionary eXploration of Augmenting Memory Models) is a neuroevolution (evolutionary neural architecture search) algorithm which automates the design and training of recurrent neural networks (RNNs) for time series forecasting. EXAMM uses a constructive evolutionary process which evolves progressively larger RNNs by a set of mutation and crossover operations. EXAMM is a fine-grained neuroevolution algorith, operating at the level of individual nodes and edges which allows for extremely efficient and minimal networks. It utilizes a library of various modern memory cells (LSTM, GRU, MGU, UGRNN, and Delta-RNN) [^examm_memory_cells] and can establish recurrent connections with varying time skips for improved learning and forecasting [^examm_deep_recurrent].  It also uses a Lamarckian weight inheritance strategy, allowing generated networks to re-use weights of their parents to reduce the amount of training by backpropagation required [^examm_lamarckian].

[^examm_memory_cells]: Alex Ororbia, AbdElRahman ElSaid, and Travis Desell. **[Investigating Recurrent Neural Network Memory Structures using Neuro-Evolution](https://dl.acm.org/citation.cfm?id=3321795).** <em>The Genetic and Evolutionary Computation Conference (GECCO 2019).</em> Prague, Czech Republic. July 8-12, 2019.

[^examm_deep_recurrent]: Travis Desell, AbdElRahman ElSaid and Alexander G. Ororbia. **[An Empirical Exploration of Deep Recurrent Connections Using Neuro-Evolution](https://www.se.rit.edu/~travis/papers/2020_evostar_deep_recurrent.pdf)**. The 23nd International Conference on the Applications of Evolutionary Computation (EvoStar: EvoApps 2020). Seville, Spain. April 15-17, 2020. <em>Best paper nominee</em>.

[^examm_lamarckian]: Zimeng Lyu, AbdElRahman ElSaid, Joshua Karns, Mohamed Mkaouer, Travis Desell. **[An Experimental Study of Weight Initialization and Lamarckian Inheritance on Neuroevolution](https://www.se.rit.edu/~travis/papers/2021_EvoStar_Weight_initialization.pdf).** *The 24th International Conference on the Applications of Evolutionary Computation (EvoStar: EvoApps 2021).*

EXAMM has since been extended to the Evolutionary Exploration of Augmenting Genetic Programs (EXA-GP) algorithm, which replaces the memory cells of EXAMM with basic genetic programming (GP) operations (e.g., sum, product, sin, cos, tanh, sigmoid, inverse).  EXA-GP has been shown to generate compact genetic programs (multivariate functions) for time series forecasting which can outperform the RNNs evolved by EXAMM while at the same time being more interpretable[^exagp][^exagp_min].

[^exagp]: Jared Murphy, Devroop Kar, Joshua Karns, and Travis Desell. **[EXA-GP: Unifying Graph-Based Genetic Programming and Neuroevolution for Explainable Time Series Forecasting](link).** *Proceedings of the Genetic and Evolutionary Computation Conference Companion.* Melbourne, Australia. July 14-18, 2024.

[^exagp_min]: Jared Murphy, Travis Desell. **[Minimizing the EXA-GP Graph-Based Genetic Programming Algorithm for Interpretable Time Series Forecasting](link).** *Proceedings of the Genetic and Evolutionary Computation Conference Companion.* Melbourne, Australia. July 14-18, 2024.

Implemented in C++, EXAMM and EXA-GP are designed for efficient CPU-based computation (which for time series forecasting RNNs are typically more performant than GPUs) and offers excellent scalability due to its asynchronous island based distributed strategy (see above) with repopulation events which prune evolutionary dead ends to improve perforance[^examm_islands]. They employ a distributed architecture where worker processes handle RNN training while a main process manages population evolution and orchestrates the overall evolutionary process through the message passing interface (MPI).

[^examm_islands]: Zimeng Lyu, Joshua Karns, AbdElRahman ElSaid, Mohamed Mkaouer, Travis Desell. **[Improving Distributed Neuroevolution Using Island Extinction and Repopulation](https://www.se.rit.edu/~travis/papers/2021_EvoStar_Repopulation.pdf).** *The 24th International Conference on the Applications of Evolutionary Computation (EvoStar: EvoApps 2021).*


# Installation and Setup
EXAMM and EXA-GP have been designed to have a fairly minimal set of requirements, and we recommend using either OSX or Linux.  For Windows users, we recommend using Windows Subsystem for Linux (WSL) to run EXAMM or EXA-GP in a linux VM. EXAMM/EXA-GP use CMake to create a makefile for building (this can potentially also be used to make a visual studio project, however we have not tested this).

## OSX and Linux Setup
For OSX we recommend using [Homebrew](https://brew.sh) to handle installing packages, for Linux please use your package manager of choice. Installing all required libraries below (or their linux versions) should be sufficient to compile EXAMM/EXA-GP:

```bash
xcode-select --install
brew install cmake
brew install open-mpi
brew install clang-format
```

## Ubuntu / WSL Setup
For Ubuntu (including Ubuntu running under Windows Subsystem for Linux) use `apt` to install the equivalent packages. Installing the following should be sufficient to compile EXAMM/EXA-GP:

```bash
sudo apt update
sudo apt install build-essential cmake
sudo apt install libopenmpi-dev openmpi-bin
sudo apt install clang-format
```


## Building
After the above libraries have been installed and/or loaded, compiling EXAMM/EXA-GP should be as simple doing the following within your root EXAMM directory.

```bash
mkdir build
cd build
cmake ..
make
```

# Quickstart

For a quick start with example datasets using basic settings, the following script runs EXAMM on the coal benchmark datasets provided in this repository with MPI. For a deeper dive on EXAMM/EXA-GP's command line arguments please see the [Running EXAMM and EXA-GP](#running-examm-and-exa-gp) section.

## [MPI Version](./scripts/base_run/coal_mpi.sh)
```bash
# From the repository root
bash scripts/base_run/coal_mpi.sh
```

Both the coal script and the optional [one-layer LSTM example](./scripts/rnn_examples/random_one_layer_lstm_1_0.sh) use Bash arrays. Run the LSTM example from the repository root with `bash scripts/rnn_examples/random_one_layer_lstm_1_0.sh`.

# Managing Datasets

EXAMM and EXA-GP are designed to use multivariate time series data as training and validation data. When EXAMM or EXA-GP generate a new recurrent neural network (RNN) or genetic program (GP), the RNN or GP is trained for a specified number of backpropagation epochs on the training data, and then the fitness of the RNN or GP is calculated by evaluating it using the validation data. Simple comma-separated value (CSV) files are used to represent th the training and validation data (examples can be found within the [datasets](./datasets) subdirectory of the project). The first row of the CSV file should contain the column headers (without a `#` character), and all columns should have numerical values as data. For example:

**file1.csv:**
```csv
a,b,c,d
0.5,0.2,0.1,0.2
0.8,0.1,0.3,0.5
...
0.9,-0.2,0.2,0.6
```

**file2.csv:**
```csv
a,b,c,d
0.7,-0.2,0.7,0.3
0.6,-0.1,0.5,0.4
...
0.4,0.3,-0.1,0.6
```

**file3.csv:**
```csv
a,b,c,d
-0.5,0.6,0.5,0.9
-0.8,0.7,-0.3,0.8
...
-0.9,-0.8,-0.3,0.3
```

Given three example files which can be used for training and evolving the networks (either RNNs or GPs) as well as validating their results to calculate the fitness.  These are a four column CSV files with the first column being named `a`, the second column being named `b` and so on. These column names can be used to specifiy which columns are used as inputs to the evolved networks.  The files used for training are specified with the `--training_filenames <str>+` command line option and the files used for validation are specified with the `--validation_filenames <str>+` command line option.  Similarly, the `--input_parameter_names <str>+` specify which columns are used as inputs to the networks and `--output_parameter_names <str>+` specify which columns are being predicted (i.e., the outputs of the networks). Note that the same columns can be used for both inputs and outputs.

As the networks evolved are used for time series forecasting, the `--time_offset <int>` command line option specifies how far in the future (how many rows) the network is predicting. So if `--time_offset 5` is specified the values from row 1 would be used to predict the values in row 6, the values in row 2 would be used to predict the values in row 7, and so on.  `--time_offset` can also be set to `0` to predict the input data, which can be useful for evolving auto-encoder like networks.

EXAMM shuffles training sequences at the start of each epoch and updates the weights once per sequence. By default, each training file supplies one sequence. To train on shorter sequences[^examm_coal], use `--train_sequence_length <int>`. After applying the time offset, EXAMM keeps complete slices of that length and drops any shorter remainder.

[^examm_coal]: Zimeng Lyu, Shuchita Patwardhan, David Stadem, James Langfeld, Steve Benson, and Travis Desell. **[Neuroevolution of Recurrent Neural Networks for Time Series Forecasting of Coal-Fired Power Plant Data](https://www.se.rit.edu/~travis/papers/2021_Gecco_NEWK_Work_Workshop_Zimeng.pdf)**. <em>ACM Workshop on NeuroEvolution@Work (NEWK@Work}, held in conjunction with ACM Genetic and Evolutionary Computation Conference (GECCO).</em> pp. 1735-1743. Lille, France. July 10-14, 2021.

The default is `--normalize none`. With a training and validation split, EXAMM fits both normalization methods on the training rows only. Validation uses the same statistics. Saved genomes carry these statistics for inference, and `evaluate_rnn` writes predictions in the original units.

* `--normalize standard` computes a z-score using the column mean and sample standard deviation. Each training row has equal weight. Scores can fall outside `[-1, 1]`.

$$z = \frac{x - \mu_{train}}{s_{train}}, \qquad s_{train} = \sqrt{\frac{\sum_{i=1}^{n}(x_i - \mu_{train})^2}{n-1}}$$

* `--normalize min_max` scales each column using its training minimum and maximum. Validation and test values can fall outside `[0, 1]`. EXAMM does not clip them.

$$x' = \frac{x - \min_{train}}{\max_{train} - \min_{train}}$$

For a constant training column, including a single training row, both methods use a divisor of 1. The training values become zero. For example, if the training value is always 7, a validation value of 9 becomes 2 and converts back to 9.

The old CLI spelling `--normalize avg_std_dev` is a deprecated alias for `standard` when training new models. Previously saved `avg_std_dev` genomes retain their original scaling at inference.

This example fits statistics on `file1.csv` and `file2.csv`, splits the training series into complete sequences of 50 rows and validates on `file3.csv`. Inputs `a`, `b` and `d` predict `c` and `d` one row ahead.

```
mpirun -np <processes> ./mpi/examm_mpi --training_filenames file1.csv file2.csv --validation_filenames file3.csv --input_parameter_names a b d --output_parameter_names c d --time_offset 1 --train_sequence_length 50 --normalize standard ...
```

### Regression output activation

For new models, `examm_mpi` and `train_rnn` use a **linear** output with `--normalize standard`. A linear output keeps its trainable bias and can predict values beyond one standard deviation from the mean. With `--normalize min_max` or `none`, the default remains `tanh`. Input and hidden activations are unchanged.

Use `--output_activation tanh` to keep the earlier activation in standardized runs or `--output_activation linear` to select linear outputs explicitly. GP outputs keep their existing behavior. Omit this option with GP or `--genome_bin`, which retains the activation stored in the model.

Older models still use their original activation when loaded. Before sharing new linear models, rebuild all readers, including any Pi inference server, with support for named sum outputs.

# Running EXAMM and EXA-GP

Given the above options for loading and using training and validation data, we can explore the various options for running EXAMM and EXA-GP. The library also contains an implementation which utilizes NEAT speciation, for comparison purposes, which also serves as a memetic (backprop enabled) version of NEAT[^neat] with the advanced node level mutation operations of EXAMM.

[^neat]: Kenneth Stanley and Risto Miikkulainen. **[Evolving neural networks through augmenting topologies.](https://direct.mit.edu/evco/article-pdf/10/2/99/1493254/106365602320169811.pdf)** <em>Evolutionary Computation 10.2</em>(2002): 99-127.

## Evolution Strategy Hyperparameters

The following command line options control the neuroevolution search process itself.

* `--max_genomes <int>` specifies how many genomes (RNNs or GPs) to evaluate before terminating the run. Note that EXAMM/EXA-GP use an asynchronous strategy with steady state populations so there are no explicit generations.

* `--min_recurrent_depth <int>` and `--max_recurrent_depth <int>` specify the possible range of time skip values for recurrent connections added to the evolved networks.  Default values are 1 and 10. Adding in deeper recurrent connections has been shown to improve forecasting performance, and in some cases even outperform memory cells[^examm_deep_recurrent].

* `--possible_node_types <str>+` specifies the options for selecting which node types can be added to networks during the evolution process. Default possible node types are the default for EXAMM (`simple`, `jordan`, `elman`, `ugrnn`, `mgu`, `gru`, `delta`, and `lstm` (please see [^examm_memory_cells] for more details on these node types). EXA-GP can be enabled by instead using `sigmoid`, `tanh`, `sum`, `multiply`,`inverse`, `sin` and `cos` as possible node types; and the better peforming EXA-GP-MIN can be enabled with the `_gp` options: `sigmoid_gp`, `tanh_gp`, `sum_gp`, `multiply_gp`, `inverse_gp`, `sin_gp` and `cos_gp` for the possible node types (for more details on their implementation see [^exagp][^exagp_min]).

* `--speciation_method <str>` specifies if genomes in the population should be speciated into islands (using `island`) or with NEAT's speciation strategy (using `neat`). Each of these come with their own set of parameters (see subsections below):

### Island Speciation

* `--number_islands <int>` specifies how many islands should be used to perform the search, with a minimum of 1. If only 1 island is specified this operates the same as a single population version.
* `--island_size <int>` specifies the maximum number of genomes each island will hold for its population.
* `--extinction_event_generation_number <int>` specifies how frequently to perform island extinction if the value (N) is greater than 0. After every N inserted genomes `islands_to_exterminate` islands selected by `island_ranking_method` will have their genomes removed and these will be repopulated as specfied by the `repopulation_method`. See [^examm_islands] for full details and an examination of this methodology.
* `--islands_to_exterminate <int>` specifies how many islands to repopulate in an extinction event.
* `--island_ranking_method <str>` currently only allows `EraseWorse` which will have extinction happen on the island(s) with the lowest fitness of the island's best individual.
* `--repopulation_method <str>` allows for `bestparents`, `randomparents`, `bestgenome` and `bestisland`:
    * `bestparents` selects 2 parents randomly from the best parents of other (non-repopulating) islands to perform crossover on to generate new genomes to repopulate islands.
    * `randomparents` selects 2 parents randomly from the genomes of all other non-repopulating islands to perform crossover on to generate new genomes to repopulate islands.
    * `bestgenome` selects the global best genome and performs mutations on it to repopulate islands.
    * `bestisland` selects the best island and repopulates islands by performing a mutation on each genome in the best island.
* `--num_mutations <int>` specifies how many mutation operations to perform when generating a child genome by mutation.
* `--repeat_extinction` if **not** specified, if an island is repopulated it will not be repopulated until 5 other extinction events have passed. This prevents the same island from being repopulated over and over. Turning this flag on allows islands to be repeatedly repopulated.

### NEAT Speciation
If `neat` is selected as the speciation method, the following hyperparameters from the NEAT paper[^neat] can be specified. 

* `--species_threshold <float>`
* `--fitness_threshold <float>`
* `--neat_c1 <float>`
* `--neat_c2 <float>`
* `--neat_c3 <float>`

Given the following equation, where $E$ is the number of excess genes, $D$ is the number of disjoint genes, $N$ is the genome size factor (the number of genes in the larger genome), `neat_c1` is the $c1$ constant, `neat_c2` is the $c2$ constant and `neat_c3` is the $c3$ constant:

$$\delta = \frac{c_1E}{N} + \frac{c_2D}{N} + c_3 * \overline{W}$$

If $\delta$ is less than the `species_threshold`, $\delta_t$ or the compatability threshold in the NEAT paper, two genomes will be considered in the same species. Species adjusted fitnesses, $f'_i$ are computed as follows:

```math
f'_i = \frac{f_i}{\Sigma^n_{j=1} sh(\delta(i, j))}
```

Where $sh$ is set to 0 when the distance $\delta(i,j)$ is above the `fitness_threshold`. Using the above hyperparameters genomes will be placed into species as done in the NEAT algorithm.

## Weight Initialization

EXAMM allows for genomes to be initialized using uniform random, Xavier, Kaiming or a Lamarckian weight inheritance strategy, as described in[^examm_lamarckian]. For EXA-GP-MIN there is also a genetic programming weight initialization, where edge weights are fixed to 1, and the initial network has weights all set to 0 except for weights going from an input node to the output node for the same parameter, as per[^exagp_min]. It allows for different initialization methods to be used at different points in the search strategy. Options for each are `random` (uniform random), `xavier`, `kaiming`, `lamarckian`, or `gp` (for EXA-GP-MIN).

* `--weight_initialize <str>` specifies how weights are generated in the initialization phase of the EXAMM algorithm while the initial genomes are being generated (without parents).
* `--weight_inheritance <str>` specifies how weights are inherited from parent genomes after the initialization phase of EXAMM. Lamarckian inheritance allows the reuse of parental weights, while other methods will re-initialize the genome from scratch.
* `--mutated_component_weight <str>` specifies how new weights are generated on a mutation (e.g., if `weight_inheritance` is set to `lamarckian` the genome will reuse its parental weights, and then weights for new components generated by mutation could be generated randomly with `random`, `xavier` or `kaiming; or using the parental weight distribution with `lamarckian`).

## Training Hyperparameters

The following allow control of the neural network training hyperparameters:

* `--bp_iterations <int>` specifies how many backpropagation epochs should be done per genome.

[^pascanu_gradient_scaling]: Razvan Pascanu, Tomas Mikolov and Yoshio Bengio. **[On the Difficulty of Training Recurrent Neural Networks](http://proceedings.mlr.press/v28/pascanu13.pdf).** <em>The International Conference on Machine Learning (ICML 2013)</em>. 2013.

* `--learning_rate <float>` specifies the learning rate, $\alpha$, (which will be utilized by the varying `weight_update` optimizer options below).
* `--high_threshold <float>` (default 1.0) specifies the threshold used for gradient scaling (to help prevent exploding gradients), as presented by Pascanu et al.[^pascanu_gradient_scaling], where the gradient calculated by backpropagation, $g$, is reduced if the L2 norm of the gradient is above a threshold, $t_{high}$:

```math
g_i = g_i * \frac{t}{L2(g)}\text{ if }L2(g) > t_{high}
```

* `--low_threshold <float>` (default 0.005) performs gradient boosting (the opposite of gradient scaling), to help with vanishing gradients. This is unpublished work but we have found it improves training performance.  When the L2 norm of a gradient is below a threshold, $t$, the gradient is increased if the L2 norm of the gradient is below a threshold, $t_{low}$:

```math
g_i = g_i * \frac{t}{L2(g)}\text{ if }L2(g) < t_{low}
```

### Choosing evaluation objectives

`examm_mpi`, `train_rnn`, and `jordan_rnn` accept three independent options. Each defaults to `mse`.

| Option | Choices | What it controls |
| --- | --- | --- |
| `--training_loss` | `mse` | The loss and gradients used to update weights |
| `--checkpoint_metric` | `mse`, `mae` | Which set of weights to keep for a genome |
| `--fitness_metric` | `mse`, `mae` | How evolution ranks the retained checkpoints |

For example, `--checkpoint_metric mae --fitness_metric mse` keeps the weights with the lowest validation MAE for each genome. Evolution compares those weights by their validation MSE. The training loss keeps its historical scaling.

Genome files store validation MSE and MAE. When loading a genome outside MPI, reattach the run's evaluation plan to restore custom scoring. MPI does this automatically on each rank.

See the [evaluation guide](docs/evaluation.md) for a worked example, the training and MPI code paths, and [how to add a loss](docs/evaluation.md#adding-a-training-loss).

### Training Optimizers
Using `--weight_update <str>` specifies the optimizer used for performing weight updates, with $\alpha$ as the learning rate, $w_i$ as a weight, and $g_i$ as the weight's gradient, options are:

* `vanilla` performs a vanilla weight update:
```math
w_i = w_i - g_i * \alpha
```

* `momentum` performs a weight update with momentum, given $\mu$ as `--mu <float>` (default 0.9):
```math
\begin{align}
v_i = \mu * v_i - \alpha * g_i \\
w_i = w_i + v_i \\
\end{align}
```

* `nesterov`  performs a weight update using Nesterov momentum, given $\mu$ as `--mu <float>` (default 0.9):
```math
\begin{align}
pv_i = v_i \\
v_i = \mu * v_i - \alpha * g_i \\
w_i = w_i - \mu * pv_i + (1 + \mu) * v_i \\
\end{align}
```

* `adagrad` performs Adagrad with, given $\epsilon$ as `--eps <float>` (default 1e-8):
```math
\begin{align}
c_i = c_i + g_i^2 \\
w_i = w_i - \frac{\mu * g_i}{\sqrt{c_i} + \epsilon} \\
\end{align}
```

* `rmsprop` performs RMSProp using $\epsilon$ as `--eps <float>` (default 1e-8) and $\gamma$ as `--decay_rate <float>` (default 0.9):
```math
\begin{align}
c_i = \gamma * c_i + (1 - \gamma) * g_i^2 \\
w_i = w_i - \frac{\mu * g_i}{\sqrt{c_i} + \epsilon} \\
\end{align}
```

* `--weight_update adam` is the default. It uses the first and second moments directly.
* `--weight_update adam-bias` applies bias correction to both moments. The step $t$ starts at 1 for the first weight update of each genome's training run and increases once per training sequence across epochs. For example, with eight sequences per epoch, the first update of the second epoch uses $t=9$.

Both options start with $m_0 = v_0 = 0$ and use `--beta1` (default 0.9), `--beta2` (default 0.99), and `--eps` (default 1e-8). For a single weight with gradient $g_t$, the moments are

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2
\end{aligned}
```

`adam` updates the weight using $w_t = w_{t-1} - \alpha m_t / (\sqrt{v_t} + \epsilon)$. For `adam-bias`, the update uses the corrected moments

```math
\begin{aligned}
\hat m_t &= \frac{m_t}{1 - \beta_1^t} \\
\hat v_t &= \frac{v_t}{1 - \beta_2^t} \\
w_t &= w_{t-1} - \frac{\alpha \hat m_t}{\sqrt{\hat v_t} + \epsilon}
\end{aligned}
```

## [Tracking and Managing Evolved Networks](#tracking-and-managing-evolved-networks)


[^visualizing_examm]: Evan Patterson, Joshua Karns, Zimeng Lyu and Travis Desell. **[Visualizing the Dynamics of Neuroevolution with Genetic Distance Projections](https://dl.acm.org/doi/10.1145/3712256.3726457)**. <em>The Genetic and Evolutionary Computation Conference (GECCO 2025)</em>. Malaga, Spain. July 2025.

EXAMM provides a number of options for tracking results of its neuroevolution runs. The following provide options for saving generated neural networks in a number of ways, as well as where to put various log files for analysis. Neural networks or genetic programs will be saved with three or four files (`.txt`, `.gv`, `.bin` and optionally `.json`, see below). 

The `.bin` file is a serialized binary of the network, the `.txt` file is a textual representation of the network or genetic program equations, and the `.gv` file is a graphviz file of the network so a visualization of the network can be created with graphviz (if graphviz is installed you can run `dot -T pdf <file>.gv -o <file>.pdf` to create a PDF representation of the network or genetic program. The `.json` file is a JSON representation of the network so it can be utilized in other applications, such as the [Genetic Distance Projection](https://github.com/TheDeepDaemon/genetic-distance-projection) visualization framework[^visualizing_examm].

* `--output_directory <str>` specifies a directory where all output files (log files and neural network files) will be placed. This directory will be created it if it does not exist. This directory will contain a `fitness_log.csv` file which tracks inforomation for every genome inserted into the population, including time, fitness, per-island fitness and some network statistics. When the search completes it will also contain an empty `completed` file if the search completed without error. It will also contain `global_best_genome_<generation_id>` files (bin, txt and gv) for the global best neural network (or genetic program) found.`generation_id` is a counter specifing the order in which genomes were generated (not inserted) by the search.

* MPI runs write diagnostic messages from each worker to one `worker_<rank>` file by default. Messages emitted while training a genome include its `generation=<id>` context in the message header. Specify `--per_genome_worker_logs` to restore the legacy diagnostic layout of one `genome_<generation_id>_worker_<rank>` file per trained genome; use it only for focused debugging because it can create many files.

* `--save_genome_option <str>` (default = `all_best_genomes`) specifies which generated genomes to save. Currently the only option is `all_best_genomes` which will save the `.gv`, `.bin` and `.txt` file of every new global best genome found in the specified `output_directory` as `rnn_genome_<generation_id>.<extension>`.

* `--generate_visualization_json` if this flag is specified (default false), every evaluated genome will generate a `rnn_genome_<generation_id>.json` file so that the entire neuroevolution run can be visualized using the [Genetic Distance Projection](https://github.com/TheDeepDaemon/genetic-distance-projection) visualization framework, or loaded by other applications for analysis. The JSON file contains all nodes, connections and weights of the network or genetic program.

* `--generate_op_log` if this flag is specified (default false), an additional operation log file will be generated which will track for every genome how it was generated (i.e., which mutation or crossover operation(s) were used) as well has how many nodes of what type (e.g., LSTM, GRU, MGU, etc) were generated and used. This is turned off by default as generating this log file is somewhat slow and can degrade performance.


## [Using Evolved Neural Networks for Inference](#using-evolved-neural-networks-for-inference)

As discussed in the previous section, EXAMM will save the best found generated networks for its neuroevolution runs in binary `.bin` files. These are serialized so that their results are reproducible from the neuroevolution run.  Please note that, networks generated from JSONs may not provide the exact same results due to conversion from double precision weights to text and back. There is one file in particular that is useful for utilizing these evolved neural networks and genetic programs:

* [evaluate_rnn.cxx](./rnn_examples/evaluate_rnn.cxx) can take a target set of testing files (in the expected format from datasets above) which will evaluate the input RNN (specified by the `--genome_file <file.bin>` command line argument) on the testing files (specified by `--testing_filenames <str>+`). Note that the genome binary files save the normalization values and methodology used on the **training data** so that these same normalization values are used on the testing data (this methodology does not cheat by utilizing normalization statistics from potentially unknown test data).  This will write files with the predictions of the RNN or genetic program to the specified `--output_directory <str>` with the output predicition filenames as `<input_test_file>_predictions.csv`.



![DS2L Banner](images/lab_logo_banner.png)

---
© 2025 Distributed Data Science Systems Lab (DS2L), Rochester Institute of Technology. All Rights Reserved.

