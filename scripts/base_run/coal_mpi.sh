#!/usr/bin/env bash
# Example EXAMM MPI run on the normalized 2018 coal data set.
#
# Defaults use MSE for training, checkpoint selection, and evolutionary fitness.
# To select by MAE instead, set CHECKPOINT_METRIC=mae and FITNESS_METRIC=mae.
# Standard worker logging writes one log per worker, with generation IDs on each
# training message. Set PER_GENOME_WORKER_LOGS=1 only for focused diagnostics.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
build_dir="${BUILD_DIR:-${repo_root}/build}"
mpi_processes="${MPI_PROCESSES:-4}"
max_genomes="${MAX_GENOMES:-2000}"
output_directory="${OUTPUT_DIRECTORY:-${repo_root}/test_output/coal_mpi}"
checkpoint_metric="${CHECKPOINT_METRIC:-mse}"
fitness_metric="${FITNESS_METRIC:-mse}"

if ! [[ "${mpi_processes}" =~ ^[0-9]+$ ]] || (( mpi_processes < 2 )); then
    echo "MPI_PROCESSES must be an integer of at least 2; EXAMM requires one coordinator and one worker." >&2
    exit 2
fi

input_parameters=(
    Conditioner_Inlet_Temp Conditioner_Outlet_Temp Coal_Feeder_Rate Primary_Air_Flow
    Primary_Air_Split System_Secondary_Air_Flow_Total Secondary_Air_Flow Secondary_Air_Split
    Tertiary_Air_Split Total_Comb_Air_Flow Supp_Fuel_Flow Main_Flm_Int
)
output_parameters=(Main_Flm_Int)
examm_arguments=(
    --training_filenames "${repo_root}"/datasets/2018_coal/burner_[0-9].csv
    --validation_filenames "${repo_root}"/datasets/2018_coal/burner_1[0-1].csv
    --time_offset 1
    --input_parameter_names "${input_parameters[@]}"
    --output_parameter_names "${output_parameters[@]}"
    --number_islands 10
    --island_size 10
    --max_genomes "${max_genomes}"
    --bp_iterations 5
    --num_mutations 2
    --train_sequence_length 50
    --validation_sequence_length 50
    --possible_node_types simple UGRNN MGU GRU delta LSTM
    --weight_update adagrad
    --eps 0.000001
    --training_loss mse
    --checkpoint_metric "${checkpoint_metric}"
    --fitness_metric "${fitness_metric}"
    --output_directory "${output_directory}"
    --std_message_level INFO
    --file_message_level INFO
)
if [[ "${PER_GENOME_WORKER_LOGS:-0}" == "1" ]]; then
    examm_arguments+=(--per_genome_worker_logs)
fi

mkdir -p "${output_directory}"
echo "Running EXAMM MPI on coal; results: ${output_directory}"

mpirun -np "${mpi_processes}" "${build_dir}/mpi/examm_mpi" "${examm_arguments[@]}"
