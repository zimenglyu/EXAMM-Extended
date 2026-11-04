#include <chrono>
#include <iomanip>
using std::fixed;
using std::setprecision;
using std::setw;

#include <mutex>
using std::mutex;

#include <memory>
using std::shared_ptr;

#include <string>
using std::string;

#include <thread>
using std::thread;

#include <vector>
using std::vector;

#include "common/log.hxx"
#include "common/process_arguments.hxx"
#include "examm/examm.hxx"
#include "mpi.h"
#include "mpi/pi_sender.hxx"
#include "rnn/evaluation.hxx"
#include "rnn/generate_nn.hxx"
#include "time_series/time_series.hxx"
#include "weights/weight_rules.hxx"
#include "weights/weight_update.hxx"

#define WORK_REQUEST_TAG  1
#define GENOME_LENGTH_TAG 2
#define GENOME_TAG        3
#define TERMINATE_TAG     4

mutex examm_mutex;

vector<string> arguments;

EXAMM* examm;
WeightUpdate* weight_update_method;
shared_ptr<const EvaluationPlan> evaluation_plan;
// weight_decay is not serialized with genomes; every rank reads it from the
// command line and re-applies it to each genome it receives.
double weight_decay = 0.0;

// optional: only created when --send_to_pi is given. --pi_host/--pi_port
// override these defaults from the command line.
const string DEFAULT_PI_HOST = "192.168.0.70";
const int32_t DEFAULT_PI_PORT = 5555;
PiSender* pi_sender = NULL;
int32_t pi_last_sent_generation_id = -1;

// sends the global best genome to the pi if it changed since the last send
void send_best_genome_to_pi() {
    RNN_Genome* best = examm->get_best_genome();
    if (best == NULL || best->get_generation_id() == pi_last_sent_generation_id) {
        return;
    }
    pi_last_sent_generation_id = best->get_generation_id();

    char* byte_array;
    int32_t length;
    best->write_to_array(&byte_array, length);
    pi_sender->enqueue(byte_array, length);
    free(byte_array);
    Log::info("queued global best genome %d for the pi\n", pi_last_sent_generation_id);
}

bool finished = false;

vector<vector<vector<double> > > training_inputs;
vector<vector<vector<double> > > training_outputs;
vector<vector<vector<double> > > validation_inputs;
vector<vector<vector<double> > > validation_outputs;

// bool random_sequence_length;
// int32_t sequence_length_lower_bound = 30;
// int32_t sequence_length_upper_bound = 100;

void send_work_request(int32_t target) {
    int32_t work_request_message[1];
    work_request_message[0] = 0;
    MPI_Send(work_request_message, 1, MPI_INT, target, WORK_REQUEST_TAG, MPI_COMM_WORLD);
}

void receive_work_request(int32_t source) {
    MPI_Status status;
    int32_t work_request_message[1];
    MPI_Recv(work_request_message, 1, MPI_INT, source, WORK_REQUEST_TAG, MPI_COMM_WORLD, &status);
}

RNN_Genome* receive_genome_from(int32_t source) {
    MPI_Status status;
    int32_t length_message[1];
    MPI_Recv(length_message, 1, MPI_INT, source, GENOME_LENGTH_TAG, MPI_COMM_WORLD, &status);

    int32_t length = length_message[0];

    Log::debug("receiving genome of length: %d from: %d\n", length, source);

    char* genome_str = new char[length + 1];

    Log::debug("receiving genome from: %d\n", source);
    MPI_Recv(genome_str, length, MPI_CHAR, source, GENOME_TAG, MPI_COMM_WORLD, &status);

    genome_str[length] = '\0';

    Log::trace("genome_str:\n%s\n", genome_str);

    RNN_Genome* genome = new RNN_Genome(genome_str, length);
    if (evaluation_plan != nullptr) {
        // Policies are intentionally not serialized with genomes.  Every rank
        // creates the same run-level plan from its command-line arguments.
        genome->set_evaluation_plan(*evaluation_plan);
    }
    genome->set_weight_decay(weight_decay);

    delete[] genome_str;
    return genome;
}

void send_genome_to(int32_t target, RNN_Genome* genome) {
    char* byte_array;
    int32_t length;

    genome->write_to_array(&byte_array, length);

    Log::debug("sending genome of length: %d to: %d\n", length, target);

    int32_t length_message[1];
    length_message[0] = length;
    MPI_Send(length_message, 1, MPI_INT, target, GENOME_LENGTH_TAG, MPI_COMM_WORLD);

    Log::debug("sending genome to: %d\n", target);
    MPI_Send(byte_array, length, MPI_CHAR, target, GENOME_TAG, MPI_COMM_WORLD);

    free(byte_array);
}

void send_terminate_message(int32_t target) {
    int32_t terminate_message[1];
    terminate_message[0] = 0;
    MPI_Send(terminate_message, 1, MPI_INT, target, TERMINATE_TAG, MPI_COMM_WORLD);
}

void receive_terminate_message(int32_t source) {
    MPI_Status status;
    int32_t terminate_message[1];
    MPI_Recv(terminate_message, 1, MPI_INT, source, TERMINATE_TAG, MPI_COMM_WORLD, &status);
}

void master(int32_t max_rank) {
    // the "main" id will have already been set by the main function so we do not need to re-set it here
    Log::debug("MAX int32_t: %d\n", numeric_limits<int32_t>::max());

    int32_t terminates_sent = 0;

    while (true) {
        // wait for a incoming message
        MPI_Status status;
        MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

        int32_t source = status.MPI_SOURCE;
        int32_t tag = status.MPI_TAG;
        Log::debug("probe returned message from: %d with tag: %d\n", source, tag);

        // if the message is a work request, send a genome

        if (tag == WORK_REQUEST_TAG) {
            receive_work_request(source);

            // if (transfer_learning_version.compare("v3") == 0 || transfer_learning_version.compare("v1+v3") == 0) {
            //     seed_stirs = 3;
            // }
            examm_mutex.lock();
            RNN_Genome* genome = examm->generate_genome();
            examm_mutex.unlock();

            if (genome == NULL) {  // search was completed if it returns NULL for an individual
                // send terminate message
                Log::info("terminating worker: %d\n", source);
                send_terminate_message(source);
                terminates_sent++;

                Log::debug("sent: %d terminates of %d\n", terminates_sent, (max_rank - 1));
                if (terminates_sent >= max_rank - 1) {
                    return;
                }

            } else {
                // genome->write_to_file( examm->get_output_directory() + "/before_send_gen_" +
                // to_string(genome->get_generation_id()) );

                // send genome
                Log::debug("sending genome to: %d\n", source);
                send_genome_to(source, genome);

                // delete this genome as it will not be used again
                delete genome;
            }
        } else if (tag == GENOME_LENGTH_TAG) {
            Log::debug("received genome from: %d\n", source);
            RNN_Genome* genome = receive_genome_from(source);

            examm_mutex.lock();
            examm->insert_genome(genome);
            if (pi_sender != NULL) {
                send_best_genome_to_pi();
            }
            examm_mutex.unlock();

            // delete the genome as it won't be used again, a copy was inserted
            delete genome;
            // this genome will be deleted if/when removed from population
        } else {
            Log::fatal("ERROR: received message from %d with unknown tag: %d", source, tag);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
}

void worker(int32_t rank) {
    const string worker_log_id = "worker_" + to_string(rank);
    const bool per_genome_worker_logs = argument_exists(arguments, "--per_genome_worker_logs");
    Log::set_id(worker_log_id);

    while (true) {
        Log::debug("sending work request!\n");
        send_work_request(0);
        Log::debug("sent work request!\n");

        MPI_Status status;
        MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        int32_t tag = status.MPI_TAG;

        Log::debug("probe received message with tag: %d\n", tag);

        if (tag == TERMINATE_TAG) {
            Log::debug("received terminate tag!\n");
            receive_terminate_message(0);
            break;

        } else if (tag == GENOME_LENGTH_TAG) {
            Log::debug("received genome!\n");
            RNN_Genome* genome = receive_genome_from(0);
            const int32_t generation_id = genome->get_generation_id();

            string genome_log_id = "genome_" + to_string(generation_id) + "_worker_" + to_string(rank);
            if (per_genome_worker_logs) {
                // Preserve the legacy per-genome diagnostic log layout when explicitly requested.
                Log::set_id(genome_log_id);
            } else {
                // Keep a single worker log while marking every training message with its genome generation.
                Log::set_message_context("generation=" + to_string(generation_id));
                Log::info("beginning backpropagation\n");
            }

            genome->backpropagate_stochastic(
                training_inputs, training_outputs, validation_inputs, validation_outputs, weight_update_method,
                *evaluation_plan
            );

            if (per_genome_worker_logs) {
                Log::release_id(genome_log_id);

                // Return to the worker's log for MPI communication.
                Log::set_id(worker_log_id);
            } else {
                Log::info("finished backpropagation\n");
                Log::clear_message_context();
            }

            send_genome_to(0, genome);

            delete genome;
        } else {
            Log::fatal("ERROR: received message with unknown tag: %d\n", tag);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // release the log file for the worker communication
    Log::release_id(worker_log_id);
}

int main(int argc, char** argv) {
    std::cout << "starting up!" << std::endl;
    MPI_Init(&argc, &argv);
    std::cout << "did mpi init!" << std::endl;
    int32_t rank, max_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &max_rank);
    std::cout << "got rank " << rank << " and max rank " << max_rank << std::endl;
    arguments = vector<string>(argv, argv + argc);
    std::cout << "got arguments!" << std::endl;

    Log::initialize(arguments);
    Log::set_rank(rank);
    Log::set_id("main_" + to_string(rank));
    Log::restrict_to_rank(0);
    std::cout << "initailized log!" << std::endl;

    evaluation_plan = evaluation_plan_from_arguments(arguments);
    get_argument(arguments, "--weight_decay", false, weight_decay);

    TimeSeriesSets* time_series_sets = NULL;
    time_series_sets = TimeSeriesSets::generate_from_arguments(arguments);
    get_train_validation_data(
        arguments, time_series_sets, training_inputs, training_outputs, validation_inputs, validation_outputs
    );

    weight_update_method = new WeightUpdate();
    weight_update_method->generate_from_arguments(arguments);

    WeightRules* weight_rules = new WeightRules();
    weight_rules->initialize_from_args(arguments);

    RNN_Genome* seed_genome = get_seed_genome(arguments, time_series_sets, weight_rules);
    seed_genome->set_evaluation_plan(*evaluation_plan);

    Log::clear_rank_restriction();

    if (rank == 0) {
        write_time_series_to_file(arguments, time_series_sets);
        examm = generate_examm_from_arguments(arguments, time_series_sets, weight_rules, seed_genome);

        if (argument_exists(arguments, "--send_to_pi")) {
            string pi_host = DEFAULT_PI_HOST;
            int32_t pi_port = DEFAULT_PI_PORT;
            get_argument(arguments, "--pi_host", false, pi_host);
            get_argument(arguments, "--pi_port", false, pi_port);
            pi_sender = new PiSender(pi_host, pi_port);
        }

        master(max_rank);

        if (pi_sender != NULL) {
            send_best_genome_to_pi();  // make sure the final best is delivered
            delete pi_sender;          // waits for the queue to drain
        }
    } else {
        worker(rank);
    }
    Log::set_id("main_" + to_string(rank));
    finished = true;
    Log::debug("rank %d completed!\n");
    Log::release_id("main_" + to_string(rank));
    MPI_Finalize();

    delete time_series_sets;
    return 0;
}
