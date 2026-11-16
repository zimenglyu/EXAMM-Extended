#ifndef EXAMM_PI_TRAINING_BRIDGE_HXX
#define EXAMM_PI_TRAINING_BRIDGE_HXX

#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pi_data.hxx"
#include "pi_protocol.hxx"
#include "rnn/rnn_genome.hxx"

namespace pi_training {

class Bridge {
   public:
    Bridge(const std::string& host, int port, const std::vector<std::string>& arguments)
        : connection_(connect_to(host, port)) {
        const std::uint64_t fingerprint = fingerprint_files(dataset_filenames(arguments));
        send_frame(connection_.get(), Message::config, make_config(arguments, fingerprint));
        expect_ready();
    }

    std::unique_ptr<RNN_Genome> train(RNN_Genome& genome) {
        std::ostringstream output(std::ios::out | std::ios::binary);
        genome.write_to_stream(output);
        if (!output) {
            throw std::runtime_error("could not serialize the training genome");
        }
        send_frame(connection_.get(), Message::genome, output.str());
        const Frame reply = receive_frame(connection_.get());
        check_error(reply);
        if (reply.type != Message::result) {
            throw std::runtime_error("expected a trained genome");
        }
        const std::string& bytes = reply.payload;
        if (bytes.empty()) {
            throw std::runtime_error("Pi returned an empty genome");
        }
        std::istringstream input(bytes, std::ios::in | std::ios::binary);
        auto result = std::make_unique<RNN_Genome>(input);
        if (!input || result->get_generation_id() != genome.get_generation_id()) {
            throw std::runtime_error("Pi returned the wrong or an incomplete genome");
        }
        return result;
    }

    void stop() {
        send_frame(connection_.get(), Message::stop, "");
    }

   private:
    static void check_error(const Frame& frame) {
        if (frame.type == Message::error) {
            throw std::runtime_error("Pi training worker: " + frame.payload);
        }
    }

    void expect_ready() {
        const Frame reply = receive_frame(connection_.get());
        check_error(reply);
        if (reply.type != Message::ready || !reply.payload.empty()) {
            throw std::runtime_error("unexpected reply from Pi training worker");
        }
    }

    Socket connection_;
};

}  // namespace pi_training

#endif
