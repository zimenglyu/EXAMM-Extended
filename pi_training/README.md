# Pi training

The Mac runs two MPI ranks: the EXAMM master and a relay. The relay sends
candidates through an SSH tunnel to one Pi worker, which runs the existing
training function and returns the trained genomes. Without `--pi_train_host`,
EXAMM uses local training.

## Build

Use the same source revision and identical datasets on both machines, with the
repository's usual build dependencies. Run commands from the repository root.

Mac:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target examm_mpi --parallel 2
```

Pi:
```sh
cmake -S . -B build-pi -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_MPI=TRUE
cmake --build build-pi --target pi_train_server --parallel 1
```

## Run

Start the worker on the Pi using a new output directory:
```sh
./build-pi/pi_training/pi_train_server --port 24680 \
  --output_directory "$HOME/examm-runs/coal-pi-01" \
  --std_message_level INFO --file_message_level INFO
```

In a separate Mac terminal, replace `PI_USER@PI_HOST` with the Pi's SSH login:
```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:24680:127.0.0.1:24680 PI_USER@PI_HOST
```

Then launch the coal experiment on the Mac:
```sh
bash pi_training/run_coal.sh ./build/mpi/examm_mpi 24680 "$HOME/examm-runs/coal-mac-01"
```

The launcher uses the settings in `scripts/base_run/coal_mpi.sh`, with two MPI
ranks and one remote training worker. Keep both devices and the tunnel running.
The Pi exits after one search; restart it with a new output directory for another.

Dataset paths from the Mac are also used on the Pi. Use repository-relative
paths and identical data. The handshake checks datasets and native genome-layout
properties; this does not make the serialization portable to every platform.
The listener accepts local connections only; use the SSH tunnel with trusted peers.
Socket I/O is blocking, so a stalled peer can block the run indefinitely.
Connection errors abort the run without retry.

## Protocol check

Compile with assertions enabled:
```sh
c++ -std=c++20 -I pi_training pi_training/tests/protocol_test.cxx -o build/pi_protocol_test
./build/pi_protocol_test
```
