// Link the same Stim archive and produce the same compact, shot-major outputs as Rust.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

#include "stim/gen/gen_surface_code.h"
#include "stim/simulators/frame_simulator_util.h"
#include "stim/simulators/tableau_simulator.h"

using namespace stim;
constexpr size_t shots = 8192;
constexpr size_t width = MAX_BITWORD_WIDTH;

std::vector<uint8_t> pack(const simd_bit_table<width> &table, size_t bits) {
  const size_t stride = (bits + 7) / 8;
  std::vector<uint8_t> data(shots * stride);
  for (size_t s = 0; s < shots; ++s) {
    std::memcpy(data.data() + s * stride, table[s].u8, stride);
    if (bits % 8) data[(s + 1) * stride - 1] &= (1u << (bits % 8)) - 1;
  }
  return data;
}

int main(int argc, char **argv) {
  if (argc != 3) return 1;
  std::string_view name(argv[1]);
  bool check = name == "--check";
  if (!check && name != "measure-packed" && name != "detect-packed") return 1;
  CircuitGenParameters params(7, 7, "rotated_memory_z");
  params.after_clifford_depolarization = params.before_round_data_depolarization =
      params.before_measure_flip_probability = params.after_reset_flip_probability = 0.001;
  auto circuit = generate_surface_code_circuit(params).circuit;

  auto measure = [&](auto sample) {
    if (check) {
      auto first = sample();
      std::cout.write(reinterpret_cast<const char *>(first.data()), first.size());
      return;
    }
    using namespace std::chrono;
    auto duration = milliseconds(std::stoul(argv[2]));
    auto run = [&] {
      auto result = sample();
      asm volatile("" : : "r"(result.data()) : "memory");
    };
    auto warmup = steady_clock::now();
    while (steady_clock::now() - warmup < milliseconds(25)) run();
    size_t iterations = 0;
    auto start = steady_clock::now();
    steady_clock::duration elapsed;
    do {
      run();
      ++iterations;
      elapsed = steady_clock::now() - start;
    } while (elapsed < duration);
    std::cout << iterations << " " << duration_cast<nanoseconds>(elapsed).count() << std::endl;
    if (std::getenv("STIM_BENCH_RSS")) std::cin.get();
  };

  if (check || name == "measure-packed") {
    std::mt19937_64 rng(42);
    auto ref = TableauSimulator<width>::reference_sample_circuit(circuit);
    auto bits = circuit.count_measurements();
    measure([&] { return pack(sample_batch_measurements<width>(circuit, ref, shots, rng, true), bits); });
  }
  if (check || name == "detect-packed") {
    auto stats = circuit.compute_stats();
    constexpr auto mode = FrameSimulatorMode::STORE_DETECTIONS_TO_MEMORY;
    FrameSimulator<width> simulator(stats, mode, 0, std::mt19937_64(42));
    auto bits = circuit.count_detectors();
    measure([&] {
      simulator.configure_for(stats, mode, shots);
      simulator.reset_all();
      simulator.last_correlated_error_occurred.clear();
      simulator.do_circuit(circuit);
      return pack(simulator.det_record.storage.transposed(), bits);
    });
  }
}
