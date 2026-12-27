#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "stim/util_bot/probability_util.h"

namespace stimrs::bridge {

std::unique_ptr<TableauSimulatorHandle> new_tableau_simulator(
    std::uint64_t seed,
    std::size_t num_qubits) {
  if (num_qubits > stim::TARGET_VALUE_MASK + 1) throw std::invalid_argument("Too many qubits");
  check_shape(num_qubits, num_qubits);
  return std::make_unique<TableauSimulatorHandle>(std::mt19937_64{seed}, num_qubits);
}

rust::Vec<OwnedPauliString> tableau_simulator_canonical_stabilizers(const TableauSimulatorHandle &handle) {
  return owned_paulis(handle.get().canonical_stabilizers());
}

rust::Vec<float> tableau_simulator_to_state_vector(const TableauSimulatorHandle &handle, rust::Str endian) {
  return state_vector_data(handle.get(), endian);
}

std::unique_ptr<TableauSimulatorHandle> tableau_simulator_clone(const TableauSimulatorHandle &handle) {
  return std::make_unique<TableauSimulatorHandle>(handle.get());
}

std::size_t tableau_simulator_num_qubits(const TableauSimulatorHandle &handle) {
  return handle.get().inv_state.num_qubits;
}

void tableau_simulator_set_num_qubits(TableauSimulatorHandle &handle, std::size_t new_num_qubits) {
  if (new_num_qubits > stim::TARGET_VALUE_MASK + 1) throw std::invalid_argument("Too many qubits");
  check_tableau_growth(new_num_qubits);
  handle.get().set_num_qubits(new_num_qubits);
}

std::unique_ptr<TableauHandle> tableau_simulator_current_inverse_tableau(
    const TableauSimulatorHandle &handle) {
  return std::make_unique<TableauHandle>(handle.get().inv_state);
}

void tableau_simulator_set_inverse_tableau(
    TableauSimulatorHandle &handle,
    const TableauHandle &tableau) {
  handle.get().inv_state = tableau.get();
}

rust::Vec<std::uint8_t> tableau_simulator_current_measurement_record(
    const TableauSimulatorHandle &handle) {
  rust::Vec<std::uint8_t> result;
  result.reserve(handle.get().measurement_record.storage.size());
  for (bool bit : handle.get().measurement_record.storage) {
    result.push_back(bit ? 1 : 0);
  }
  return result;
}

void tableau_simulator_do_circuit(TableauSimulatorHandle &handle, const CircuitHandle &circuit) {
  check_record_lookbacks(circuit.get(), handle.get().measurement_record.storage.size());
  check_tableau_growth(circuit.get().count_qubits());
  check_shape(1, stim::add_saturate(handle.get().measurement_record.storage.size(), circuit.get().count_measurements()));
  handle.get().safe_do_circuit(circuit.get());
}

static void ensure_qubits(TableauSimulatorHandle &handle, size_t count) {
  if (count > stim::TARGET_VALUE_MASK + 1) throw std::out_of_range("Qubit index exceeds 24 bits");
  check_tableau_growth(count);
  handle.get().ensure_large_enough_for_qubits(count);
}

void tableau_simulator_do_pauli_string(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &pauli_string) {
  // Stim 1.16 paulis() uses capacity, which can exceed the logical word count.
  auto p = pauli_string.get().ref();
  ensure_qubits(handle, p.num_qubits);
  auto &state = handle.get().inv_state;
  state.zs.signs.word_range_ref(0, p.xs.num_simd_words) ^= p.xs;
  state.xs.signs.word_range_ref(0, p.zs.num_simd_words) ^= p.zs;
}

void tableau_simulator_do_tableau(
    TableauSimulatorHandle &handle,
    const TableauHandle &tableau,
    rust::Slice<const std::size_t> targets) {
  if (targets.size() != tableau.get().num_qubits) {
    throw std::invalid_argument("len(targets) != len(tableau)");
  }
  if (targets.empty()) return;
  auto max_target = *std::max_element(targets.begin(), targets.end());
  if (max_target > stim::TARGET_VALUE_MASK) throw std::out_of_range("Qubit index exceeds 24 bits");
  auto checked = validated_tableau_targets(max_target + 1, tableau.get(), targets);
  ensure_qubits(handle, max_target + 1);
  handle.get().apply_tableau(tableau.get(), checked);
}

namespace {
void ensure_qubit(TableauSimulatorHandle &handle, size_t target) {
  if (target > stim::TARGET_VALUE_MASK) throw std::out_of_range("Qubit index exceeds 24 bits");
  ensure_qubits(handle, target + 1);
}

std::vector<stim::GateTarget> qubit_targets(rust::Slice<const size_t> targets) {
  std::vector<stim::GateTarget> result;
  result.reserve(targets.size());
  for (auto q : targets) {
    if (q > stim::TARGET_VALUE_MASK) throw std::out_of_range("Qubit index exceeds 24 bits");
    result.push_back({static_cast<uint32_t>(q)});
  }
  return result;
}
}  // namespace

void tableau_simulator_apply_gate(
    TableauSimulatorHandle &handle, rust::Str name, rust::Slice<const size_t> targets,
    rust::Slice<const double> args) {
  auto gate = stim::GATE_DATA.at({name.data(), name.size()}).id;
  if (gate == stim::GateType::REPEAT) throw std::invalid_argument("Expected a single gate");
  auto converted = qubit_targets(targets);
  stim::CircuitInstruction op{gate, {args.data(), args.data() + args.size()}, converted, {}};
  check_gate_args(gate, op.args);
  op.validate();
  ensure_qubits(handle, op.compute_stats(nullptr).num_qubits);
  handle.get().do_gate(op);
}

std::unique_ptr<PauliStringHandle> tableau_simulator_peek_bloch(
    TableauSimulatorHandle &handle,
    std::size_t target) {
  ensure_qubit(handle, target);
  return std::make_unique<PauliStringHandle>(handle.get().peek_bloch(target));
}

int tableau_simulator_peek_axis(TableauSimulatorHandle &handle, PauliAxis axis, size_t target) {
  ensure_qubit(handle, target);
  switch (axis) {
    case PauliAxis::X: return handle.get().peek_x(target);
    case PauliAxis::Y: return handle.get().peek_y(target);
    case PauliAxis::Z: return handle.get().peek_z(target);
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

bool tableau_simulator_measure(TableauSimulatorHandle &handle, std::size_t target) {
  ensure_qubit(handle, target);
  stim::GateTarget gate_target{static_cast<uint32_t>(target)};
  handle.get().do_MZ(stim::CircuitInstruction{stim::GateType::M, {}, &gate_target, ""});
  return handle.get().measurement_record.storage.back();
}

rust::Vec<std::uint8_t> tableau_simulator_measure_many(
    TableauSimulatorHandle &handle,
    rust::Slice<const std::size_t> targets) {
  auto gate_targets = qubit_targets(targets);
  if (!gate_targets.empty()) {
    ensure_qubit(handle, *std::max_element(targets.begin(), targets.end()));
    handle.get().do_MZ(stim::CircuitInstruction{stim::GateType::M, {}, gate_targets, ""});
  }
  rust::Vec<std::uint8_t> result;
  result.reserve(gate_targets.size());
  auto end = handle.get().measurement_record.storage.end();
  auto begin = end - static_cast<std::ptrdiff_t>(gate_targets.size());
  for (auto it = begin; it != end; ++it) {
    result.push_back(*it ? 1 : 0);
  }
  return result;
}

int tableau_simulator_peek_observable_expectation(
    const TableauSimulatorHandle &handle,
    const PauliStringHandle &observable) {
  auto ancilla = std::max(handle.get().inv_state.num_qubits, observable.get().num_qubits);
  if (ancilla > stim::TARGET_VALUE_MASK) throw std::out_of_range("Ancilla index exceeds 24 bits");
  check_tableau_growth(ancilla + 1);
  return handle.get().peek_observable_expectation(observable.get());
}

bool tableau_simulator_measure_observable(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &observable,
    double flip_probability) {
  if (!(flip_probability >= 0 && flip_probability <= 1)) {
    throw std::invalid_argument("Need 0 <= flip_probability <= 1");
  }
  ensure_qubits(handle, observable.get().num_qubits);
  return handle.get().measure_pauli_string(observable.get().ref(), flip_probability);
}

void tableau_simulator_postselect_observable(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &observable,
    bool desired_value) {
  ensure_qubits(handle, observable.get().num_qubits);
  handle.get().postselect_observable(observable.get().ref(), desired_value);
}

void tableau_simulator_postselect_axis(
    TableauSimulatorHandle &handle, PauliAxis axis, rust::Slice<const size_t> targets, bool desired_value) {
  if (targets.empty()) return;
  auto qubits = qubit_targets(targets);
  ensure_qubit(handle, *std::max_element(targets.begin(), targets.end()));
  switch (axis) {
    case PauliAxis::X: return handle.get().postselect_x(qubits, desired_value);
    case PauliAxis::Y: return handle.get().postselect_y(qubits, desired_value);
    case PauliAxis::Z: return handle.get().postselect_z(qubits, desired_value);
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

TableauMeasureKickbackData tableau_simulator_measure_kickback(
    TableauSimulatorHandle &handle,
    std::size_t target) {
  ensure_qubit(handle, target);
  auto result = handle.get().measure_kickback_z({static_cast<uint32_t>(target)});
  return {result.first, result.second.num_qubits ? std::make_unique<PauliStringHandle>(std::move(result.second)) : nullptr};
}

std::unique_ptr<FrameSimulatorHandle> new_frame_simulator(
    std::size_t batch_size,
    bool disable_stabilizer_randomization,
    std::size_t num_qubits,
    std::uint64_t seed) {
  if (num_qubits > stim::TARGET_VALUE_MASK + 1) throw std::invalid_argument("Too many qubits");
  check_shape(batch_size, num_qubits);
  stim::CircuitStats stats{.num_qubits = static_cast<uint32_t>(num_qubits), .max_lookback = 1 << 24};
  auto handle = std::make_unique<FrameSimulatorHandle>(
      stats, stim::FrameSimulatorMode::STORE_EVERYTHING_TO_MEMORY, batch_size, std::mt19937_64{seed});
  handle->get().guarantee_anticommutation_via_frame_randomization = !disable_stabilizer_randomization;
  handle->get().reset_all();
  return handle;
}

std::unique_ptr<FrameSimulatorHandle> frame_simulator_clone(const FrameSimulatorHandle &handle) {
  return std::make_unique<FrameSimulatorHandle>(handle.get());
}

std::size_t frame_simulator_batch_size(const FrameSimulatorHandle &handle) {
  return handle.get().batch_size;
}

std::size_t frame_simulator_num_qubits(const FrameSimulatorHandle &handle) {
  return handle.get().num_qubits;
}

std::size_t frame_simulator_num_measurements(const FrameSimulatorHandle &handle) {
  return handle.get().m_record.stored;
}

std::size_t frame_simulator_num_detectors(const FrameSimulatorHandle &handle) {
  return handle.get().det_record.stored;
}

std::size_t frame_simulator_num_observables(const FrameSimulatorHandle &handle) {
  return handle.get().num_observables;
}

void frame_simulator_clear(FrameSimulatorHandle &handle) {
  handle.get().reset_all();
  handle.get().last_correlated_error_occurred.clear();
}

static void ensure_frame_size(FrameSimulatorHandle &handle, const stim::CircuitStats &stats) {
  auto &sim = handle.get();
  auto rows = std::max({
      stim::add_saturate(sim.m_record.stored, stats.num_measurements),
      stim::add_saturate(sim.det_record.stored, stats.num_detectors),
      stats.num_observables, uint64_t(stats.num_qubits)});
  check_shape(sim.batch_size, stim::mul_saturate(rows, 2));
  sim.ensure_safe_to_do_circuit_with_stats(stats);
}

void frame_simulator_do_circuit(FrameSimulatorHandle &handle, const CircuitHandle &circuit) {
  check_record_lookbacks(circuit.get(), handle.get().m_record.stored);
  ensure_frame_size(handle, checked_stats(circuit.get()));
  handle.get().do_circuit(circuit.get());
}

void frame_simulator_set_pauli_flip(
    FrameSimulatorHandle &handle,
    std::uint8_t pauli,
    std::int64_t qubit_index,
    std::int64_t instance_index) {
  if (qubit_index < 0 || qubit_index > stim::TARGET_VALUE_MASK) {
    throw std::out_of_range("qubit_index");
  }
  if (instance_index < 0) {
    instance_index += static_cast<std::int64_t>(handle.get().batch_size);
  }
  if (instance_index < 0 || static_cast<std::uint64_t>(instance_index) >= handle.get().batch_size) {
    throw std::out_of_range("instance_index");
  }
  if (pauli > 3) {
    throw std::invalid_argument("Need pauli in ['I', 'X', 'Y', 'Z', 0, 1, 2, 3, '_'].");
  }
  if (static_cast<std::uint64_t>(qubit_index) >= handle.get().num_qubits) {
    stim::CircuitStats stats;
    stats.num_qubits = static_cast<uint64_t>(qubit_index) + 1;
    ensure_frame_size(handle, stats);
  }
  pauli ^= pauli >> 1;
  handle.get().x_table[qubit_index][instance_index] = (pauli & 1) != 0;
  handle.get().z_table[qubit_index][instance_index] = (pauli & 2) != 0;
}

rust::Vec<OwnedPauliString> frame_simulator_peek_pauli_flips(const FrameSimulatorHandle &handle) {
  rust::Vec<OwnedPauliString> out;
  out.reserve(handle.get().batch_size);
  for (size_t k = 0; k < handle.get().batch_size; k++) {
    out.push_back({std::make_unique<PauliStringHandle>(handle.get().get_frame(k))});
  }
  return out;
}

std::unique_ptr<PauliStringHandle> frame_simulator_peek_pauli_flip(
    const FrameSimulatorHandle &handle,
    std::int64_t instance_index) {
  size_t normalized = normalize_index_or_throw(instance_index, handle.get().batch_size);
  return std::make_unique<PauliStringHandle>(handle.get().get_frame(normalized));
}

void frame_simulator_broadcast_pauli_errors(
    FrameSimulatorHandle &handle,
    std::uint8_t pauli,
    rust::Slice<const bool> mask,
    std::size_t mask_num_qubits,
    float p) {
  if (!(0 <= p && p <= 1)) {
    throw std::invalid_argument("Need 0 <= p <= 1");
  }
  check_shape(mask_num_qubits, handle.get().batch_size);
  if (mask_num_qubits > stim::TARGET_VALUE_MASK + 1 || mask.size() != mask_num_qubits * handle.get().batch_size) {
    throw std::invalid_argument("mask must have length mask_num_qubits * batch_size");
  }
  if (pauli > 3) {
    throw std::invalid_argument("Need pauli in ['I', 'X', 'Y', 'Z', 0, 1, 2, 3, '_'].");
  }
  stim::CircuitStats stats;
  stats.num_qubits = mask_num_qubits;
  ensure_frame_size(handle, stats);

  bool p_x = (0b0110 >> pauli) & 1;
  bool p_z = pauli & 2;
  size_t batch_size = handle.get().batch_size;
  if (p == 0 || !batch_size) return;
  if (p != 1) {
    for (size_t i = 0; i < mask_num_qubits; i++) {
      stim::biased_randomize_bits(
          p,
          handle.get().rng_buffer.u64,
          handle.get().rng_buffer.u64 + (batch_size + 63) / 64,
          handle.get().rng);
      for (size_t j = 0; j < batch_size; j++) {
        bool b = mask[i * batch_size + j];
        bool r = handle.get().rng_buffer[j];
        handle.get().x_table[i][j] ^= b & p_x & r;
        handle.get().z_table[i][j] ^= b & p_z & r;
      }
    }
  } else {
    for (size_t i = 0; i < mask_num_qubits; i++) {
      for (size_t j = 0; j < batch_size; j++) {
        bool b = mask[i * batch_size + j];
        handle.get().x_table[i][j] ^= b & p_x;
        handle.get().z_table[i][j] ^= b & p_z;
      }
    }
  }
}

rust::Vec<std::uint8_t> frame_simulator_generate_bernoulli_samples(
    FrameSimulatorHandle &handle,
    std::size_t num_samples,
    float p,
    bool bit_packed) {
  if (!(0 <= p && p <= 1)) {
    throw std::invalid_argument("Need 0 <= p <= 1");
  }
  check_shape(1, num_samples);
  auto out = zeroed_bytes(bit_packed ? (num_samples + 7) / 8 : num_samples);
  uint64_t buffer[64];
  for (size_t base = 0; base < num_samples; base += 4096) {
    size_t count = std::min(num_samples - base, static_cast<size_t>(4096));
    stim::biased_randomize_bits(p, buffer, buffer + (count + 63) / 64, handle.get().rng);
    if (bit_packed) {
      copy_row(out.data() + base / 8, reinterpret_cast<const uint8_t *>(buffer), count);
    } else {
      for (size_t k = 0; k < count; ++k) {
        out[base + k] = (buffer[k / 64] >> (k % 64)) & 1;
      }
    }
  }
  return out;
}

void frame_simulator_append_measurement_flips(
    FrameSimulatorHandle &handle,
    rust::Slice<const std::uint8_t> data,
    std::size_t num_measurements,
    bool bit_packed) {
  size_t batch_size = handle.get().batch_size;
  check_shape(num_measurements, batch_size);
  size_t row_width = bit_packed ? (batch_size + 7) / 8 : batch_size;
  if (data.size() != num_measurements * row_width) {
    throw std::invalid_argument("measurement flip data length does not match num_measurements and batch_size");
  }
  stim::CircuitStats stats;
  stats.num_measurements = num_measurements;
  ensure_frame_size(handle, stats);
  for (size_t k = 0; k < num_measurements; k++) {
    stim::simd_bits_range_ref<W> r = handle.get().m_record.record_zero_result_to_edit();
    size_t offset = k * row_width;
    if (bit_packed) {
      copy_row(r.u8, data.data() + offset, batch_size);
    } else {
      for (size_t j = 0; j < batch_size; j++) {
        r[j] = data[offset + j] != 0;
      }
    }
  }
}

BitTableData frame_simulator_get_flips(
    const FrameSimulatorHandle &handle, FlipTableKind kind, bool bit_packed, bool transpose) {
  const auto &sim = handle.get();
  auto export_table = [&](const auto &table, size_t rows) {
    return bit_table_to_data(table, rows, sim.batch_size, bit_packed, transpose);
  };
  switch (kind) {
    case FlipTableKind::X: return export_table(sim.x_table, sim.num_qubits);
    case FlipTableKind::Z: return export_table(sim.z_table, sim.num_qubits);
    case FlipTableKind::Measurements: return export_table(sim.m_record.storage, sim.m_record.stored);
    case FlipTableKind::Detectors: return export_table(sim.det_record.storage, sim.det_record.stored);
    case FlipTableKind::Observables: return export_table(sim.obs_record, sim.num_observables);
  }
  throw std::invalid_argument("Invalid flip table");
}

void frame_simulator_reseed(FrameSimulatorHandle &handle, std::uint64_t seed) {
  handle.get().rng.seed(seed);
}

void tableau_simulator_reseed(TableauSimulatorHandle &handle, std::uint64_t seed) {
  handle.get().rng.seed(seed);
}

}  // namespace stimrs::bridge
