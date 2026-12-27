#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "stim/main_namespaced.h"
#include "stim/util_bot/probability_util.h"
#include "stim/gen/circuit_gen_params.h"
#include "stim/gen/gen_color_code.h"
#include "stim/gen/gen_rep_code.h"
#include "stim/gen/gen_surface_code.h"
#include "stim/util_top/count_determined_measurements.h"
#include "stim/util_top/export_crumble_url.h"
#include "stim/util_top/export_qasm.h"
#include "stim/util_top/export_quirk_url.h"
#include "stim/util_top/simplified_circuit.h"
#include "stim/simulators/tableau_simulator.h"
#include "stim/search/search.h"
#include "stim/stabilizers/flow.h"
#include "stim/simulators/error_matcher.h"
#include "stim/simulators/error_analyzer.h"
#include "stim/util_top/circuit_vs_tableau.h"
#include "stim/util_top/circuit_to_detecting_regions.h"
#include "stim/util_top/missing_detectors.h"

#include "stim/util_top/transform_without_feedback.h"

namespace stimrs::bridge {

void check_observable_index(stim::SpanRef<const double> args) {
  if (args.size() != 1 || !(args[0] >= 0 && args[0] <= stim::MAX_OBS && args[0] < SIZE_MAX)) {
    throw std::invalid_argument("Observable index is out of range");
  }
}

void check_gate_args(stim::GateType gate, stim::SpanRef<const double> args) {
  if (std::any_of(args.begin(), args.end(), [](double v) { return !std::isfinite(v); })) {
    throw std::invalid_argument("Non-finite circuit argument");
  }
  if (gate == stim::GateType::OBSERVABLE_INCLUDE) check_observable_index(args);
}

static bool accepts_records(stim::GateType gate) {
  using G = stim::GateType;
  switch (gate) {
    case G::OBSERVABLE_INCLUDE:
    case G::DETECTOR:
    case G::CX:
    case G::CY:
    case G::CZ:
    case G::XCZ:
    case G::YCZ:
      return true;
    default:
      return false;
  }
}

void check_parsed_circuit(const stim::Circuit &circuit) {
  // Avoid a gate metadata lookup per instruction. Stim already checks finite arguments.
  for (const auto &op : circuit.operations) {
    if (op.gate_type == stim::GateType::OBSERVABLE_INCLUDE) check_observable_index(op.args);
    if (op.gate_type == stim::GateType::REPEAT && !op.args.empty()) {
      throw std::invalid_argument("REPEAT takes no parenthesized arguments");
    }
    if (accepts_records(op.gate_type)) {
      bool bad = false;
      for (auto target : op.targets) bad |= target.data == stim::TARGET_RECORD_BIT;
      if (bad) throw std::invalid_argument("Measurement record lookbacks must be negative");
    }
  }
  for (const auto &body : circuit.blocks) check_parsed_circuit(body);
}

size_t normalize_index_or_throw(std::int64_t index, size_t len) {
  if (index < 0) {
    index += static_cast<std::int64_t>(len);
  }
  if (index < 0 || static_cast<size_t>(index) >= len) {
    throw std::invalid_argument("index out of range");
  }
  return static_cast<size_t>(index);
}

void check_record_lookbacks(const stim::Circuit &circuit, std::uint64_t available) {
  constexpr std::uint64_t limit = stim::TARGET_VALUE_MASK;
  for (const auto &op : circuit.operations) {
    if (available >= limit) return;
    if (op.gate_type == stim::GateType::REPEAT) {
      const auto &body = op.repeat_block_body(circuit);
      // The first iteration has the shortest available record.
      check_record_lookbacks(body, available);
      available += std::min(limit, body.count_measurements()) * std::min(limit, op.repeat_block_rep_count());
      continue;
    }
    for (auto target : op.targets) {
      if (target.is_measurement_record_target()) {
        auto lookback = target.data & stim::TARGET_VALUE_MASK;
        if (!lookback || lookback > available) {
          throw std::invalid_argument("Referred to a measurement before the beginning of the record");
        }
      }
    }
    available += op.count_measurement_results();
  }
}

std::int32_t run_cli(rust::Vec<rust::String> args) {
  if (args.size() >= std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Too many arguments");
  }
  std::vector<const char *> argv;
  argv.reserve(args.size() + 2);
  argv.push_back("stim");
  for (auto &arg : args) {
    if (std::memchr(arg.data(), 0, arg.size())) {
      throw std::invalid_argument("Stim arguments cannot contain NUL bytes");
    }
    argv.push_back(arg.c_str());
  }
  argv.push_back(nullptr);
  return stim::main(static_cast<int>(args.size() + 1), argv.data());
}

std::uint64_t random_seed() {
  return stim::externally_seeded_rng()();
}

static rust::String rust_string(std::string_view text) {
  return rust::String(text.data(), text.size());
}

static GateTargetWithCoordsData convert_gate_target_with_coords(const stim::GateTargetWithCoords &value) {
  return {value.gate_target.data, to_rust_vec(value.coords)};
}

static DemTargetWithCoordsData convert_dem_target_with_coords(const stim::DemTargetWithCoords &value) {
  return {rust::String(value.dem_target.str()), to_rust_vec(value.coords)};
}

static CircuitErrorLocationStackFrameData convert_stack_frame(const stim::CircuitErrorLocationStackFrame &frame) {
  return {frame.instruction_offset, frame.iteration_index, frame.instruction_repetitions_arg};
}

static CircuitTargetsInsideInstructionData convert_instruction_targets(const stim::CircuitTargetsInsideInstruction &value) {
  auto gate = value.gate_type == stim::GateType::NOT_A_GATE ? "NULL" : stim::GATE_DATA[value.gate_type].name;
  return {
      .gate = rust_string(gate),
      .tag = rust::String(value.gate_tag),
      .args = to_rust_vec(value.args),
      .target_range_start = value.target_range_start,
      .target_range_end = value.target_range_end,
      .targets_in_range = to_rust_vec(value.targets_in_range, convert_gate_target_with_coords),
  };
}

static CircuitErrorLocationData convert_error_location(const stim::CircuitErrorLocation &value) {
  auto &measurement = value.flipped_measurement;
  return {
      .tick_offset = value.tick_offset,
      .flipped_pauli_product = to_rust_vec(value.flipped_pauli_product, convert_gate_target_with_coords),
      .flipped_measurement = {
          measurement.measurement_record_index,
          to_rust_vec(measurement.measured_observable, convert_gate_target_with_coords)},
      .instruction_targets = convert_instruction_targets(value.instruction_targets),
      .stack_frames = to_rust_vec(value.stack_frames, convert_stack_frame),
      .noise_tag = rust::String(value.noise_tag),
  };
}

static ExplainedErrorData convert_explained_error(const stim::ExplainedError &value) {
  return {
      to_rust_vec(value.dem_error_terms, convert_dem_target_with_coords),
      to_rust_vec(value.circuit_error_locations, convert_error_location),
  };
}

GateDataHandle::GateDataHandle(stim::GateType type) : type_(type) {}

rust::String GateDataHandle::name() const {
  return rust_string(stim::GATE_DATA.at(type_).name);
}

rust::Vec<rust::String> GateDataHandle::aliases() const {
  rust::Vec<rust::String> result;
  std::vector<std::string_view> aliases;
  for (const auto &entry : stim::GATE_DATA.hashed_name_to_gate_type_table) {
    if (entry.id == type_) {
      aliases.push_back(entry.expected_name);
    }
  }
  std::sort(aliases.begin(), aliases.end());
  for (auto alias : aliases) {
    result.push_back(rust_string(alias));
  }
  return result;
}

rust::Vec<std::uint8_t> GateDataHandle::num_parens_arguments_range() const {
  rust::Vec<std::uint8_t> result;
  const auto &gate = stim::GATE_DATA.at(type_);
  if (gate.arg_count == stim::ARG_COUNT_SYGIL_ZERO_OR_ONE) {
    result.push_back(0);
    result.push_back(1);
    return result;
  }
  if (gate.arg_count == stim::ARG_COUNT_SYGIL_ANY) {
    result.reserve(256);
    for (int count = 0; count < 256; ++count) {
      result.push_back(static_cast<std::uint8_t>(count));
    }
    return result;
  }
  result.push_back(gate.arg_count);
  return result;
}

bool GateDataHandle::is_noisy_gate() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_IS_NOISY;
}

bool GateDataHandle::is_reset() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_IS_RESET;
}

bool GateDataHandle::is_single_qubit_gate() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_IS_SINGLE_QUBIT_GATE;
}

bool GateDataHandle::is_symmetric_gate() const {
  return stim::GATE_DATA.at(type_).is_symmetric();
}

bool GateDataHandle::is_two_qubit_gate() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_TARGETS_PAIRS;
}

bool GateDataHandle::is_unitary() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_IS_UNITARY;
}

bool GateDataHandle::produces_measurements() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_PRODUCES_RESULTS;
}

bool GateDataHandle::takes_measurement_record_targets() const {
  bool accepts = stim::GATE_DATA.at(type_).flags &
                 (stim::GATE_CAN_TARGET_BITS | stim::GATE_ONLY_TARGETS_MEASUREMENT_RECORD);
  assert(accepts == accepts_records(type_));
  return accepts;
}

bool GateDataHandle::takes_pauli_targets() const {
  return stim::GATE_DATA.at(type_).flags & stim::GateFlags::GATE_TARGETS_PAULI_STRING;
}

std::unique_ptr<TableauHandle> GateDataHandle::tableau() const {
  const auto &gate = stim::GATE_DATA.at(type_);
  if (!(gate.flags & stim::GateFlags::GATE_IS_UNITARY)) {
    return nullptr;
  }
  return std::make_unique<TableauHandle>(gate.tableau<W>());
}

std::unique_ptr<GateDataHandle> gate_data_clone(const GateDataHandle &handle) {
  return std::make_unique<GateDataHandle>(handle);
}

std::unique_ptr<GateDataHandle> GateDataHandle::inverse() const {
  const auto &gate = stim::GATE_DATA.at(type_);
  if (gate.flags & stim::GateFlags::GATE_IS_UNITARY) {
    return std::make_unique<GateDataHandle>(gate.best_candidate_inverse_id);
  }
  return nullptr;
}

std::unique_ptr<GateDataHandle> GateDataHandle::generalized_inverse() const {
  return std::make_unique<GateDataHandle>(stim::GATE_DATA.at(type_).best_candidate_inverse_id);
}

std::unique_ptr<GateDataHandle> GateDataHandle::hadamard_conjugated(bool unsigned_only) const {
  auto gate = stim::GATE_DATA.at(type_).hadamard_conjugated(unsigned_only);
  if (gate == stim::GateType::NOT_A_GATE) {
    return nullptr;
  }
  return std::make_unique<GateDataHandle>(gate);
}

std::unique_ptr<GateDataHandle> gate_data_by_name(rust::Str name) {
  return std::make_unique<GateDataHandle>(
      stim::GATE_DATA.at(std::string_view(name.data(), name.size())).id);
}

std::unique_ptr<CircuitHandle> new_circuit() {
  return std::make_unique<CircuitHandle>();
}

static void parse_circuit(stim::Circuit &circuit, rust::Str text) {
  // Bound initial storage for long fused gates and comment-heavy programs.
  const auto bytes = std::min<size_t>(text.size(), 65536);
  circuit.operations.reserve(bytes / sizeof(stim::CircuitInstruction));
  circuit.target_buf.ensure_available(bytes / 8);
  circuit.arg_buf.ensure_available(bytes / 64);
  parse_program(circuit, text);
  check_parsed_circuit(circuit);
}

std::unique_ptr<CircuitHandle> circuit_from_stim_program_text(rust::Str text) {
  auto circuit = std::make_unique<CircuitHandle>();
  parse_circuit(circuit->get(), text);
  return circuit;
}

std::unique_ptr<CircuitHandle> circuit_clone(const CircuitHandle &handle) {
  return std::make_unique<CircuitHandle>(handle.get());
}

std::unique_ptr<CircuitHandle> circuit_add(
    const CircuitHandle &left,
    const CircuitHandle &right) {
  return std::make_unique<CircuitHandle>(left.get() + right.get());
}

void circuit_add_assign(CircuitHandle &left, const CircuitHandle &right) {
  left.get() += right.get();
}

std::unique_ptr<CircuitHandle> circuit_mul(
    const CircuitHandle &handle,
    std::uint64_t repetitions) {
  return std::make_unique<CircuitHandle>(handle.get() * repetitions);
}

void circuit_mul_assign(CircuitHandle &handle, std::uint64_t repetitions) {
  handle.get() *= repetitions;
}

std::unique_ptr<CircuitHandle> circuit_generated(
    rust::Str code_task,
    std::size_t distance,
    std::size_t rounds,
    double after_clifford_depolarization,
    double before_round_data_depolarization,
    double before_measure_flip_probability,
    double after_reset_flip_probability) {
  std::string_view type(code_task.data(), code_task.size());
  auto split = type.find(':');
  std::string_view code = split == std::string_view::npos ? "" : type.substr(0, split);
  std::string_view task = split == std::string_view::npos ? type : type.substr(split + 1);

  // Stim narrows distance to uint32_t and constructs the entire layout before validating targets.
  if (distance < 2) throw std::invalid_argument("Need a distance >= 2.");
  constexpr auto capacity = stim::TARGET_VALUE_MASK + 1;
  if (distance > capacity / 2 || (code == "surface_code" && distance >= 2048) ||
      (code != "repetition_code" && distance > capacity / distance)) {
    throw std::invalid_argument("Code distance exceeds the 24-bit qubit range");
  }
  if (!rounds) throw std::invalid_argument("Need rounds >= 1.");
  for (auto p : {after_clifford_depolarization, before_round_data_depolarization,
                 before_measure_flip_probability, after_reset_flip_probability}) {
    if (!std::isfinite(p)) throw std::invalid_argument("Non-finite noise probability");
  }
  stim::CircuitGenParameters params(rounds, static_cast<uint32_t>(distance), std::string(task));
  params.after_clifford_depolarization = after_clifford_depolarization;
  params.before_round_data_depolarization = before_round_data_depolarization;
  params.before_measure_flip_probability = before_measure_flip_probability;
  params.after_reset_flip_probability = after_reset_flip_probability;
  params.validate_params();

  if (code == "surface_code") {
    return std::make_unique<CircuitHandle>(
        stim::generate_surface_code_circuit(params).circuit);
  }
  if (code == "repetition_code") {
    return std::make_unique<CircuitHandle>(stim::generate_rep_code_circuit(params).circuit);
  }
  if (code == "color_code") {
    return std::make_unique<CircuitHandle>(
        stim::generate_color_code_circuit(params).circuit);
  }

  throw std::invalid_argument(
      "Unrecognized circuit type. Expected type to start with "
      "'surface_code:', 'repetition_code:', or 'color_code:'.");
}

rust::String circuit_to_stim_program_text(const CircuitHandle &handle) {
  return rust::String(handle.get().str());
}

uint64_t check_expansion(const stim::Circuit &circuit) {
  uint64_t count = circuit.operations.size();
  if (!circuit.blocks.empty()) {
    for (auto &op : circuit.operations) {
      if (op.gate_type != stim::GateType::REPEAT) continue;
      auto body = check_expansion(op.repeat_block_body(circuit));
      count = stim::add_saturate(count, stim::mul_saturate(op.repeat_block_rep_count(), std::max<uint64_t>(body, 1)));
    }
  }
  if (count > circuit.operations.max_size()) throw std::length_error("Flattened circuit is too large");
  return count;
}

rust::Vec<rust::String> circuit_flattened_operation_texts(const CircuitHandle &handle) {
  check_expansion(handle.get());
  rust::Vec<rust::String> result;
  handle.get().for_each_operation([&](const stim::CircuitInstruction &inst) {
    result.push_back(rust::String(inst.str()));
  });
  return result;
}

std::size_t circuit_num_qubits(const CircuitHandle &handle) {
  return handle.get().count_qubits();
}

std::size_t circuit_len(const CircuitHandle &handle) {
  return handle.get().operations.size();
}

CircuitTopLevelItemData circuit_get_top_level_item(
    const CircuitHandle &handle, std::size_t index, std::uint64_t &measurements) {
  if (index >= handle.get().operations.size()) {
    throw std::invalid_argument("index out of range");
  }
  const auto &op = handle.get().operations[index];

  CircuitTopLevelItemData result{
      .is_repeat_block = op.gate_type == stim::GateType::REPEAT,
      .name = rust::String(),
      .tag = rust::String(op.tag.data(), op.tag.size()),
      .gate_args = {},
      .targets = {},
      .repeat_count = 0,
  };

  if (result.is_repeat_block) {
    result.repeat_count = op.repeat_block_rep_count();
    return result;
  }

  measurements = op.count_measurement_results();
  auto gate_name = stim::GATE_DATA[op.gate_type].name;
  result.name = rust::String(gate_name.data(), gate_name.size());
  result.gate_args = to_rust_vec(op.args);
  result.targets = to_rust_vec(op.targets, [](auto target) { return target.data; });
  return result;
}

std::unique_ptr<CircuitHandle> circuit_get_top_level_repeat_block_body(
    const CircuitHandle &handle,
    std::size_t index) {
  if (index >= handle.get().operations.size()) {
    throw std::invalid_argument("index out of range");
  }
  const auto &op = handle.get().operations[index];
  if (op.gate_type != stim::GateType::REPEAT) {
    throw std::invalid_argument("top-level item is not a repeat block");
  }
  return std::make_unique<CircuitHandle>(op.repeat_block_body(handle.get()));
}

std::unique_ptr<CircuitHandle> circuit_get_slice(
    const CircuitHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length) {
  return std::make_unique<CircuitHandle>(handle.get().py_get_slice(start, step, slice_length));
}

void circuit_remove_top_level(CircuitHandle &handle, std::size_t index) {
  auto &circuit = handle.get();
  if (index >= circuit.operations.size()) {
    throw std::invalid_argument("index out of range");
  }
  bool was_block = circuit.operations[index].gate_type == stim::GateType::REPEAT;
  circuit.operations.erase(circuit.operations.begin() + index);
  // A slice rebuilds block indices and drops the unused body counted by Stim equality.
  if (was_block) circuit = circuit.py_get_slice(0, 1, circuit.operations.size());
}

std::uint64_t circuit_num_measurements(const CircuitHandle &handle) {
  return handle.get().count_measurements();
}

std::uint64_t circuit_count_determined_measurements(
    const CircuitHandle &handle,
    bool unknown_input) {
  check_record_lookbacks(handle.get());
  return stim::count_determined_measurements<W>(
      handle.get(),
      unknown_input);
}

std::uint64_t circuit_num_detectors(const CircuitHandle &handle) {
  return handle.get().count_detectors();
}

std::uint64_t circuit_num_observables(const CircuitHandle &handle) {
  return handle.get().count_observables();
}

std::uint64_t circuit_num_ticks(const CircuitHandle &handle) {
  return handle.get().count_ticks();
}

std::size_t circuit_num_sweep_bits(const CircuitHandle &handle) {
  return handle.get().count_sweep_bits();
}

void circuit_append_from_stim_program_text(CircuitHandle &handle, rust::Str text) {
  // Parse first so a bad suffix cannot partly mutate the circuit or stale the Rust cache.
  stim::Circuit fragment;
  parse_circuit(fragment, text);
  handle.get() += fragment;
}

namespace {
void add_gate(
    stim::Circuit &circuit,
    rust::Str gate_name,
    rust::Slice<const std::uint32_t> targets,
    rust::Slice<const double> args,
    rust::Str tag,
    std::optional<size_t> index = std::nullopt) {
  auto gate = stim::GATE_DATA.at({gate_name.data(), gate_name.size()}).id;
  check_gate_args(gate, {args.data(), args.data() + args.size()});
  stim::GateTarget stack[64];
  std::unique_ptr<stim::GateTarget[]> heap;
  if (targets.size() > std::size(stack)) {
    heap = std::make_unique_for_overwrite<stim::GateTarget[]>(targets.size());
  }
  auto *begin = heap ? heap.get() : stack;
  auto *end = begin;
  for (auto raw : targets) {
    auto flags = raw & ~stim::TARGET_VALUE_MASK;
    if (flags & (stim::TARGET_RECORD_BIT | stim::TARGET_SWEEP_BIT)) {
      if (flags != stim::TARGET_SWEEP_BIT && (flags != stim::TARGET_RECORD_BIT || raw == flags)) {
        throw std::invalid_argument("Invalid classical gate target");
      }
    } else if (raw != stim::TARGET_COMBINER &&
               (flags & ~(stim::TARGET_PAULI_X_BIT | stim::TARGET_PAULI_Z_BIT | stim::TARGET_INVERTED_BIT))) {
      throw std::invalid_argument("Invalid gate target flags");
    }
    *end++ = {raw};
  }
  stim::CircuitInstruction op{gate, {args.data(), args.data() + args.size()}, {begin, end}, {tag.data(), tag.size()}};
  if (index) circuit.safe_insert(*index, op);
  else circuit.safe_append(op);
}
}  // namespace

void circuit_append_gate(
    CircuitHandle &handle,
    rust::Str gate_name,
    rust::Slice<const std::uint32_t> targets,
    rust::Slice<const double> args,
    rust::Str tag) {
  add_gate(handle.get(), gate_name, targets, args, tag);
}

void circuit_append_repeat_block(
    CircuitHandle &handle,
    std::uint64_t repeat_count,
    const CircuitHandle &body,
    rust::Str tag) {
  handle.get().append_repeat_block(
      repeat_count,
      body.get(),
      std::string_view(tag.data(), tag.size()));
}

void circuit_insert_gate(
    CircuitHandle &handle,
    std::size_t index,
    rust::Str gate_name,
    rust::Slice<const std::uint32_t> targets,
    rust::Slice<const double> args,
    rust::Str tag) {
  add_gate(handle.get(), gate_name, targets, args, tag, index);
}

void circuit_insert_repeat_block(
    CircuitHandle &handle,
    std::size_t index,
    std::uint64_t repeat_count,
    const CircuitHandle &body,
    rust::Str tag) {
  if (!repeat_count) throw std::invalid_argument("Can't repeat 0 times.");
  if (index > handle.get().operations.size()) throw std::invalid_argument("Repeat insertion index out of range");
  // Stim 1.16 safe_insert_repeat_block borrows its tag, unlike append_repeat_block.
  auto owned_tag = handle.get().tag_buf.take_copy(std::string_view(tag.data(), tag.size()));
  handle.get().safe_insert_repeat_block(index, repeat_count, body.get(), owned_tag);
}

void circuit_insert_circuit(
    CircuitHandle &handle,
    std::size_t index,
    const CircuitHandle &circuit) {
  auto &dest = handle.get();
  auto first_new_block = dest.blocks.size();
  dest.safe_insert(index, circuit.get());
  if (dest.blocks.size() != first_new_block) {
    // Stim 1.16 copies inserted instructions' tags except for REPEAT.
    for (auto &op : dest.operations) {
      if (op.gate_type == stim::GateType::REPEAT && op.targets[0].data >= first_new_block) {
        op.tag = dest.tag_buf.take_copy(op.tag);
      }
    }
  }
}

void circuit_clear(CircuitHandle &handle) {
  handle.get().clear();
}

bool circuit_equals(const CircuitHandle &left, const CircuitHandle &right) {
  return left.get() == right.get();
}

bool circuit_approx_equals(
    const CircuitHandle &left,
    const CircuitHandle &right,
    double atol) {
  return left.get().approx_equals(right.get(), atol);
}

std::unique_ptr<CircuitHandle> circuit_without_noise(const CircuitHandle &handle) {
  return std::make_unique<CircuitHandle>(handle.get().without_noise());
}

std::unique_ptr<CircuitHandle> circuit_with_inlined_feedback(const CircuitHandle &handle) {
  check_record_lookbacks(handle.get());
  return std::make_unique<CircuitHandle>(stim::circuit_with_inlined_feedback(handle.get()));
}

std::unique_ptr<CircuitHandle> circuit_without_tags(const CircuitHandle &handle) {
  return std::make_unique<CircuitHandle>(handle.get().without_tags());
}

std::unique_ptr<CircuitHandle> circuit_flattened(const CircuitHandle &handle) {
  check_expansion(handle.get());
  return std::make_unique<CircuitHandle>(handle.get().flattened());
}

std::unique_ptr<CircuitHandle> circuit_decomposed(const CircuitHandle &handle) {
  return std::make_unique<CircuitHandle>(stim::simplified_circuit(handle.get()));
}

std::unique_ptr<CircuitHandle> circuit_inverse(const CircuitHandle &handle) {
  return std::make_unique<CircuitHandle>(handle.get().inverse());
}

rust::String circuit_to_qasm(
    const CircuitHandle &handle,
    int open_qasm_version,
    bool skip_dets_and_obs) {
  check_record_lookbacks(handle.get());
  std::stringstream out;
  stim::export_open_qasm(handle.get(), out, open_qasm_version, skip_dets_and_obs);
  return rust::String(out.str());
}

rust::String circuit_to_quirk_url(const CircuitHandle &handle) {
  return rust::String(stim::export_quirk_url(handle.get()));
}

rust::String circuit_to_crumble_url(
    const CircuitHandle &handle,
    bool skip_detectors,
    rust::Slice<const CrumbleMark> marks) {
  if (!marks.empty()) check_expansion(handle.get());
  std::map<int, std::vector<stim::ExplainedError>> errors;
  auto paulis = [](const rust::Vec<uint32_t> &targets) {
    std::vector<stim::GateTargetWithCoords> result;
    for (auto raw : targets) {
      stim::GateTarget target{raw};
      if (!target.is_pauli_target()) throw std::invalid_argument("Expected a Pauli target for a Crumble marker");
      result.push_back({target, {}});
    }
    return result;
  };
  for (auto &mark : marks) {
    auto &location = errors[mark.index].emplace_back().circuit_error_locations.emplace_back();
    for (auto &frame : mark.stack_frames) {
      location.stack_frames.push_back({frame.instruction_offset, frame.iteration_index, frame.instruction_repetitions_arg});
    }
    location.flipped_pauli_product = paulis(mark.paulis);
    location.flipped_measurement.measured_observable = paulis(mark.observable);
  }
  return rust::String(stim::export_crumble_url(handle.get(), skip_detectors, errors));
}

rust::String circuit_shortest_error_sat_problem(
    const CircuitHandle &handle,
    rust::Str format_name) {
  check_record_lookbacks(handle.get());
  auto dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(
      handle.get(), false, true, false, 1, false, false);
  return rust::String(stim::shortest_error_sat_problem(
      dem, std::string_view(format_name.data(), format_name.size())));
}

rust::String circuit_likeliest_error_sat_problem(
    const CircuitHandle &handle,
    std::int32_t quantization,
    rust::Str format_name) {
  check_record_lookbacks(handle.get());
  auto dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(
      handle.get(), false, true, false, 1, false, false);
  return rust::String(stim::likeliest_error_sat_problem(
      dem, quantization, std::string_view(format_name.data(), format_name.size())));
}

rust::Vec<DetectingRegionEntryData> detecting_region_entries(
    const std::map<stim::DemTarget, std::map<uint64_t, stim::FlexPauliString>> &regions) {
  rust::Vec<DetectingRegionEntryData> result;
  for (const auto &[target, tick_map] : regions) {
    for (const auto &[tick, pauli] : tick_map) {
      result.push_back(DetectingRegionEntryData{
          target.raw_id(),
          target.is_observable_id(),
          tick,
          rust::String(pauli.str()),
      });
    }
  }
  return result;
}

void collect_observables(const stim::Circuit &circuit, std::set<stim::DemTarget> &out) {
  for (const auto &op : circuit.operations) {
    if (op.gate_type == stim::GateType::OBSERVABLE_INCLUDE) {
      out.insert(stim::DemTarget::observable_id(static_cast<uint64_t>(op.args[0])));
    } else if (op.gate_type == stim::GateType::REPEAT) {
      collect_observables(op.repeat_block_body(circuit), out);
    }
  }
}

rust::Vec<DetectingRegionEntryData> circuit_detecting_regions_with_options(
    const CircuitHandle &handle,
    rust::Slice<const rust::String> target_texts,
    rust::Slice<const std::uint64_t> ticks,
    bool ignore_anticommutation_errors) {
  const auto &circuit = handle.get();
  check_expansion(circuit);
  check_record_lookbacks(circuit);
  auto stats = checked_stats(circuit);
  std::set<stim::DemTarget> targets;
  bool all_detectors = target_texts.empty();
  bool all_observables = target_texts.empty();
  for (const auto &text : target_texts) {
    std::string_view token(text.data(), text.size());
    if (token == "D") all_detectors = true;
    else if (token == "L") all_observables = true;
    else targets.insert(stim::DemTarget::from_text(token));
  }
  if (all_detectors) {
    for (uint64_t k = 0; k < stats.num_detectors; k++) {
      targets.insert(targets.end(), stim::DemTarget::relative_detector_id(k));
    }
  }
  if (all_observables) collect_observables(circuit, targets);

  std::set<uint64_t> included_ticks;
  if (ticks.empty()) {
    for (uint64_t k = 0; k < stats.num_ticks; k++) {
      included_ticks.insert(included_ticks.end(), k);
    }
  } else {
    included_ticks.insert(ticks.begin(), ticks.end());
  }

  return detecting_region_entries(stim::circuit_to_detecting_regions(
      circuit, std::move(targets), std::move(included_ticks), ignore_anticommutation_errors));
}

rust::Vec<ExplainedErrorData> circuit_explain_detector_error_model_errors(
    const CircuitHandle &handle,
    rust::Str dem_filter_text,
    bool has_dem_filter,
    bool reduce_to_one_representative_error) {
  check_record_lookbacks(handle.get());
  std::vector<stim::ExplainedError> explained;
  if (has_dem_filter) {
    stim::DetectorErrorModel model;
    parse_program(model, dem_filter_text);
    check_dem_repeats(model);
    check_dem_sizes(model);
    explained = stim::ErrorMatcher::explain_errors_from_circuit(
        handle.get(), &model, reduce_to_one_representative_error);
  } else {
    explained = stim::ErrorMatcher::explain_errors_from_circuit(
        handle.get(), nullptr, reduce_to_one_representative_error);
  }
  return to_rust_vec(explained, convert_explained_error);
}

rust::Vec<ExplainedErrorData> circuit_shortest_graphlike_error(
    const CircuitHandle &handle,
    bool ignore_ungraphlike_errors,
    bool canonicalize_circuit_errors) {
  check_record_lookbacks(handle.get());
  auto dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(
      handle.get(),
      !ignore_ungraphlike_errors,
      true,
      false,
      1,
      false,
      false);
  auto filter =
      stim::shortest_graphlike_undetectable_logical_error(dem, ignore_ungraphlike_errors);
  auto explained = stim::ErrorMatcher::explain_errors_from_circuit(
      handle.get(), &filter, canonicalize_circuit_errors);
  return to_rust_vec(explained, convert_explained_error);
}

rust::Vec<ExplainedErrorData> circuit_search_for_undetectable_logical_errors(
    const CircuitHandle &handle,
    std::uint64_t dont_explore_detection_event_sets_with_size_above,
    std::uint64_t dont_explore_edges_with_degree_above,
    bool dont_explore_edges_increasing_symptom_degree,
    bool canonicalize_circuit_errors) {
  check_record_lookbacks(handle.get());
  auto dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(
      handle.get(), false, true, false, 1, false, false);
  auto filter = stim::find_undetectable_logical_error(
      dem,
      dont_explore_detection_event_sets_with_size_above,
      dont_explore_edges_with_degree_above,
      dont_explore_edges_increasing_symptom_degree);
  auto explained = stim::ErrorMatcher::explain_errors_from_circuit(
      handle.get(), &filter, canonicalize_circuit_errors);
  return to_rust_vec(explained, convert_explained_error);
}

rust::Vec<CoordinateEntryData> coordinate_entries(
    const std::map<std::uint64_t, std::vector<double>> &coords) {
  return to_rust_vec(coords, [](const auto &entry) {
    return CoordinateEntryData{entry.first, to_rust_vec(entry.second)};
  });
}

rust::Vec<CoordinateEntryData> circuit_get_detector_coordinates(
    const CircuitHandle &handle,
    rust::Slice<const std::uint64_t> included_detector_indices) {
  std::set<std::uint64_t> included(
      included_detector_indices.begin(),
      included_detector_indices.end());
  return coordinate_entries(handle.get().get_detector_coordinates(included));
}

rust::Vec<CoordinateEntryData> circuit_get_final_qubit_coordinates(const CircuitHandle &handle) {
  return coordinate_entries(handle.get().get_final_qubit_coords());
}

rust::Vec<std::uint8_t> circuit_reference_sample_bit_packed(const CircuitHandle &handle) {
  check_record_lookbacks(handle.get());
  auto n = handle.get().count_measurements();
  check_shape(1, n);
  auto qubits = handle.get().count_qubits();
  check_shape(qubits, qubits);
  auto ref = stim::TableauSimulator<W>::reference_sample_circuit(handle.get());
  return packed_bits(ref, n);
}

DetectorSampleBatch circuit_reference_signs(const CircuitHandle &handle) {
  const auto &circuit = handle.get();
  check_record_lookbacks(circuit);
  auto stats = checked_stats(circuit);
  check_shape(stats.num_qubits, stats.num_qubits);
  auto ref = stim::TableauSimulator<W>::reference_sample_circuit(circuit);
  stim::simd_bits<W> dets(stats.num_detectors);
  stim::simd_bits<W> obs(stats.num_observables);
  size_t offset = 0;
  size_t detector = 0;
  circuit.for_each_operation([&](const stim::CircuitInstruction &op) {
    if (op.gate_type == stim::GateType::DETECTOR || op.gate_type == stim::GateType::OBSERVABLE_INCLUDE) {
      auto sign = op.gate_type == stim::GateType::DETECTOR ? dets[detector++] : obs[static_cast<size_t>(op.args[0])];
      for (auto target : op.targets) {
        if (target.is_measurement_record_target()) sign ^= ref[offset - (target.data & stim::TARGET_VALUE_MASK)];
      }
    } else {
      offset += op.count_measurement_results();
    }
  });
  return {packed_bits(dets, stats.num_detectors), packed_bits(obs, stats.num_observables)};
}

std::unique_ptr<DetectorErrorModelHandle> circuit_detector_error_model(
    const CircuitHandle &handle,
    bool decompose_errors,
    bool flatten_loops,
    bool allow_gauge_detectors,
    double approximate_disjoint_errors,
    bool ignore_decomposition_failures,
    bool block_decomposition_from_introducing_remnant_edges) {
  if (!(0 <= approximate_disjoint_errors && approximate_disjoint_errors <= 1)) {
    throw std::invalid_argument("approximate_disjoint_errors must be between 0 and 1");
  }
  check_record_lookbacks(handle.get());
  return std::make_unique<DetectorErrorModelHandle>(
      stim::ErrorAnalyzer::circuit_to_detector_error_model(
          handle.get(),
          decompose_errors,
          !flatten_loops,
          allow_gauge_detectors,
          approximate_disjoint_errors,
          ignore_decomposition_failures,
          block_decomposition_from_introducing_remnant_edges));
}

std::unique_ptr<CircuitHandle> circuit_missing_detectors(
    const CircuitHandle &handle,
    bool unknown_input) {
  check_record_lookbacks(handle.get());
  return std::make_unique<CircuitHandle>(stim::missing_detectors(handle.get(), unknown_input));
}

std::unique_ptr<TableauHandle> circuit_to_tableau(
    const CircuitHandle &handle,
    bool ignore_noise,
    bool ignore_measurement,
    bool ignore_reset) {
  auto n = handle.get().count_qubits();
  check_shape(n, n);
  return std::make_unique<TableauHandle>(
      stim::circuit_to_tableau<W>(
          handle.get(), ignore_noise, ignore_measurement, ignore_reset));
}

}  // namespace stimrs::bridge
