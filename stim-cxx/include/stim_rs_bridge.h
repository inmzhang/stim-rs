#pragma once

#include "rust/cxx.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// Include Tableau first so Stim 1.16 declares pauli_xz_to_xyz before its Y-output templates.
#include "stim/stabilizers/tableau.h"

#include "stim/circuit/circuit.h"
#include "stim/dem/detector_error_model.h"
#include "stim/gates/gates.h"
#include "stim/mem/simd_bits.h"
#include "stim/simulators/dem_sampler.h"
#include "stim/simulators/frame_simulator.h"
#include "stim/simulators/tableau_simulator.h"
#include "stim/stabilizers/clifford_string.h"
#include "stim/stabilizers/flow.h"
#include "stim/stabilizers/pauli_string.h"
#include "stim/stabilizers/pauli_string_iter.h"
#include "stim/stabilizers/tableau_iter.h"

#ifdef STIM_RS_PREBUILT_WIDTH
static_assert(stim::MAX_BITWORD_WIDTH == STIM_RS_PREBUILT_WIDTH,
              "SIMD flags do not match the Stim archive. Set STIM_RS_BUILD_FROM_SOURCE=1.");
#endif

namespace stimrs::bridge {

struct GateTargetWithCoordsData;
struct DemTargetWithCoordsData;
struct CircuitErrorLocationStackFrameData;
struct CrumbleMark;
struct CircuitTargetsInsideInstructionData;
struct FlippedMeasurementData;
struct CircuitErrorLocationData;
struct ExplainedErrorData;
struct DemSampleBatch;
struct DetectorSampleBatch;
struct CircuitTopLevelItemData;
struct DemTopLevelItemData;
struct CoordinateEntryData;
struct DetectingRegionEntryData;
struct PackedTableau;
struct TableauMeasureKickbackData;
struct OwnedPauliString;
struct CliffordAxisOutputs;
enum class PauliAxis : std::uint8_t;
enum class FlipTableKind : std::uint8_t;
struct BitTableData;
struct FlowData;
struct FlowRef;
struct FlowSolution;

inline constexpr size_t W = stim::MAX_BITWORD_WIDTH;

template <typename T>
class Handle final {
 public:
  template <typename... Args>
  explicit Handle(Args &&...args) : value_(std::forward<Args>(args)...) {}

  T &get() { return value_; }
  const T &get() const { return value_; }

 private:
  T value_;
};

using CircuitHandle = Handle<stim::Circuit>;
using DetectorErrorModelHandle = Handle<stim::DetectorErrorModel>;
using TableauHandle = Handle<stim::Tableau<W>>;
using PauliStringHandle = Handle<stim::PauliString<W>>;
using CliffordStringHandle = Handle<stim::CliffordString<W>>;
using PauliStringIteratorHandle = Handle<stim::PauliStringIterator<W>>;
using TableauIteratorHandle = Handle<stim::TableauIterator<W>>;
using TableauSimulatorHandle = Handle<stim::TableauSimulator<W>>;
using FrameSimulatorHandle = Handle<stim::FrameSimulator<W>>;

template <typename Range, typename Convert = std::identity>
auto to_rust_vec(const Range &values, Convert convert = {}) {
  using Item = std::remove_cvref_t<decltype(convert(*values.begin()))>;
  rust::Vec<Item> result;
  result.reserve(values.size());
  for (const auto &value : values) result.push_back(convert(value));
  return result;
}

template <typename T>
void parse_program(T &out, rust::Str text) {
  std::string_view input(text.data(), text.size());
  // Stim 1.16 read_tag checks for a newline but loops forever at EOF.
  auto last = input.find_last_of("[]\r\n");
  if (last != std::string_view::npos && input[last] == '[') {
    out.append_from_text(std::string(input) + '\n');
  } else {
    out.append_from_text(input);
  }
}

void check_dem_repeats(const stim::DetectorErrorModel &model);
void check_tableau_growth(uint64_t n);
void check_gate_args(stim::GateType gate, stim::SpanRef<const double> args);
size_t normalize_index_or_throw(std::int64_t index, size_t len);
std::vector<size_t> validated_tableau_targets(
    size_t num_qubits, const stim::Tableau<W> &gate, rust::Slice<const std::size_t> targets);
rust::Vec<CoordinateEntryData> coordinate_entries(const std::map<uint64_t, std::vector<double>> &coords);
rust::Vec<std::uint8_t> packed_bits(const stim::simd_bits<W> &bits, size_t num_bits);
BitTableData bit_table_to_data(
    const stim::simd_bit_table<W> &table, size_t rows, size_t cols, bool bit_packed, bool transpose);
void check_shape(std::uint64_t rows, std::uint64_t cols);
std::uint64_t check_expansion(const stim::Circuit &circuit);
void collect_observables(const stim::Circuit &circuit, std::set<stim::DemTarget> &out);
stim::CircuitStats checked_stats(const stim::Circuit &circuit);
void check_pauli_indices(std::string_view input);
struct DemSizes {
  uint64_t errors = 0;
  double expected_errors = 0;
  uint64_t shift = 0;
  uint64_t operations = 0;
};

DemSizes check_dem_sizes(const stim::DetectorErrorModel &model);
void check_record_lookbacks(const stim::Circuit &circuit, std::uint64_t available = 0);
void copy_row(std::uint8_t *dst, const std::uint8_t *src, std::size_t bits);
rust::Vec<std::uint8_t> packed_rows(
    const stim::simd_bit_table<W> &rows, std::size_t shots, std::size_t bits);
rust::Vec<std::uint8_t> packed_columns(
    const stim::simd_bit_table<W> &columns, std::size_t shots, std::size_t bits);

enum class ObservableMode : std::uint8_t;

class MeasurementSamplerHandle final {
 public:
  MeasurementSamplerHandle(stim::simd_bits<W> ref, const stim::Circuit &circuit, std::uint64_t seed);
  std::uint64_t num_measurements() const;
  rust::Vec<std::uint8_t> sample_bit_packed(std::uint64_t shots);
  void sample_write(std::uint64_t shots, rust::Str filepath, rust::Str format);

 private:
  stim::simd_bits<W> reference_;
  stim::Circuit circuit_;
  stim::CircuitStats stats_;
  stim::FrameSimulator<W> simulator_;
};

class DetectorSamplerHandle final {
 public:
  DetectorSamplerHandle(const stim::Circuit &circuit, std::uint64_t seed);
  std::uint64_t num_detectors() const;
  std::uint64_t num_observables() const;
  DetectorSampleBatch sample_packed(std::uint64_t shots, ObservableMode mode);
  void sample_write(
      std::uint64_t shots, rust::Str dets_path, rust::Str dets_format, rust::Str obs_path,
      rust::Str obs_format, bool prepend, bool append);

 private:
  stim::Circuit circuit_;
  stim::CircuitStats stats_;
  stim::FrameSimulator<W> simulator_;
};

class MeasurementsToDetectionEventsConverterHandle final {
 public:
  MeasurementsToDetectionEventsConverterHandle(
      stim::simd_bits<W> ref, const stim::Circuit &circuit);
  std::uint64_t num_measurements() const;
  std::uint64_t num_detectors() const;
  std::uint64_t num_observables() const;
  std::uint64_t num_sweep_bits() const;
  DetectorSampleBatch convert_packed(
      rust::Slice<const std::uint8_t> measurements,
      rust::Slice<const std::uint8_t> sweeps,
      bool has_sweeps, std::uint64_t shots, ObservableMode mode) const;
  void convert_file(
      rust::Str measurements_filepath, rust::Str measurements_format,
      rust::Str sweep_bits_filepath, rust::Str sweep_bits_format,
      rust::Str detection_events_filepath, rust::Str detection_events_format,
      bool append_observables, rust::Str obs_out_filepath, rust::Str obs_out_format) const;

 private:
  stim::simd_bits<W> reference_;
  stim::CircuitStats stats_;
  stim::Circuit circuit_;
};

class DemSamplerHandle final {
 public:
  DemSamplerHandle(const stim::DetectorErrorModel &model, std::uint64_t seed, bool sparse_errors);
  std::uint64_t num_detectors() const;
  std::uint64_t num_observables() const;
  std::uint64_t num_errors() const;
  DemSampleBatch sample_packed(
      std::uint64_t shots, rust::Slice<const std::uint8_t> recorded_errors, bool replay, bool return_errors);
  void sample_write(
      std::uint64_t shots, rust::Str dets_path, rust::Str dets_format,
      rust::Str obs_path, rust::Str obs_format, rust::Str err_path, rust::Str err_format,
      bool write_errors, rust::Str replay_path, rust::Str replay_format, bool replay);

 private:
  stim::DemSampler<W> sampler_;
  bool sparse_errors_;
};

class GateDataHandle final {
 public:
  explicit GateDataHandle(stim::GateType type);

  rust::String name() const;
  rust::Vec<rust::String> aliases() const;
  rust::Vec<std::uint8_t> num_parens_arguments_range() const;
  bool is_noisy_gate() const;
  bool is_reset() const;
  bool is_single_qubit_gate() const;
  bool is_symmetric_gate() const;
  bool is_two_qubit_gate() const;
  bool is_unitary() const;
  bool produces_measurements() const;
  bool takes_measurement_record_targets() const;
  bool takes_pauli_targets() const;
  rust::Vec<FlowData> flows() const;
  std::unique_ptr<TableauHandle> tableau() const;
  std::unique_ptr<GateDataHandle> inverse() const;
  std::unique_ptr<GateDataHandle> generalized_inverse() const;
  std::unique_ptr<GateDataHandle> hadamard_conjugated(bool unsigned_only) const;

 private:
  stim::GateType type_;
};

BitTableData read_shot_data_file_packed(
    rust::Str filepath,
    rust::Str format_name,
    std::uint64_t num_measurements,
    std::uint64_t num_detectors,
    std::uint64_t num_observables);
void write_shot_data_file_bit_packed(
    rust::Slice<const std::uint8_t> data,
    std::uint64_t shots,
    rust::Str filepath,
    rust::Str format_name,
    std::uint64_t num_measurements,
    std::uint64_t num_detectors,
    std::uint64_t num_observables);
std::unique_ptr<GateDataHandle> gate_data_clone(const GateDataHandle &handle);
std::int32_t run_cli(rust::Vec<rust::String> args);
std::uint64_t random_seed();
std::unique_ptr<GateDataHandle> gate_data_by_name(rust::Str name);
FlowData parse_flow(rust::Str text);
FlowData flow_from_parts(const FlowRef &flow);
FlowData multiply_flows(const FlowRef &lhs, const FlowRef &rhs);

std::unique_ptr<CircuitHandle> new_circuit();
std::unique_ptr<CircuitHandle> circuit_from_stim_program_text(rust::Str text);
std::unique_ptr<CircuitHandle> circuit_clone(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_add(
    const CircuitHandle &left,
    const CircuitHandle &right);
void circuit_add_assign(CircuitHandle &left, const CircuitHandle &right);
std::unique_ptr<CircuitHandle> circuit_mul(
    const CircuitHandle &handle,
    std::uint64_t repetitions);
void circuit_mul_assign(CircuitHandle &handle, std::uint64_t repetitions);
CircuitTopLevelItemData circuit_get_top_level_item(
    const CircuitHandle &handle, std::size_t index, std::uint64_t &measurements);
std::unique_ptr<CircuitHandle> circuit_get_top_level_repeat_block_body(
    const CircuitHandle &handle,
    std::size_t index);
std::unique_ptr<CircuitHandle> circuit_get_slice(
    const CircuitHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length);
void circuit_remove_top_level(CircuitHandle &handle, std::size_t index);
std::unique_ptr<CircuitHandle> circuit_generated(
    rust::Str code_task,
    std::size_t distance,
    std::size_t rounds,
    double after_clifford_depolarization,
    double before_round_data_depolarization,
    double before_measure_flip_probability,
    double after_reset_flip_probability);
bool circuit_has_flows(const CircuitHandle &handle, rust::Slice<const FlowRef> flows, bool unsigned_only);
rust::Vec<FlowData> circuit_flow_generators(const CircuitHandle &handle);
rust::Vec<FlowSolution> circuit_solve_flow_measurements(
    const CircuitHandle &handle, rust::Slice<const FlowRef> flows);
std::unique_ptr<CircuitHandle> circuit_time_reversed_for_flows(
    rust::Vec<FlowData> &out, const CircuitHandle &handle, rust::Slice<const FlowRef> flows, bool keep_measurements);
rust::String circuit_to_stim_program_text(const CircuitHandle &handle);
rust::Vec<rust::String> circuit_flattened_operation_texts(const CircuitHandle &handle);
std::size_t circuit_num_qubits(const CircuitHandle &handle);
std::size_t circuit_len(const CircuitHandle &handle);
std::uint64_t circuit_num_measurements(const CircuitHandle &handle);
std::uint64_t circuit_count_determined_measurements(
    const CircuitHandle &handle,
    bool unknown_input);
std::uint64_t circuit_num_detectors(const CircuitHandle &handle);
std::uint64_t circuit_num_observables(const CircuitHandle &handle);
std::uint64_t circuit_num_ticks(const CircuitHandle &handle);
std::size_t circuit_num_sweep_bits(const CircuitHandle &handle);
void circuit_append_from_stim_program_text(CircuitHandle &handle, rust::Str text);
void circuit_append_gate(
    CircuitHandle &handle,
    rust::Str gate_name,
    rust::Slice<const std::uint32_t> targets,
    rust::Slice<const double> args,
    rust::Str tag);
void circuit_append_repeat_block(
    CircuitHandle &handle,
    std::uint64_t repeat_count,
    const CircuitHandle &body,
    rust::Str tag);
void circuit_insert_gate(
    CircuitHandle &handle,
    std::size_t index,
    rust::Str gate_name,
    rust::Slice<const std::uint32_t> targets,
    rust::Slice<const double> args,
    rust::Str tag);
void circuit_insert_repeat_block(
    CircuitHandle &handle,
    std::size_t index,
    std::uint64_t repeat_count,
    const CircuitHandle &body,
    rust::Str tag);
void circuit_insert_circuit(
    CircuitHandle &handle,
    std::size_t index,
    const CircuitHandle &circuit);
void circuit_clear(CircuitHandle &handle);
bool circuit_equals(const CircuitHandle &left, const CircuitHandle &right);
bool circuit_approx_equals(
    const CircuitHandle &left,
    const CircuitHandle &right,
    double atol);
std::unique_ptr<CircuitHandle> circuit_without_noise(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_with_inlined_feedback(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_without_tags(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_flattened(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_decomposed(const CircuitHandle &handle);
std::unique_ptr<CircuitHandle> circuit_inverse(const CircuitHandle &handle);
rust::String circuit_to_qasm(
    const CircuitHandle &handle,
    int open_qasm_version,
    bool skip_dets_and_obs);
rust::String circuit_to_quirk_url(const CircuitHandle &handle);
rust::String circuit_to_crumble_url(
    const CircuitHandle &handle,
    bool skip_detectors,
    rust::Slice<const CrumbleMark> marks);
rust::String circuit_shortest_error_sat_problem(
    const CircuitHandle &handle,
    rust::Str format_name);
rust::String circuit_likeliest_error_sat_problem(
    const CircuitHandle &handle,
    std::int32_t quantization,
    rust::Str format_name);
rust::Vec<DetectingRegionEntryData> circuit_detecting_regions_with_options(
    const CircuitHandle &handle,
    rust::Slice<const rust::String> target_texts,
    rust::Slice<const std::uint64_t> ticks,
    bool ignore_anticommutation_errors);
rust::Vec<ExplainedErrorData> circuit_explain_detector_error_model_errors(
    const CircuitHandle &handle,
    rust::Str dem_filter_text,
    bool has_dem_filter,
    bool reduce_to_one_representative_error);
rust::Vec<ExplainedErrorData> circuit_shortest_graphlike_error(
    const CircuitHandle &handle,
    bool ignore_ungraphlike_errors,
    bool canonicalize_circuit_errors);
rust::Vec<ExplainedErrorData> circuit_search_for_undetectable_logical_errors(
    const CircuitHandle &handle,
    std::uint64_t dont_explore_detection_event_sets_with_size_above,
    std::uint64_t dont_explore_edges_with_degree_above,
    bool dont_explore_edges_increasing_symptom_degree,
    bool canonicalize_circuit_errors);
rust::Vec<CoordinateEntryData> circuit_get_detector_coordinates(
    const CircuitHandle &handle,
    rust::Slice<const std::uint64_t> included_detector_indices);
rust::Vec<CoordinateEntryData> circuit_get_final_qubit_coordinates(const CircuitHandle &handle);
rust::Vec<std::uint8_t> circuit_reference_sample_bit_packed(const CircuitHandle &handle);
DetectorSampleBatch circuit_reference_signs(const CircuitHandle &handle);
std::unique_ptr<DetectorErrorModelHandle> new_detector_error_model();
std::unique_ptr<DetectorErrorModelHandle> circuit_detector_error_model(
    const CircuitHandle &handle,
    bool decompose_errors,
    bool flatten_loops,
    bool allow_gauge_detectors,
    double approximate_disjoint_errors,
    bool ignore_decomposition_failures,
    bool block_decomposition_from_introducing_remnant_edges);
std::unique_ptr<CircuitHandle> circuit_missing_detectors(
    const CircuitHandle &handle,
    bool unknown_input);
std::unique_ptr<TableauHandle> circuit_to_tableau(
    const CircuitHandle &handle,
    bool ignore_noise,
    bool ignore_measurement,
    bool ignore_reset);
std::unique_ptr<TableauHandle> new_tableau(std::size_t num_qubits);
std::unique_ptr<TableauHandle> tableau_random(std::size_t num_qubits);
std::unique_ptr<TableauIteratorHandle> tableau_iter_all(
    std::size_t num_qubits,
    bool unsigned_only);
std::unique_ptr<TableauIteratorHandle> tableau_iterator_clone(const TableauIteratorHandle &handle);
std::unique_ptr<TableauHandle> tableau_iterator_next(TableauIteratorHandle &handle);
std::unique_ptr<TableauHandle> tableau_from_named_gate(rust::Str name);
std::unique_ptr<TableauHandle> tableau_from_state_vector_data(
    rust::Slice<const float> state_vector,
    rust::Str endian);
std::unique_ptr<TableauHandle> tableau_from_unitary_matrix_data(
    rust::Slice<const float> matrix,
    rust::Str endian);
PackedTableau tableau_to_packed(const TableauHandle &handle);
std::unique_ptr<TableauHandle> tableau_from_packed(
    rust::Slice<const std::uint8_t> x2x,
    rust::Slice<const std::uint8_t> x2z,
    rust::Slice<const std::uint8_t> z2x,
    rust::Slice<const std::uint8_t> z2z,
    rust::Slice<const std::uint8_t> x_signs,
    rust::Slice<const std::uint8_t> z_signs,
    std::size_t num_qubits);
std::unique_ptr<TableauHandle> tableau_from_conjugated_generator_texts(
    rust::Slice<const rust::String> xs,
    rust::Slice<const rust::String> zs);
std::unique_ptr<TableauHandle> tableau_from_stabilizer_texts(
    rust::Slice<const rust::String> stabilizers,
    bool allow_redundant,
    bool allow_underconstrained);
std::unique_ptr<TableauHandle> tableau_then(
    const TableauHandle &handle,
    const TableauHandle &second);
std::unique_ptr<TableauSimulatorHandle> new_tableau_simulator(
    std::uint64_t seed,
    std::size_t num_qubits);
std::unique_ptr<CliffordStringHandle> new_clifford_string(std::size_t num_qubits);
std::unique_ptr<CliffordStringHandle> clifford_string_from_text(rust::Str text);
std::unique_ptr<CliffordStringHandle> clifford_string_from_pauli_string(
    const PauliStringHandle &handle);
std::unique_ptr<CliffordStringHandle> clifford_string_from_circuit(const CircuitHandle &handle);
std::unique_ptr<CliffordStringHandle> clifford_string_random(std::size_t num_qubits);
std::unique_ptr<CliffordStringHandle> clifford_string_all_cliffords_string();
std::unique_ptr<PauliStringHandle> new_pauli_string(std::size_t num_qubits);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_from_dem_text(rust::Str text);
rust::String circuit_diagram(
    const CircuitHandle &handle, rust::Str type_name, bool has_tick_range, std::uint64_t start,
    std::uint64_t count, std::size_t rows, rust::Slice<const rust::String> filter_coords);
rust::String detector_error_model_diagram(
    const DetectorErrorModelHandle &handle,
    rust::Str type_name);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_clone(
    const DetectorErrorModelHandle &handle);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_add(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right);
void detector_error_model_add_assign(
    DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_mul(
    const DetectorErrorModelHandle &handle,
    std::uint64_t repetitions);
void detector_error_model_mul_assign(
    DetectorErrorModelHandle &handle,
    std::uint64_t repetitions);
DemTopLevelItemData detector_error_model_get_top_level_item(
    const DetectorErrorModelHandle &handle,
    std::size_t index);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_get_top_level_repeat_block_body(
    const DetectorErrorModelHandle &handle,
    std::size_t index);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_get_slice(
    const DetectorErrorModelHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length);
rust::String detector_error_model_to_dem_text(const DetectorErrorModelHandle &handle);
std::size_t detector_error_model_len(const DetectorErrorModelHandle &handle);
std::uint64_t detector_error_model_num_detectors(const DetectorErrorModelHandle &handle);
std::uint64_t detector_error_model_num_errors(const DetectorErrorModelHandle &handle);
std::uint64_t detector_error_model_num_observables(const DetectorErrorModelHandle &handle);
rust::Vec<CoordinateEntryData> detector_error_model_get_detector_coordinates(
    const DetectorErrorModelHandle &handle,
    rust::Slice<const std::uint64_t> included_detector_indices);
void detector_error_model_clear(DetectorErrorModelHandle &handle);
bool detector_error_model_equals(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right);
bool detector_error_model_approx_equals(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right,
    double atol);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_without_tags(
    const DetectorErrorModelHandle &handle);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_flattened(
    const DetectorErrorModelHandle &handle);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_rounded(
    const DetectorErrorModelHandle &handle,
    std::uint8_t digits);
void detector_error_model_append_instruction(
    DetectorErrorModelHandle &handle,
    rust::Str instruction_type,
    rust::Slice<const double> args,
    rust::Slice<const std::uint64_t> targets,
    rust::Str tag);
void detector_error_model_append_repeat_block(
    DetectorErrorModelHandle &handle,
    std::uint64_t repeat_count,
    const DetectorErrorModelHandle &body, rust::Str tag);
std::unique_ptr<DetectorErrorModelHandle> detector_error_model_shortest_graphlike_error(
    const DetectorErrorModelHandle &handle,
    bool ignore_ungraphlike_errors);
rust::String detector_error_model_shortest_error_sat_problem(
    const DetectorErrorModelHandle &handle,
    rust::Str format_name);
rust::String detector_error_model_likeliest_error_sat_problem(
    const DetectorErrorModelHandle &handle,
    std::int32_t quantization,
    rust::Str format_name);
std::unique_ptr<TableauHandle> tableau_clone(const TableauHandle &handle);
bool tableau_equals(const TableauHandle &left, const TableauHandle &right);
std::unique_ptr<TableauHandle> tableau_add(
    const TableauHandle &left,
    const TableauHandle &right);
void tableau_add_assign(TableauHandle &left, const TableauHandle &right);
void tableau_append(
    TableauHandle &handle,
    const TableauHandle &gate,
    rust::Slice<const std::size_t> targets);
void tableau_prepend(
    TableauHandle &handle,
    const TableauHandle &gate,
    rust::Slice<const std::size_t> targets);
std::unique_ptr<TableauHandle> tableau_inverse(const TableauHandle &handle, bool unsigned_only);
std::unique_ptr<TableauHandle> tableau_raised_to(const TableauHandle &handle, std::int64_t exponent);
int tableau_sign(const TableauHandle &handle, PauliAxis axis, size_t target);
uint8_t tableau_output_pauli(
    const TableauHandle &handle, PauliAxis axis, size_t input, size_t output, bool inverse);
std::unique_ptr<PauliStringHandle> tableau_output(
    const TableauHandle &handle, PauliAxis axis, size_t target, bool inverse, bool unsigned_only);
std::unique_ptr<PauliStringHandle> tableau_conjugate_pauli_string(
    const TableauHandle &handle,
    const PauliStringHandle &pauli_string);
std::unique_ptr<PauliStringHandle> tableau_conjugate_pauli_string_within(
    const TableauHandle &handle,
    const PauliStringHandle &pauli_string,
    rust::Slice<const std::size_t> targets,
    bool inverse);
rust::Vec<OwnedPauliString> owned_paulis(std::vector<stim::PauliString<W>> paulis);
rust::Vec<OwnedPauliString> tableau_to_stabilizers(const TableauHandle &handle, bool canonicalize);
rust::Vec<OwnedPauliString> tableau_simulator_canonical_stabilizers(const TableauSimulatorHandle &handle);
rust::Vec<float> state_vector_data(const stim::TableauSimulator<W> &sim, rust::Str endian);
rust::Vec<float> tableau_simulator_to_state_vector(const TableauSimulatorHandle &handle, rust::Str endian);
std::unique_ptr<CircuitHandle> tableau_to_circuit(
    const TableauHandle &handle,
    rust::Str method);
std::unique_ptr<PauliStringHandle> tableau_to_pauli_string(const TableauHandle &handle);
std::unique_ptr<TableauSimulatorHandle> tableau_simulator_clone(const TableauSimulatorHandle &handle);
std::size_t tableau_simulator_num_qubits(const TableauSimulatorHandle &handle);
void tableau_simulator_set_num_qubits(TableauSimulatorHandle &handle, std::size_t new_num_qubits);
std::unique_ptr<TableauHandle> tableau_simulator_current_inverse_tableau(
    const TableauSimulatorHandle &handle);
void tableau_simulator_set_inverse_tableau(
    TableauSimulatorHandle &handle,
    const TableauHandle &tableau);
rust::Vec<std::uint8_t> tableau_simulator_current_measurement_record(
    const TableauSimulatorHandle &handle);
void tableau_simulator_do_circuit(TableauSimulatorHandle &handle, const CircuitHandle &circuit);
void tableau_simulator_do_pauli_string(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &pauli_string);
void tableau_simulator_apply_gate(
    TableauSimulatorHandle &handle, rust::Str name, rust::Slice<const std::size_t> targets,
    rust::Slice<const double> args);
void tableau_simulator_do_tableau(
    TableauSimulatorHandle &handle,
    const TableauHandle &tableau,
    rust::Slice<const std::size_t> targets);
std::unique_ptr<PauliStringHandle> tableau_simulator_peek_bloch(
    TableauSimulatorHandle &handle,
    std::size_t target);
int tableau_simulator_peek_axis(TableauSimulatorHandle &handle, PauliAxis axis, size_t target);
bool tableau_simulator_measure(TableauSimulatorHandle &handle, std::size_t target);
rust::Vec<std::uint8_t> tableau_simulator_measure_many(
    TableauSimulatorHandle &handle,
    rust::Slice<const std::size_t> targets);
int tableau_simulator_peek_observable_expectation(
    const TableauSimulatorHandle &handle,
    const PauliStringHandle &observable);
bool tableau_simulator_measure_observable(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &observable,
    double flip_probability);
void tableau_simulator_postselect_observable(
    TableauSimulatorHandle &handle,
    const PauliStringHandle &observable,
    bool desired_value);
void tableau_simulator_postselect_axis(
    TableauSimulatorHandle &handle, PauliAxis axis, rust::Slice<const size_t> targets, bool desired_value);
TableauMeasureKickbackData tableau_simulator_measure_kickback(
    TableauSimulatorHandle &handle,
    std::size_t target);
std::unique_ptr<FrameSimulatorHandle> new_frame_simulator(
    std::size_t batch_size,
    bool disable_stabilizer_randomization,
    std::size_t num_qubits,
    std::uint64_t seed);
std::unique_ptr<FrameSimulatorHandle> frame_simulator_clone(const FrameSimulatorHandle &handle);
std::size_t frame_simulator_batch_size(const FrameSimulatorHandle &handle);
std::size_t frame_simulator_num_qubits(const FrameSimulatorHandle &handle);
std::size_t frame_simulator_num_measurements(const FrameSimulatorHandle &handle);
std::size_t frame_simulator_num_detectors(const FrameSimulatorHandle &handle);
std::size_t frame_simulator_num_observables(const FrameSimulatorHandle &handle);
void frame_simulator_clear(FrameSimulatorHandle &handle);
void frame_simulator_do_circuit(FrameSimulatorHandle &handle, const CircuitHandle &circuit);
void frame_simulator_set_pauli_flip(
    FrameSimulatorHandle &handle,
    std::uint8_t pauli,
    std::int64_t qubit_index,
    std::int64_t instance_index);
rust::Vec<OwnedPauliString> frame_simulator_peek_pauli_flips(const FrameSimulatorHandle &handle);
std::unique_ptr<PauliStringHandle> frame_simulator_peek_pauli_flip(
    const FrameSimulatorHandle &handle,
    std::int64_t instance_index);
void frame_simulator_broadcast_pauli_errors(
    FrameSimulatorHandle &handle,
    std::uint8_t pauli,
    rust::Slice<const bool> mask,
    std::size_t mask_num_qubits,
    float p);
rust::Vec<std::uint8_t> frame_simulator_generate_bernoulli_samples(
    FrameSimulatorHandle &handle,
    std::size_t num_samples,
    float p,
    bool bit_packed);
void frame_simulator_append_measurement_flips(
    FrameSimulatorHandle &handle,
    rust::Slice<const std::uint8_t> data,
    std::size_t num_measurements,
    bool bit_packed);
BitTableData frame_simulator_get_flips(
    const FrameSimulatorHandle &handle, FlipTableKind kind, bool bit_packed, bool transpose);
void frame_simulator_reseed(FrameSimulatorHandle &handle, std::uint64_t seed);
void tableau_simulator_reseed(TableauSimulatorHandle &handle, std::uint64_t seed);
std::unique_ptr<CliffordStringHandle> clifford_string_clone(const CliffordStringHandle &handle);
bool clifford_string_equals(const CliffordStringHandle &left, const CliffordStringHandle &right);
std::size_t clifford_string_num_qubits(const CliffordStringHandle &handle);
rust::String clifford_string_get_item_name(const CliffordStringHandle &handle, std::int64_t index);
void clifford_string_set_item(CliffordStringHandle &handle, std::int64_t index, rust::Str gate);
std::unique_ptr<CliffordStringHandle> clifford_string_get_slice(
    const CliffordStringHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length);
std::unique_ptr<CliffordStringHandle> clifford_string_add(
    const CliffordStringHandle &left,
    const CliffordStringHandle &right);
void clifford_string_add_assign(CliffordStringHandle &left, const CliffordStringHandle &right);
std::unique_ptr<CliffordStringHandle> clifford_string_mul(
    const CliffordStringHandle &left,
    const CliffordStringHandle &right);
void clifford_string_mul_assign(CliffordStringHandle &left, const CliffordStringHandle &right);
std::unique_ptr<CliffordStringHandle> clifford_string_repeat(
    const CliffordStringHandle &handle,
    std::uint64_t repetitions);
void clifford_string_repeat_assign(CliffordStringHandle &handle, std::uint64_t repetitions);
std::unique_ptr<CliffordStringHandle> clifford_string_pow(
    const CliffordStringHandle &handle,
    std::int64_t exponent);
void clifford_string_ipow(CliffordStringHandle &handle, std::int64_t exponent);
CliffordAxisOutputs clifford_string_axis_outputs(const CliffordStringHandle &handle, PauliAxis axis);
rust::String clifford_string_to_string(const CliffordStringHandle &handle);
rust::String clifford_string_to_repr(const CliffordStringHandle &handle);
std::unique_ptr<PauliStringHandle> pauli_string_from_flex_text(rust::Str text, bool &imag);
std::unique_ptr<PauliStringHandle> pauli_string_random_with_phase(std::size_t num_qubits, bool &imag);
void pauli_string_set_sign(PauliStringHandle &handle, bool negative);
bool pauli_string_product_assign(
    PauliStringHandle &left,
    bool left_imag,
    const PauliStringHandle &right,
    bool right_imag,
    bool tensor);
bool pauli_string_repeat_assign(PauliStringHandle &handle, bool imag, std::size_t power);
rust::Slice<const std::uint8_t> pauli_string_packed_bits(const PauliStringHandle &handle, bool zs);
std::unique_ptr<PauliStringHandle> pauli_string_from_packed(
    rust::Slice<const std::uint8_t> xs,
    rust::Slice<const std::uint8_t> zs,
    std::size_t num_qubits,
    bool negative);
std::unique_ptr<PauliStringHandle> pauli_string_conjugate_circuit(
    const PauliStringHandle &handle,
    const CircuitHandle &circuit,
    bool inverse);
std::unique_ptr<PauliStringHandle> pauli_string_clone(const PauliStringHandle &handle);
bool pauli_string_equals(const PauliStringHandle &left, const PauliStringHandle &right);
std::size_t pauli_string_num_qubits(const PauliStringHandle &handle);
std::size_t pauli_string_weight(const PauliStringHandle &handle);
std::uint8_t pauli_string_get_item(const PauliStringHandle &handle, std::int64_t index);
void pauli_string_set_item(PauliStringHandle &handle, std::int64_t index, std::uint8_t new_pauli);
std::unique_ptr<PauliStringHandle> pauli_string_get_slice(
    const PauliStringHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length);
std::unique_ptr<PauliStringHandle> pauli_string_random(std::size_t num_qubits);
std::unique_ptr<PauliStringIteratorHandle> pauli_string_iter_all(
    std::size_t num_qubits,
    std::size_t min_weight,
    std::size_t max_weight,
    bool allow_x,
    bool allow_y,
    bool allow_z);
std::unique_ptr<PauliStringIteratorHandle> pauli_string_iterator_clone(const PauliStringIteratorHandle &handle);
std::unique_ptr<PauliStringHandle> pauli_string_iterator_next(PauliStringIteratorHandle &handle);
bool pauli_string_commutes(
    const PauliStringHandle &handle,
    const PauliStringHandle &other);
rust::Vec<std::uint64_t> pauli_string_pauli_indices(
    const PauliStringHandle &handle,
    rust::Str included_paulis);
int pauli_string_sign_code(const PauliStringHandle &handle);
std::unique_ptr<TableauHandle> pauli_string_to_tableau(const PauliStringHandle &handle);
rust::String pauli_string_to_string(const PauliStringHandle &handle);
std::size_t tableau_num_qubits(const TableauHandle &handle);
rust::String tableau_to_string(const TableauHandle &handle);
rust::String tableau_to_repr(const TableauHandle &handle);
rust::Vec<float> tableau_to_unitary_matrix_data(const TableauHandle &handle, rust::Str endian);
rust::Vec<float> tableau_to_state_vector_data(const TableauHandle &handle, rust::Str endian);
std::unique_ptr<MeasurementSamplerHandle> circuit_compile_sampler(
    const CircuitHandle &handle, bool skip_reference_sample, std::uint64_t seed);
std::unique_ptr<MeasurementSamplerHandle> circuit_compile_sampler_with_reference(
    const CircuitHandle &handle, rust::Slice<const std::uint8_t> reference, std::uint64_t seed);
std::unique_ptr<DetectorSamplerHandle> circuit_compile_detector_sampler(
    const CircuitHandle &handle, std::uint64_t seed);
std::unique_ptr<DemSamplerHandle> detector_error_model_compile_sampler(
    const DetectorErrorModelHandle &handle, std::uint64_t seed);
std::unique_ptr<MeasurementsToDetectionEventsConverterHandle> circuit_compile_m2d_converter(
    const CircuitHandle &handle, bool skip_reference_sample);

class SmokeProbe final {
 public:
  SmokeProbe() = default;

  rust::String describe() const;
  std::uint64_t weighted_checksum(rust::Slice<const std::uint64_t> values) const;
};

std::unique_ptr<SmokeProbe> new_smoke_probe();

}  // namespace stimrs::bridge
