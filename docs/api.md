# Finding Stim operations in Rust

This map covers the 461 reference entries and five deprecated aliases shipped
with Stim 1.16.0. The binding uses Rust 1.88 or later. The C++ source, Python
reference and stubs come from the revision pinned in
[`stim-cxx/upstream.toml`](../stim-cxx/upstream.toml).

Look up a Python name without its `stim.` prefix. Rust paths start at the
[`stim` crate](https://docs.rs/stim/). For example, use `"H 0".parse::<stim::Circuit>()`
to construct a circuit from text or `stim::Circuit::new()` to start empty.

- Rust operators use traits. `impl Mul<u64> for Circuit` means `circuit * 3`.
  `impl Mul<Circuit> for u64` covers `3 * circuit`.
- Accessors such as `targets()` borrow data. Use `.to_vec()` or `.clone()`
  when a Python example calls for a separate copy.
- Array conversions use `ndarray`. Packed methods store the first bit of each
  row in the least significant bit of its first byte.
- `FlipSimulator::to_ndarray` returns one row per batch instance. Use
  `to_ndarray_with_options(bit_packed, false)` for Python's default axis order.
  Individual record getters also use one row per measurement, detector or observable.
- The measurement converter can append observables to the detector matrix and
  return a separate observable matrix in the same call. DEM file sampling accepts
  optional detector, observable, error and replay paths via `sample_write_with_options`.
- Coordinate filters skip NaN positions, including missing dimensions. An empty filter slice uses each
  operation's default, all detectors for diagrams and all detectors and
  observables for detecting regions. Use `AllDetectors` for a shared selection.
- For the full complex sign of a Pauli string use `phase()` or `complex_phase()`.
  The older `sign()` method returns the real sign component.
- Prefer `get` and `try_*` variants for runtime input. They return a
  `stim::Result` where indexing or a convenience method can panic.
  A circuit fragment may refer to an earlier measurement. Compilation
  checks the complete record, and interactive simulators count measurements
  already made on that simulator.
- `CircuitInstruction::new` checks raw `u32` indices and accepts typed
  `GateTarget` values, including borrowed slices of either type. For a custom target type, implement
  `stim::TryIntoGateTarget` or convert to `GateTarget` first.

## Checking an update

The tables below are the reviewed inventory. Run these commands from the workspace root.

```sh
just api
just conformance
```

The checker compares the [reference index](https://github.com/quantumlib/Stim/blob/v1.16.0/doc/python_api_reference_vDev.md)
and [Python stubs](https://github.com/quantumlib/Stim/blob/v1.16.0/doc/stim.pyi) to these rows. It then checks
each Rust target against the public pages and implementation anchors in rustdoc.
The conformance check compares the stubs to the installed wheel's public
names and the special methods declared in the stubs. It also compares gate
metadata and deterministic results for sampling, conversion, replay, both
interactive simulators, Crumble markers, tableaus, Pauli and Clifford strings,
and flows. Test other overloads and option combinations separately.

Run `python3 tools/check_api.py --upstream-only` to review names before rebuilding Rust. Add
`--previous-stub /path/to/old/stim.pyi` to see changes to parameters, defaults,
return types and overloads. For each change, update the binding and its tests,
then edit the corresponding table entry. Keep one row per upstream name and
enclose each Rust target in backticks.

## Module functions

| Python | Rust |
| --- | --- |
| `gate_data` | `GateData::new`, `Gate::ALL`, `Gate::data` |
| `main` | `main` |
| `read_shot_data_file` | `read_shot_data_file`, `read_shot_data_file_bit_packed`, `read_shot_data_file_separate_observables`, `read_shot_data_file_bit_packed_separate_observables` |
| `target_combined_paulis` | `GateTarget::combined_paulis`, `PauliString::to_combined_pauli_targets` |
| `target_combiner` | `GateTarget::combiner` |
| `target_inv` | `GateTarget::qubit`, `GateTarget::inverted` |
| `target_logical_observable_id` | `DemTarget::logical_observable_id` |
| `target_pauli` | `GateTarget::pauli` |
| `target_rec` | `GateTarget::rec` |
| `target_relative_detector_id` | `DemTarget::relative_detector_id` |
| `target_separator` | `DemTarget::separator` |
| `target_sweep_bit` | `GateTarget::sweep_bit` |
| `target_x` | `GateTarget::x` |
| `target_y` | `GateTarget::y` |
| `target_z` | `GateTarget::z` |
| `write_shot_data_file` | `write_shot_data_file`, `write_shot_data_file_bit_packed` |

## Circuit

| Python | Rust |
| --- | --- |
| `Circuit` | `Circuit` |
| `Circuit.__add__` | `impl Add for Circuit` |
| `Circuit.__eq__` | `impl PartialEq for Circuit` |
| `Circuit.__getitem__` | `Circuit::get`, `Circuit::slice` |
| `Circuit.__iadd__` | `impl AddAssign for Circuit` |
| `Circuit.__imul__` | `impl MulAssign<u64> for Circuit` |
| `Circuit.__init__` | `Circuit::new`, `impl FromStr for Circuit` |
| `Circuit.__len__` | `Circuit::len` |
| `Circuit.__mul__` | `impl Mul<u64> for Circuit`, `Circuit::try_repeat` |
| `Circuit.__ne__` | `impl PartialEq for Circuit` |
| `Circuit.__repr__` | `impl Debug for Circuit` |
| `Circuit.__rmul__` | `impl Mul<Circuit> for u64` |
| `Circuit.__str__` | `impl Display for Circuit` |
| `Circuit.append` | `Circuit::append`, `Circuit::append_gate_targets`, `Circuit::append_gate_targets_with_tag`, `Circuit::append_instruction`, `Circuit::append_operation`, `Circuit::append_repeat_block` |
| `Circuit.append_from_stim_program_text` | `Circuit::append_from_stim_program_text` |
| `Circuit.approx_equals` | `Circuit::approx_equals` |
| `Circuit.clear` | `Circuit::clear` |
| `Circuit.compile_detector_sampler` | `Circuit::compile_detector_sampler`, `Circuit::compile_detector_sampler_with_seed`, `Circuit::try_compile_detector_sampler` |
| `Circuit.compile_m2d_converter` | `Circuit::compile_m2d_converter`, `Circuit::try_compile_m2d_converter` |
| `Circuit.compile_sampler` | `Circuit::compile_sampler`, `Circuit::compile_sampler_with_seed`, `Circuit::try_compile_sampler`, `Circuit::compile_sampler_with_reference`, `Circuit::compile_sampler_with_reference_bit_packed` |
| `Circuit.copy` | `impl Clone for Circuit` |
| `Circuit.count_determined_measurements` | `Circuit::count_determined_measurements`, `Circuit::try_count_determined_measurements` |
| `Circuit.decomposed` | `Circuit::decomposed`, `Circuit::try_decomposed` |
| `Circuit.detecting_regions` | `Circuit::detecting_regions`, `Circuit::detecting_regions_with_options`, `Circuit::detecting_regions_with_filters` |
| `Circuit.detector_error_model` | `Circuit::detector_error_model`, `Circuit::detector_error_model_with_options` |
| `Circuit.diagram` | `Circuit::diagram`, `Circuit::diagram_with_tick`, `Circuit::diagram_with_tick_range`, `Circuit::diagram_with_filters` |
| `Circuit.explain_detector_error_model_errors` | `Circuit::explain_detector_error_model_errors` |
| `Circuit.flattened` | `Circuit::flattened`, `Circuit::try_flattened` |
| `Circuit.flow_generators` | `Circuit::flow_generators` |
| `Circuit.from_file` | `Circuit::from_file` |
| `Circuit.generated` | `Circuit::generated`, `Circuit::generated_with_noise` |
| `Circuit.get_detector_coordinates` | `Circuit::get_detector_coordinates` |
| `Circuit.get_final_qubit_coordinates` | `Circuit::get_final_qubit_coordinates` |
| `Circuit.has_all_flows` | `Circuit::has_all_flows` |
| `Circuit.has_flow` | `Circuit::has_flow` |
| `Circuit.insert` | `Circuit::insert` |
| `Circuit.inverse` | `Circuit::inverse` |
| `Circuit.likeliest_error_sat_problem` | `Circuit::likeliest_error_sat_problem`, `Circuit::likeliest_error_sat_problem_with_options` |
| `Circuit.missing_detectors` | `Circuit::missing_detectors`, `Circuit::try_missing_detectors` |
| `Circuit.num_detectors` | `Circuit::num_detectors` |
| `Circuit.num_measurements` | `Circuit::num_measurements` |
| `Circuit.num_observables` | `Circuit::num_observables` |
| `Circuit.num_qubits` | `Circuit::num_qubits` |
| `Circuit.num_sweep_bits` | `Circuit::num_sweep_bits` |
| `Circuit.num_ticks` | `Circuit::num_ticks` |
| `Circuit.pop` | `Circuit::pop` |
| `Circuit.reference_detector_and_observable_signs` | `Circuit::reference_detector_and_observable_signs`, `Circuit::reference_detector_and_observable_signs_bit_packed`, `Circuit::try_reference_detector_and_observable_signs_bit_packed` |
| `Circuit.reference_sample` | `Circuit::reference_sample`, `Circuit::reference_sample_bit_packed`, `Circuit::try_reference_sample_bit_packed` |
| `Circuit.search_for_undetectable_logical_errors` | `Circuit::search_for_undetectable_logical_errors` |
| `Circuit.shortest_error_sat_problem` | `Circuit::shortest_error_sat_problem`, `Circuit::shortest_error_sat_problem_with_format` |
| `Circuit.shortest_graphlike_error` | `Circuit::shortest_graphlike_error`, `Circuit::shortest_graphlike_error_with_options` |
| `Circuit.solve_flow_measurements` | `Circuit::solve_flow_measurements` |
| `Circuit.time_reversed_for_flows` | `Circuit::time_reversed_for_flows` |
| `Circuit.to_crumble_url` | `Circuit::to_crumble_url`, `Circuit::to_crumble_url_with_marks` |
| `Circuit.to_file` | `Circuit::to_file` |
| `Circuit.to_qasm` | `Circuit::to_qasm` |
| `Circuit.to_quirk_url` | `Circuit::to_quirk_url` |
| `Circuit.to_tableau` | `Circuit::to_tableau` |
| `Circuit.with_inlined_feedback` | `Circuit::with_inlined_feedback`, `Circuit::try_with_inlined_feedback` |
| `Circuit.without_noise` | `Circuit::without_noise` |
| `Circuit.without_tags` | `Circuit::without_tags` |

## CircuitErrorLocation

| Python | Rust |
| --- | --- |
| `CircuitErrorLocation` | `CircuitErrorLocation` |
| `CircuitErrorLocation.__init__` | `CircuitErrorLocation::new` |
| `CircuitErrorLocation.flipped_measurement` | `CircuitErrorLocation::flipped_measurement` |
| `CircuitErrorLocation.flipped_pauli_product` | `CircuitErrorLocation::flipped_pauli_product` |
| `CircuitErrorLocation.instruction_targets` | `CircuitErrorLocation::instruction_targets` |
| `CircuitErrorLocation.noise_tag` | `CircuitErrorLocation::noise_tag` |
| `CircuitErrorLocation.stack_frames` | `CircuitErrorLocation::stack_frames` |
| `CircuitErrorLocation.tick_offset` | `CircuitErrorLocation::tick_offset` |

## CircuitErrorLocationStackFrame

| Python | Rust |
| --- | --- |
| `CircuitErrorLocationStackFrame` | `CircuitErrorLocationStackFrame` |
| `CircuitErrorLocationStackFrame.__init__` | `CircuitErrorLocationStackFrame::new` |
| `CircuitErrorLocationStackFrame.instruction_offset` | `CircuitErrorLocationStackFrame::instruction_offset` |
| `CircuitErrorLocationStackFrame.instruction_repetitions_arg` | `CircuitErrorLocationStackFrame::instruction_repetitions_arg` |
| `CircuitErrorLocationStackFrame.iteration_index` | `CircuitErrorLocationStackFrame::iteration_index` |

## CircuitInstruction

| Python | Rust |
| --- | --- |
| `CircuitInstruction` | `CircuitInstruction` |
| `CircuitInstruction.__eq__` | `impl PartialEq for CircuitInstruction` |
| `CircuitInstruction.__init__` | `CircuitInstruction::new`, `impl FromStr for CircuitInstruction` |
| `CircuitInstruction.__ne__` | `impl PartialEq for CircuitInstruction` |
| `CircuitInstruction.__repr__` | `impl Debug for CircuitInstruction` |
| `CircuitInstruction.__str__` | `impl Display for CircuitInstruction` |
| `CircuitInstruction.gate_args_copy` | `CircuitInstruction::gate_args` |
| `CircuitInstruction.name` | `CircuitInstruction::name` |
| `CircuitInstruction.num_measurements` | `CircuitInstruction::num_measurements` |
| `CircuitInstruction.tag` | `CircuitInstruction::tag` |
| `CircuitInstruction.target_groups` | `CircuitInstruction::target_groups` |
| `CircuitInstruction.targets_copy` | `CircuitInstruction::targets` |

## CircuitRepeatBlock

| Python | Rust |
| --- | --- |
| `CircuitRepeatBlock` | `CircuitRepeatBlock` |
| `CircuitRepeatBlock.__eq__` | `impl PartialEq for CircuitRepeatBlock` |
| `CircuitRepeatBlock.__init__` | `CircuitRepeatBlock::new` |
| `CircuitRepeatBlock.__ne__` | `impl PartialEq for CircuitRepeatBlock` |
| `CircuitRepeatBlock.__repr__` | `impl Debug for CircuitRepeatBlock` |
| `CircuitRepeatBlock.body_copy` | `CircuitRepeatBlock::body` |
| `CircuitRepeatBlock.name` | `CircuitRepeatBlock::name` |
| `CircuitRepeatBlock.num_measurements` | `CircuitRepeatBlock::num_measurements` |
| `CircuitRepeatBlock.repeat_count` | `CircuitRepeatBlock::repeat_count` |
| `CircuitRepeatBlock.tag` | `CircuitRepeatBlock::tag` |

## CircuitTargetsInsideInstruction

| Python | Rust |
| --- | --- |
| `CircuitTargetsInsideInstruction` | `CircuitTargetsInsideInstruction` |
| `CircuitTargetsInsideInstruction.__init__` | `CircuitTargetsInsideInstruction::new` |
| `CircuitTargetsInsideInstruction.args` | `CircuitTargetsInsideInstruction::args` |
| `CircuitTargetsInsideInstruction.gate` | `CircuitTargetsInsideInstruction::gate` |
| `CircuitTargetsInsideInstruction.tag` | `CircuitTargetsInsideInstruction::tag` |
| `CircuitTargetsInsideInstruction.target_range_end` | `CircuitTargetsInsideInstruction::target_range_end` |
| `CircuitTargetsInsideInstruction.target_range_start` | `CircuitTargetsInsideInstruction::target_range_start` |
| `CircuitTargetsInsideInstruction.targets_in_range` | `CircuitTargetsInsideInstruction::targets_in_range` |

## CliffordString

| Python | Rust |
| --- | --- |
| `CliffordString` | `CliffordString` |
| `CliffordString.__add__` | `impl Add for CliffordString` |
| `CliffordString.__eq__` | `impl PartialEq for CliffordString` |
| `CliffordString.__getitem__` | `CliffordString::get`, `CliffordString::slice` |
| `CliffordString.__iadd__` | `impl AddAssign for CliffordString` |
| `CliffordString.__imul__` | `impl MulAssign<u64> for CliffordString`, `impl MulAssign for CliffordString` |
| `CliffordString.__init__` | `CliffordString::new`, `CliffordString::try_new`, `CliffordString::from_pauli_string`, `CliffordString::from_circuit`, `impl FromStr for CliffordString` |
| `CliffordString.__ipow__` | `CliffordString::ipow` |
| `CliffordString.__len__` | `CliffordString::len` |
| `CliffordString.__mul__` | `impl Mul<u64> for CliffordString`, `impl Mul for CliffordString`, `CliffordString::try_repeat` |
| `CliffordString.__ne__` | `impl PartialEq for CliffordString` |
| `CliffordString.__pow__` | `CliffordString::pow` |
| `CliffordString.__repr__` | `impl Debug for CliffordString` |
| `CliffordString.__rmul__` | `impl Mul<CliffordString> for u64` |
| `CliffordString.__setitem__` | `CliffordString::set` |
| `CliffordString.__str__` | `impl Display for CliffordString` |
| `CliffordString.all_cliffords_string` | `CliffordString::all_cliffords_string` |
| `CliffordString.copy` | `impl Clone for CliffordString` |
| `CliffordString.random` | `CliffordString::random`, `CliffordString::try_random` |
| `CliffordString.x_outputs` | `CliffordString::x_outputs`, `CliffordString::x_outputs_bit_packed` |
| `CliffordString.y_outputs` | `CliffordString::y_outputs`, `CliffordString::y_outputs_bit_packed` |
| `CliffordString.z_outputs` | `CliffordString::z_outputs`, `CliffordString::z_outputs_bit_packed` |

## CompiledDemSampler

| Python | Rust |
| --- | --- |
| `CompiledDemSampler` | `DemSampler` |
| `CompiledDemSampler.sample` | `DemSampler::sample`, `DemSampler::sample_bit_packed`, `DemSampler::sample_replay`, `DemSampler::sample_bit_packed_replay`, `DemSampler::try_sample_bit_packed` |
| `CompiledDemSampler.sample_write` | `DemSampler::sample_write`, `DemSampler::sample_write_with_options`, `DemSampler::sample_write_with_errors`, `DemSampler::sample_write_replay`, `DemSampler::sample_write_replay_with_errors` |

## CompiledDetectorSampler

| Python | Rust |
| --- | --- |
| `CompiledDetectorSampler` | `DetectorSampler` |
| `CompiledDetectorSampler.__init__` | `Circuit::compile_detector_sampler`, `Circuit::compile_detector_sampler_with_seed` |
| `CompiledDetectorSampler.__repr__` | `impl Debug for DetectorSampler` |
| `CompiledDetectorSampler.sample` | `DetectorSampler::sample`, `DetectorSampler::sample_bit_packed`, `DetectorSampler::sample_separate_observables`, `DetectorSampler::sample_bit_packed_separate_observables`, `DetectorSampler::sample_prepend_observables`, `DetectorSampler::sample_append_observables`, `DetectorSampler::try_sample_bit_packed`, `DetectorSampler::sample_bit_packed_with_observables` |
| `CompiledDetectorSampler.sample_write` | `DetectorSampler::sample_write`, `DetectorSampler::sample_write_separate_observables`, `DetectorSampler::sample_write_with_observables` |

## CompiledMeasurementSampler

| Python | Rust |
| --- | --- |
| `CompiledMeasurementSampler` | `MeasurementSampler` |
| `CompiledMeasurementSampler.__init__` | `Circuit::compile_sampler`, `Circuit::compile_sampler_with_seed`, `Circuit::compile_sampler_with_reference`, `Circuit::compile_sampler_with_reference_bit_packed` |
| `CompiledMeasurementSampler.__repr__` | `impl Debug for MeasurementSampler` |
| `CompiledMeasurementSampler.sample` | `MeasurementSampler::sample`, `MeasurementSampler::sample_bit_packed`, `MeasurementSampler::try_sample_bit_packed` |
| `CompiledMeasurementSampler.sample_write` | `MeasurementSampler::sample_write` |

## CompiledMeasurementsToDetectionEventsConverter

| Python | Rust |
| --- | --- |
| `CompiledMeasurementsToDetectionEventsConverter` | `MeasurementsToDetectionEventsConverter` |
| `CompiledMeasurementsToDetectionEventsConverter.__init__` | `Circuit::compile_m2d_converter` |
| `CompiledMeasurementsToDetectionEventsConverter.__repr__` | `impl Debug for MeasurementsToDetectionEventsConverter` |
| `CompiledMeasurementsToDetectionEventsConverter.convert` | `MeasurementsToDetectionEventsConverter::convert`, `MeasurementsToDetectionEventsConverter::convert_measurements`, `MeasurementsToDetectionEventsConverter::convert_measurements_and_sweep_bits`, `MeasurementsToDetectionEventsConverter::convert_measurements_and_sweep_bits_bit_packed`, `MeasurementsToDetectionEventsConverter::convert_measurements_and_sweep_bits_bit_packed_separate_observables`, `MeasurementsToDetectionEventsConverter::convert_measurements_and_sweep_bits_separate_observables`, `MeasurementsToDetectionEventsConverter::convert_measurements_bit_packed`, `MeasurementsToDetectionEventsConverter::convert_measurements_bit_packed_separate_observables`, `MeasurementsToDetectionEventsConverter::convert_measurements_separate_observables`, `MeasurementsToDetectionEventsConverter::try_convert_bit_packed` |
| `CompiledMeasurementsToDetectionEventsConverter.convert_file` | `MeasurementsToDetectionEventsConverter::convert_file` |

## DemInstruction

| Python | Rust |
| --- | --- |
| `DemInstruction` | `DemInstruction` |
| `DemInstruction.__eq__` | `impl PartialEq for DemInstruction` |
| `DemInstruction.__init__` | `DemInstruction::new`, `impl FromStr for DemInstruction` |
| `DemInstruction.__ne__` | `impl PartialEq for DemInstruction` |
| `DemInstruction.__repr__` | `impl Debug for DemInstruction` |
| `DemInstruction.__str__` | `impl Display for DemInstruction` |
| `DemInstruction.args_copy` | `DemInstruction::args` |
| `DemInstruction.tag` | `DemInstruction::tag` |
| `DemInstruction.target_groups` | `DemInstruction::target_groups` |
| `DemInstruction.targets_copy` | `DemInstruction::targets` |
| `DemInstruction.type` | `DemInstruction::r#type`, `impl FromStr for DemInstructionType` |

## DemRepeatBlock

| Python | Rust |
| --- | --- |
| `DemRepeatBlock` | `DemRepeatBlock` |
| `DemRepeatBlock.__eq__` | `impl PartialEq for DemRepeatBlock` |
| `DemRepeatBlock.__init__` | `DemRepeatBlock::new`, `DemRepeatBlock::with_tag` |
| `DemRepeatBlock.__ne__` | `impl PartialEq for DemRepeatBlock` |
| `DemRepeatBlock.__repr__` | `impl Debug for DemRepeatBlock` |
| `DemRepeatBlock.body_copy` | `DemRepeatBlock::body` |
| `DemRepeatBlock.repeat_count` | `DemRepeatBlock::repeat_count` |
| `DemRepeatBlock.type` | `DemRepeatBlock::r#type` |

## DemTarget

| Python | Rust |
| --- | --- |
| `DemTarget` | `DemTarget` |
| `DemTarget.__eq__` | `impl PartialEq for DemTarget` |
| `DemTarget.__init__` | `impl FromStr for DemTarget` |
| `DemTarget.__ne__` | `impl PartialEq for DemTarget` |
| `DemTarget.__repr__` | `impl Debug for DemTarget` |
| `DemTarget.__str__` | `impl Display for DemTarget` |
| `DemTarget.is_logical_observable_id` | `DemTarget::is_logical_observable_id` |
| `DemTarget.is_relative_detector_id` | `DemTarget::is_relative_detector_id` |
| `DemTarget.is_separator` | `DemTarget::is_separator` |
| `DemTarget.logical_observable_id` | `DemTarget::logical_observable_id` |
| `DemTarget.relative_detector_id` | `DemTarget::relative_detector_id` |
| `DemTarget.separator` | `DemTarget::separator` |
| `DemTarget.val` | `DemTarget::val` |

## DemTargetWithCoords

| Python | Rust |
| --- | --- |
| `DemTargetWithCoords` | `DemTargetWithCoords` |
| `DemTargetWithCoords.__init__` | `DemTargetWithCoords::new` |
| `DemTargetWithCoords.coords` | `DemTargetWithCoords::coords` |
| `DemTargetWithCoords.dem_target` | `DemTargetWithCoords::dem_target` |

## DetectorErrorModel

| Python | Rust |
| --- | --- |
| `DetectorErrorModel` | `DetectorErrorModel` |
| `DetectorErrorModel.__add__` | `impl Add for DetectorErrorModel` |
| `DetectorErrorModel.__eq__` | `impl PartialEq for DetectorErrorModel` |
| `DetectorErrorModel.__getitem__` | `DetectorErrorModel::get`, `DetectorErrorModel::slice` |
| `DetectorErrorModel.__iadd__` | `impl AddAssign for DetectorErrorModel` |
| `DetectorErrorModel.__imul__` | `impl MulAssign<u64> for DetectorErrorModel` |
| `DetectorErrorModel.__init__` | `DetectorErrorModel::new`, `impl FromStr for DetectorErrorModel` |
| `DetectorErrorModel.__len__` | `DetectorErrorModel::len` |
| `DetectorErrorModel.__mul__` | `impl Mul<u64> for DetectorErrorModel`, `DetectorErrorModel::try_repeat` |
| `DetectorErrorModel.__ne__` | `impl PartialEq for DetectorErrorModel` |
| `DetectorErrorModel.__repr__` | `impl Debug for DetectorErrorModel` |
| `DetectorErrorModel.__rmul__` | `impl Mul<DetectorErrorModel> for u64` |
| `DetectorErrorModel.__str__` | `impl Display for DetectorErrorModel` |
| `DetectorErrorModel.append` | `DetectorErrorModel::append`, `DetectorErrorModel::append_operation`, `DetectorErrorModel::append_dem_instruction`, `DetectorErrorModel::append_dem_repeat_block`, `DetectorErrorModel::append_detector_error_model` |
| `DetectorErrorModel.approx_equals` | `DetectorErrorModel::approx_equals` |
| `DetectorErrorModel.clear` | `DetectorErrorModel::clear` |
| `DetectorErrorModel.compile_sampler` | `DetectorErrorModel::compile_sampler`, `DetectorErrorModel::compile_sampler_with_seed`, `DetectorErrorModel::try_compile_sampler` |
| `DetectorErrorModel.copy` | `impl Clone for DetectorErrorModel` |
| `DetectorErrorModel.diagram` | `DetectorErrorModel::diagram`, `DetectorErrorModel::try_diagram` |
| `DetectorErrorModel.flattened` | `DetectorErrorModel::flattened`, `DetectorErrorModel::try_flattened` |
| `DetectorErrorModel.from_file` | `DetectorErrorModel::from_file` |
| `DetectorErrorModel.get_detector_coordinates` | `DetectorErrorModel::get_detector_coordinates` |
| `DetectorErrorModel.num_detectors` | `DetectorErrorModel::num_detectors` |
| `DetectorErrorModel.num_errors` | `DetectorErrorModel::num_errors` |
| `DetectorErrorModel.num_observables` | `DetectorErrorModel::num_observables` |
| `DetectorErrorModel.rounded` | `DetectorErrorModel::rounded` |
| `DetectorErrorModel.shortest_graphlike_error` | `DetectorErrorModel::shortest_graphlike_error` |
| `DetectorErrorModel.to_file` | `DetectorErrorModel::to_file` |
| `DetectorErrorModel.without_tags` | `DetectorErrorModel::without_tags` |

## ExplainedError

| Python | Rust |
| --- | --- |
| `ExplainedError` | `ExplainedError` |
| `ExplainedError.__init__` | `ExplainedError::new` |
| `ExplainedError.circuit_error_locations` | `ExplainedError::circuit_error_locations` |
| `ExplainedError.dem_error_terms` | `ExplainedError::dem_error_terms` |

## FlipSimulator

| Python | Rust |
| --- | --- |
| `FlipSimulator` | `FlipSimulator` |
| `FlipSimulator.__init__` | `FlipSimulator::new`, `FlipSimulator::try_new` |
| `FlipSimulator.append_measurement_flips` | `FlipSimulator::append_measurement_flips`, `FlipSimulator::append_measurement_flips_bit_packed` |
| `FlipSimulator.batch_size` | `FlipSimulator::batch_size` |
| `FlipSimulator.broadcast_pauli_errors` | `FlipSimulator::broadcast_pauli_errors` |
| `FlipSimulator.clear` | `FlipSimulator::clear` |
| `FlipSimulator.copy` | `impl Clone for FlipSimulator`, `FlipSimulator::copy_with_seed` |
| `FlipSimulator.do` | `FlipSimulator::r#do`, `FlipSimulator::try_do_circuit` |
| `FlipSimulator.generate_bernoulli_samples` | `FlipSimulator::generate_bernoulli_samples` |
| `FlipSimulator.get_detector_flips` | `FlipSimulator::get_detector_flips` |
| `FlipSimulator.get_measurement_flips` | `FlipSimulator::get_measurement_flips` |
| `FlipSimulator.get_observable_flips` | `FlipSimulator::get_observable_flips` |
| `FlipSimulator.num_detectors` | `FlipSimulator::num_detectors` |
| `FlipSimulator.num_measurements` | `FlipSimulator::num_measurements` |
| `FlipSimulator.num_observables` | `FlipSimulator::num_observables` |
| `FlipSimulator.num_qubits` | `FlipSimulator::num_qubits` |
| `FlipSimulator.peek_pauli_flips` | `FlipSimulator::peek_pauli_flips`, `FlipSimulator::peek_pauli_flip` |
| `FlipSimulator.set_pauli_flip` | `FlipSimulator::set_pauli_flip` |
| `FlipSimulator.to_numpy` | `FlipSimulator::to_ndarray`, `FlipSimulator::to_ndarray_with_options` |

## FlippedMeasurement

| Python | Rust |
| --- | --- |
| `FlippedMeasurement` | `FlippedMeasurement` |
| `FlippedMeasurement.__init__` | `FlippedMeasurement::new` |
| `FlippedMeasurement.observable` | `FlippedMeasurement::observable` |
| `FlippedMeasurement.record_index` | `FlippedMeasurement::record_index` |

## Flow

| Python | Rust |
| --- | --- |
| `Flow` | `Flow` |
| `Flow.__eq__` | `impl PartialEq for Flow` |
| `Flow.__init__` | `Flow::new`, `impl FromStr for Flow`, `Flow::from_parts` |
| `Flow.__mul__` | `impl Mul for Flow`, `Flow::try_mul` |
| `Flow.__ne__` | `impl PartialEq for Flow` |
| `Flow.__repr__` | `impl Debug for Flow` |
| `Flow.__str__` | `impl Display for Flow` |
| `Flow.included_observables_copy` | `Flow::included_observables` |
| `Flow.input_copy` | `Flow::input` |
| `Flow.measurements_copy` | `Flow::measurements` |
| `Flow.output_copy` | `Flow::output` |

## GateData

| Python | Rust |
| --- | --- |
| `GateData` | `GateData` |
| `GateData.__eq__` | `impl PartialEq for GateData` |
| `GateData.__init__` | `GateData::new` |
| `GateData.__ne__` | `impl PartialEq for GateData` |
| `GateData.__repr__` | `impl Debug for GateData` |
| `GateData.__str__` | `impl Display for GateData` |
| `GateData.aliases` | `GateData::aliases` |
| `GateData.flows` | `GateData::flows` |
| `GateData.generalized_inverse` | `GateData::generalized_inverse` |
| `GateData.hadamard_conjugated` | `GateData::hadamard_conjugated` |
| `GateData.inverse` | `GateData::inverse` |
| `GateData.is_noisy_gate` | `GateData::is_noisy_gate` |
| `GateData.is_reset` | `GateData::is_reset` |
| `GateData.is_single_qubit_gate` | `GateData::is_single_qubit_gate` |
| `GateData.is_symmetric_gate` | `GateData::is_symmetric_gate` |
| `GateData.is_two_qubit_gate` | `GateData::is_two_qubit_gate` |
| `GateData.is_unitary` | `GateData::is_unitary` |
| `GateData.name` | `GateData::name` |
| `GateData.num_parens_arguments_range` | `GateData::num_parens_arguments_range` |
| `GateData.produces_measurements` | `GateData::produces_measurements` |
| `GateData.tableau` | `GateData::tableau` |
| `GateData.takes_measurement_record_targets` | `GateData::takes_measurement_record_targets` |
| `GateData.takes_pauli_targets` | `GateData::takes_pauli_targets` |
| `GateData.unitary_matrix` | `GateData::unitary_matrix` |

## GateTarget

| Python | Rust |
| --- | --- |
| `GateTarget` | `GateTarget` |
| `GateTarget.__eq__` | `impl PartialEq for GateTarget` |
| `GateTarget.__init__` | `GateTarget::qubit`, `impl FromStr for GateTarget`, `impl From<u32> for GateTarget` |
| `GateTarget.__ne__` | `impl PartialEq for GateTarget` |
| `GateTarget.__repr__` | `impl Debug for GateTarget` |
| `GateTarget.is_combiner` | `GateTarget::is_combiner` |
| `GateTarget.is_inverted_result_target` | `GateTarget::is_inverted_result_target` |
| `GateTarget.is_measurement_record_target` | `GateTarget::is_measurement_record_target` |
| `GateTarget.is_qubit_target` | `GateTarget::is_qubit_target` |
| `GateTarget.is_sweep_bit_target` | `GateTarget::is_sweep_bit_target` |
| `GateTarget.is_x_target` | `GateTarget::is_x_target` |
| `GateTarget.is_y_target` | `GateTarget::is_y_target` |
| `GateTarget.is_z_target` | `GateTarget::is_z_target` |
| `GateTarget.pauli_type` | `GateTarget::pauli_type` |
| `GateTarget.qubit_value` | `GateTarget::qubit_value` |
| `GateTarget.value` | `GateTarget::value` |

## GateTargetWithCoords

| Python | Rust |
| --- | --- |
| `GateTargetWithCoords` | `GateTargetWithCoords` |
| `GateTargetWithCoords.__init__` | `GateTargetWithCoords::new` |
| `GateTargetWithCoords.coords` | `GateTargetWithCoords::coords` |
| `GateTargetWithCoords.gate_target` | `GateTargetWithCoords::gate_target` |

## PauliString

| Python | Rust |
| --- | --- |
| `PauliString` | `PauliString` |
| `PauliString.__add__` | `impl Add for PauliString` |
| `PauliString.__eq__` | `impl PartialEq for PauliString` |
| `PauliString.__getitem__` | `PauliString::get`, `PauliString::slice` |
| `PauliString.__iadd__` | `impl AddAssign for PauliString` |
| `PauliString.__imul__` | `impl MulAssign<u64> for PauliString`, `impl MulAssign for PauliString`, `impl MulAssign<PauliPhase> for PauliString` |
| `PauliString.__init__` | `PauliString::new`, `PauliString::try_new`, `impl FromStr for PauliString`, `PauliString::from_paulis`, `PauliString::from_indexed_paulis`, `PauliString::from_pauli_groups` |
| `PauliString.__itruediv__` | `PauliString::div_assign_complex_unit`, `impl DivAssign<PauliPhase> for PauliString` |
| `PauliString.__len__` | `PauliString::len` |
| `PauliString.__mul__` | `impl Mul<u64> for PauliString`, `impl Mul for PauliString`, `impl Mul<PauliPhase> for PauliString` |
| `PauliString.__ne__` | `impl PartialEq for PauliString` |
| `PauliString.__neg__` | `impl Neg for PauliString` |
| `PauliString.__pos__` | `PauliString::pos` |
| `PauliString.__repr__` | `impl Debug for PauliString` |
| `PauliString.__rmul__` | `impl Mul<PauliString> for u64`, `impl Mul<PauliString> for PauliPhase` |
| `PauliString.__setitem__` | `PauliString::set` |
| `PauliString.__str__` | `impl Display for PauliString` |
| `PauliString.__truediv__` | `PauliString::div_complex_unit`, `impl Div<PauliPhase> for PauliString` |
| `PauliString.after` | `PauliString::after` |
| `PauliString.before` | `PauliString::before` |
| `PauliString.commutes` | `PauliString::commutes` |
| `PauliString.copy` | `impl Clone for PauliString` |
| `PauliString.from_numpy` | `PauliString::from_ndarray`, `PauliString::from_ndarray_bit_packed`, `PauliString::from_ndarray_with_phase`, `PauliString::from_ndarray_bit_packed_with_phase` |
| `PauliString.from_unitary_matrix` | `PauliString::from_unitary_matrix` |
| `PauliString.iter_all` | `PauliString::iter_all`, `PauliString::try_iter_all` |
| `PauliString.pauli_indices` | `PauliString::pauli_indices` |
| `PauliString.random` | `PauliString::random`, `PauliString::try_random`, `PauliString::random_with_imaginary`, `PauliString::try_random_with_imaginary` |
| `PauliString.sign` | `PauliString::phase`, `PauliString::complex_phase`, `PauliString::set_phase` |
| `PauliString.to_numpy` | `PauliString::to_ndarray`, `PauliString::to_ndarray_bit_packed` |
| `PauliString.to_tableau` | `PauliString::to_tableau`, `PauliString::try_to_tableau` |
| `PauliString.to_unitary_matrix` | `PauliString::to_unitary_matrix` |
| `PauliString.weight` | `PauliString::weight` |

## PauliStringIterator

| Python | Rust |
| --- | --- |
| `PauliStringIterator` | `PauliStringIterator` |
| `PauliStringIterator.__iter__` | `impl Iterator for PauliStringIterator` |
| `PauliStringIterator.__next__` | `impl Iterator for PauliStringIterator` |

## Tableau

| Python | Rust |
| --- | --- |
| `Tableau` | `Tableau` |
| `Tableau.__add__` | `impl Add for Tableau`, `Tableau::try_add` |
| `Tableau.__call__` | `Tableau::call`, `Tableau::try_conjugate` |
| `Tableau.__eq__` | `impl PartialEq for Tableau` |
| `Tableau.__iadd__` | `impl AddAssign for Tableau`, `Tableau::try_add_assign` |
| `Tableau.__init__` | `Tableau::new`, `Tableau::try_new` |
| `Tableau.__len__` | `Tableau::len` |
| `Tableau.__mul__` | `impl Mul for Tableau` |
| `Tableau.__ne__` | `impl PartialEq for Tableau` |
| `Tableau.__pow__` | `Tableau::pow` |
| `Tableau.__repr__` | `impl Debug for Tableau` |
| `Tableau.__str__` | `impl Display for Tableau` |
| `Tableau.append` | `Tableau::append` |
| `Tableau.copy` | `impl Clone for Tableau` |
| `Tableau.from_circuit` | `Circuit::to_tableau` |
| `Tableau.from_conjugated_generators` | `Tableau::from_conjugated_generators` |
| `Tableau.from_named_gate` | `Tableau::from_named_gate` |
| `Tableau.from_numpy` | `Tableau::from_ndarray`, `Tableau::from_ndarray_bit_packed` |
| `Tableau.from_stabilizers` | `Tableau::from_stabilizers` |
| `Tableau.from_state_vector` | `Tableau::from_state_vector` |
| `Tableau.from_unitary_matrix` | `Tableau::from_unitary_matrix` |
| `Tableau.inverse` | `Tableau::inverse` |
| `Tableau.inverse_x_output` | `Tableau::inverse_x_output`, `Tableau::try_inverse_x_output` |
| `Tableau.inverse_x_output_pauli` | `Tableau::inverse_x_output_pauli` |
| `Tableau.inverse_y_output` | `Tableau::inverse_y_output`, `Tableau::try_inverse_y_output` |
| `Tableau.inverse_y_output_pauli` | `Tableau::inverse_y_output_pauli` |
| `Tableau.inverse_z_output` | `Tableau::inverse_z_output`, `Tableau::try_inverse_z_output` |
| `Tableau.inverse_z_output_pauli` | `Tableau::inverse_z_output_pauli` |
| `Tableau.iter_all` | `Tableau::iter_all`, `Tableau::try_iter_all` |
| `Tableau.prepend` | `Tableau::prepend` |
| `Tableau.random` | `Tableau::random`, `Tableau::try_random` |
| `Tableau.then` | `Tableau::then` |
| `Tableau.to_circuit` | `Tableau::to_circuit`, `Tableau::to_circuit_with_method` |
| `Tableau.to_numpy` | `Tableau::to_ndarray`, `Tableau::to_ndarray_bit_packed` |
| `Tableau.to_pauli_string` | `Tableau::to_pauli_string` |
| `Tableau.to_stabilizers` | `Tableau::to_stabilizers` |
| `Tableau.to_state_vector` | `Tableau::to_state_vector`, `Tableau::try_to_state_vector` |
| `Tableau.to_unitary_matrix` | `Tableau::to_unitary_matrix`, `Tableau::try_to_unitary_matrix` |
| `Tableau.x_output` | `Tableau::x_output`, `Tableau::try_x_output` |
| `Tableau.x_output_pauli` | `Tableau::x_output_pauli` |
| `Tableau.x_sign` | `Tableau::x_sign` |
| `Tableau.y_output` | `Tableau::y_output`, `Tableau::try_y_output` |
| `Tableau.y_output_pauli` | `Tableau::y_output_pauli` |
| `Tableau.y_sign` | `Tableau::y_sign` |
| `Tableau.z_output` | `Tableau::z_output`, `Tableau::try_z_output` |
| `Tableau.z_output_pauli` | `Tableau::z_output_pauli` |
| `Tableau.z_sign` | `Tableau::z_sign` |

## TableauIterator

| Python | Rust |
| --- | --- |
| `TableauIterator` | `TableauIterator` |
| `TableauIterator.__iter__` | `impl Iterator for TableauIterator` |
| `TableauIterator.__next__` | `impl Iterator for TableauIterator` |

## TableauSimulator

| Python | Rust |
| --- | --- |
| `TableauSimulator` | `TableauSimulator` |
| `TableauSimulator.__init__` | `TableauSimulator::new`, `TableauSimulator::with_seed` |
| `TableauSimulator.c_xyz` | `TableauSimulator::c_xyz` |
| `TableauSimulator.c_zyx` | `TableauSimulator::c_zyx` |
| `TableauSimulator.canonical_stabilizers` | `TableauSimulator::canonical_stabilizers` |
| `TableauSimulator.cnot` | `TableauSimulator::cnot` |
| `TableauSimulator.copy` | `impl Clone for TableauSimulator`, `TableauSimulator::copy_with_seed` |
| `TableauSimulator.current_inverse_tableau` | `TableauSimulator::current_inverse_tableau` |
| `TableauSimulator.current_measurement_record` | `TableauSimulator::current_measurement_record` |
| `TableauSimulator.cx` | `TableauSimulator::cx` |
| `TableauSimulator.cy` | `TableauSimulator::cy` |
| `TableauSimulator.cz` | `TableauSimulator::cz` |
| `TableauSimulator.depolarize1` | `TableauSimulator::depolarize1` |
| `TableauSimulator.depolarize2` | `TableauSimulator::depolarize2` |
| `TableauSimulator.do` | `TableauSimulator::r#do` |
| `TableauSimulator.do_circuit` | `TableauSimulator::do_circuit`, `TableauSimulator::try_do_circuit` |
| `TableauSimulator.do_pauli_string` | `TableauSimulator::do_pauli_string`, `TableauSimulator::try_do_pauli_string` |
| `TableauSimulator.do_tableau` | `TableauSimulator::do_tableau`, `TableauSimulator::try_do_tableau` |
| `TableauSimulator.h` | `TableauSimulator::h` |
| `TableauSimulator.h_xy` | `TableauSimulator::h_xy` |
| `TableauSimulator.h_xz` | `TableauSimulator::h_xz` |
| `TableauSimulator.h_yz` | `TableauSimulator::h_yz` |
| `TableauSimulator.iswap` | `TableauSimulator::iswap` |
| `TableauSimulator.iswap_dag` | `TableauSimulator::iswap_dag` |
| `TableauSimulator.measure` | `TableauSimulator::measure`, `TableauSimulator::try_measure` |
| `TableauSimulator.measure_kickback` | `TableauSimulator::measure_kickback`, `TableauSimulator::try_measure_kickback` |
| `TableauSimulator.measure_many` | `TableauSimulator::measure_many`, `TableauSimulator::try_measure_many` |
| `TableauSimulator.measure_observable` | `TableauSimulator::measure_observable` |
| `TableauSimulator.num_qubits` | `TableauSimulator::num_qubits` |
| `TableauSimulator.peek_bloch` | `TableauSimulator::peek_bloch`, `TableauSimulator::try_peek_bloch` |
| `TableauSimulator.peek_observable_expectation` | `TableauSimulator::peek_observable_expectation` |
| `TableauSimulator.peek_x` | `TableauSimulator::peek_x`, `TableauSimulator::try_peek_x` |
| `TableauSimulator.peek_y` | `TableauSimulator::peek_y`, `TableauSimulator::try_peek_y` |
| `TableauSimulator.peek_z` | `TableauSimulator::peek_z`, `TableauSimulator::try_peek_z` |
| `TableauSimulator.postselect_observable` | `TableauSimulator::postselect_observable` |
| `TableauSimulator.postselect_x` | `TableauSimulator::postselect_x` |
| `TableauSimulator.postselect_y` | `TableauSimulator::postselect_y` |
| `TableauSimulator.postselect_z` | `TableauSimulator::postselect_z` |
| `TableauSimulator.reset` | `TableauSimulator::reset` |
| `TableauSimulator.reset_x` | `TableauSimulator::reset_x` |
| `TableauSimulator.reset_y` | `TableauSimulator::reset_y` |
| `TableauSimulator.reset_z` | `TableauSimulator::reset_z` |
| `TableauSimulator.s` | `TableauSimulator::s` |
| `TableauSimulator.s_dag` | `TableauSimulator::s_dag` |
| `TableauSimulator.set_inverse_tableau` | `TableauSimulator::set_inverse_tableau` |
| `TableauSimulator.set_num_qubits` | `TableauSimulator::set_num_qubits`, `TableauSimulator::try_set_num_qubits` |
| `TableauSimulator.set_state_from_stabilizers` | `TableauSimulator::set_state_from_stabilizers` |
| `TableauSimulator.set_state_from_state_vector` | `TableauSimulator::set_state_from_state_vector` |
| `TableauSimulator.sqrt_x` | `TableauSimulator::sqrt_x` |
| `TableauSimulator.sqrt_x_dag` | `TableauSimulator::sqrt_x_dag` |
| `TableauSimulator.sqrt_y` | `TableauSimulator::sqrt_y` |
| `TableauSimulator.sqrt_y_dag` | `TableauSimulator::sqrt_y_dag` |
| `TableauSimulator.state_vector` | `TableauSimulator::state_vector`, `TableauSimulator::try_state_vector` |
| `TableauSimulator.swap` | `TableauSimulator::swap` |
| `TableauSimulator.x` | `TableauSimulator::x` |
| `TableauSimulator.x_error` | `TableauSimulator::x_error` |
| `TableauSimulator.xcx` | `TableauSimulator::xcx` |
| `TableauSimulator.xcy` | `TableauSimulator::xcy` |
| `TableauSimulator.xcz` | `TableauSimulator::xcz` |
| `TableauSimulator.y` | `TableauSimulator::y` |
| `TableauSimulator.y_error` | `TableauSimulator::y_error` |
| `TableauSimulator.ycx` | `TableauSimulator::ycx` |
| `TableauSimulator.ycy` | `TableauSimulator::ycy` |
| `TableauSimulator.ycz` | `TableauSimulator::ycz` |
| `TableauSimulator.z` | `TableauSimulator::z` |
| `TableauSimulator.z_error` | `TableauSimulator::z_error` |
| `TableauSimulator.zcx` | `TableauSimulator::zcx` |
| `TableauSimulator.zcy` | `TableauSimulator::zcy` |
| `TableauSimulator.zcz` | `TableauSimulator::zcz` |

## Deprecated aliases

Stim still lists these in its Python stubs. The Rust column gives the current
operation to use, including the replacements recommended by upstream.

| Python | Rust |
| --- | --- |
| `Circuit.append_operation` | `Circuit::append`, `Circuit::append_gate_targets` |
| `Circuit.flattened_operations` | `Circuit::flattened`, `impl IntoIterator for Circuit` |
| `CompiledDetectorSampler.sample_bit_packed` | `DetectorSampler::sample_bit_packed` |
| `CompiledMeasurementSampler.sample_bit_packed` | `MeasurementSampler::sample_bit_packed` |
| `PauliString.extended_product` | `impl Mul for PauliString`, `PauliString::phase` |

## Rust-only utilities

These public Rust extensions have no matching Python name. The same audit
checks that they stay accessible in the generated Rust documentation.

| Operation | Rust |
| --- | --- |
| Read the source revision | `upstream_commit` |
| Generate a fresh seed | `random_seed` |
| Export a shortest-error SAT problem from a DEM | `DetectorErrorModel::shortest_error_sat_problem`, `DetectorErrorModel::shortest_error_sat_problem_with_format`, `DetectorErrorModel::try_shortest_error_sat_problem`, `DetectorErrorModel::try_shortest_error_sat_problem_with_format` |
| Export a likeliest-error SAT problem from a DEM | `DetectorErrorModel::likeliest_error_sat_problem`, `DetectorErrorModel::likeliest_error_sat_problem_with_options` |
| Read a repeat block's tag | `DemRepeatBlock::tag` |
| Make a uniform noise model | `noise::UniformDepolarizing::new` |
| Make an SI1000 noise model | `noise::Si1000::new` |
| Apply noise to a circuit | `Circuit::with_noise` |
| Define a custom noise model | `noise::NoiseModel`, `noise::NoiseModel::noisy_circuit` |
| Preserve MPP boundaries | `noise::NoiseModel::noisy_circuit_skipping_mpp_boundaries` |
