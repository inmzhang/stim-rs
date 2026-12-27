//! Low-level C++20 bridge to [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0).
//!
//! Most applications should use the [`stim` crate](https://docs.rs/stim/).
//! Both crates require Rust 1.88 or later.
//!
//! Native objects live behind owning [`cxx::UniquePtr`] handles. The bridge
//! borrows slices during calls, transfers owned results in Rust vectors and
//! maps exceptions from fallible native functions to [`cxx::Exception`].
//! Prefer the `try_*` methods when input sizes or target indices can be invalid.
//! Packed samples use one byte-aligned row per shot, least significant bit first.
//! Samplers reuse native frame storage and transpose small tiles directly into
//! the output vector. Sparse detector error models can copy set error bits
//! directly. Both paths use temporary storage independent of the shot count.
//!
//! # Build modes
//!
//! The crate packages the upstream C++ sources. When a release includes a
//! checksum for the target, the build can link a verified prebuilt archive.
//! Set `STIM_RS_BUILD_FROM_SOURCE=1` to force a source build. The C++20
//! compiler is also needed to compile the bridge when using an archive.
//! MSVC builds with a static C runtime compile Stim locally.
//! `DOCS_RS=1` is for documentation builds only and skips native compilation.
//!
//! [`build_metadata`] reports the selected target and mode. [`pinned_stim_commit`]
//! reports the revision in `upstream.toml` even when using a local override.
//! See the [repository guide](https://github.com/inmzhang/stim-rs#development)
//! for the API audit, conformance tests, benchmarks and upstream upgrades.
//!
//! ```
//! let circuit = stim_cxx::Circuit::from_stim_program_text("X 0\nM 0 1")?;
//! let mut sampler = circuit.try_compile_sampler(false, 42)?;
//! assert_eq!(sampler.try_sample_bit_packed(3)?, [1, 1, 1]);
//! # Ok::<(), cxx::Exception>(())
//! ```

macro_rules! bridge_handle {
    ($name:ident, $handle:ident, $clone:ident $(, $eq:ident)?) => {
        pub struct $name {
            pub(crate) inner: cxx::UniquePtr<crate::ffi::$handle>,
        }

        impl $name {
            pub(crate) fn inner(&self) -> &crate::ffi::$handle {
                &self.inner
            }

            fn inner_mut(&mut self) -> core::pin::Pin<&mut crate::ffi::$handle> {
                self.inner.pin_mut()
            }
        }

        impl Clone for $name {
            fn clone(&self) -> Self {
                Self { inner: crate::ffi::$clone(self.inner()) }
            }
        }

        $(
            impl PartialEq for $name {
                fn eq(&self, other: &Self) -> bool {
                    crate::ffi::$eq(self.inner(), other.inner())
                }
            }

            impl Eq for $name {}
        )?
    };
}

mod circuit;
mod dem;
mod metadata;
mod samplers;
mod simulators;
mod stabilizers;

pub use circuit::Circuit;
pub use dem::DetectorErrorModel;
pub use metadata::{
    BuildMetadata, GateData, SmokeProbe, build_metadata, gate_data, pinned_stim_commit,
};
pub use samplers::{
    DemSampler, DetectorSampler, MeasurementSampler, MeasurementsToDetectionEventsConverter,
    read_shot_data_file_packed, write_shot_data_file_bit_packed,
};
pub use simulators::{FlipSimulator, TableauSimulator};
pub use stabilizers::{CliffordString, PauliString, PauliStringIterator, Tableau, TableauIterator};

pub use ffi::{
    BitTableData, CircuitErrorLocationData, CircuitErrorLocationStackFrameData,
    CircuitTargetsInsideInstructionData, CircuitTopLevelItemData, CoordinateEntryData, CrumbleMark,
    DemSampleBatch, DemTargetWithCoordsData, DemTopLevelItemData, DetectingRegionEntryData,
    ExplainedErrorData, FlipTableKind, FlippedMeasurementData, GateTargetWithCoordsData,
    ObservableMode, PackedTableau, PauliAxis,
};

pub use ffi::{random_seed, run_cli};

pub use ffi::{FlowData, FlowRef, flow_from_parts, multiply_flows, parse_flow};

// Stim's py_get_slice trusts its caller and directly indexes native storage.
fn check_slice(len: usize, start: i64, step: i64, count: i64) {
    assert!(count >= 0 && step != 0, "invalid slice length or step");
    if count != 0 {
        let last = i128::from(start) + i128::from(count - 1) * i128::from(step);
        let range = 0..len as i128;
        assert!(
            range.contains(&i128::from(start)) && range.contains(&last),
            "slice out of range"
        );
    }
}

fn zeroed_bytes(len: usize) -> Vec<u8> {
    vec![0; len]
}

/// # Safety
/// The caller must initialize all bytes through `len` in the reserved allocation.
unsafe fn set_filled_len(dst: &mut Vec<u8>, len: usize) {
    assert!(len <= dst.capacity());
    // SAFETY: The native packer fills every byte of every row before this call.
    unsafe { dst.set_len(len) }
}

fn append_bytes(dst: &mut Vec<u8>, bytes: &[u8]) {
    dst.extend_from_slice(bytes);
}

#[allow(clippy::too_many_arguments)]
#[cxx::bridge(namespace = "stimrs::bridge")]
pub(crate) mod ffi {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum PauliAxis {
        X,
        Y,
        Z,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum FlipTableKind {
        X,
        Z,
        Measurements,
        Detectors,
        Observables,
    }

    struct CliffordAxisOutputs {
        paulis: UniquePtr<PauliStringHandle>,
        signs: Vec<u8>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum ObservableMode {
        Omit,
        Separate,
        Only,
        Prepend,
        Append,
        SeparateAndAppend,
    }

    extern "Rust" {
        fn zeroed_bytes(len: usize) -> Vec<u8>;
        unsafe fn set_filled_len(dst: &mut Vec<u8>, len: usize);
        fn append_bytes(dst: &mut Vec<u8>, bytes: &[u8]);
    }

    struct FlowRef<'a> {
        input: &'a PauliStringHandle,
        output: &'a PauliStringHandle,
        measurements: &'a [i32],
        observables: &'a [u64],
    }

    struct FlowData {
        text: String,
        input: UniquePtr<PauliStringHandle>,
        output: UniquePtr<PauliStringHandle>,
        measurements: Vec<i32>,
        observables: Vec<u64>,
    }

    struct FlowSolution {
        solved: bool,
        measurements: Vec<i32>,
    }

    struct DemSampleBatch {
        detectors: Vec<u8>,
        observables: Vec<u8>,
        errors: Vec<u8>,
    }

    struct DetectorSampleBatch {
        detectors: Vec<u8>,
        observables: Vec<u8>,
    }

    struct CircuitTopLevelItemData {
        is_repeat_block: bool,
        name: String,
        tag: String,
        gate_args: Vec<f64>,
        targets: Vec<u32>,
        repeat_count: u64,
    }

    struct DemTopLevelItemData {
        is_repeat_block: bool,
        instruction_type: String,
        tag: String,
        args: Vec<f64>,
        targets: Vec<u64>,
        repeat_count: u64,
    }

    struct PackedTableau {
        num_qubits: usize,
        x2x: Vec<u8>,
        x2z: Vec<u8>,
        z2x: Vec<u8>,
        z2z: Vec<u8>,
        x_signs: Vec<u8>,
        z_signs: Vec<u8>,
    }

    struct TableauMeasureKickbackData {
        result: bool,
        kickback: UniquePtr<PauliStringHandle>,
    }

    struct OwnedPauliString {
        inner: UniquePtr<PauliStringHandle>,
    }

    struct BitTableData {
        data: Vec<u8>,
        rows: u64,
        cols: u64,
        bit_packed: bool,
    }

    struct CoordinateEntryData {
        index: u64,
        coords: Vec<f64>,
    }

    struct DetectingRegionEntryData {
        target_index: u64,
        target_is_observable: bool,
        tick: u64,
        pauli: String,
    }

    struct GateTargetWithCoordsData {
        raw_target: u32,
        coords: Vec<f64>,
    }

    struct DemTargetWithCoordsData {
        dem_target: String,
        coords: Vec<f64>,
    }

    struct CircuitErrorLocationStackFrameData {
        instruction_offset: u64,
        iteration_index: u64,
        instruction_repetitions_arg: u64,
    }

    struct CrumbleMark {
        index: i32,
        stack_frames: Vec<CircuitErrorLocationStackFrameData>,
        paulis: Vec<u32>,
        observable: Vec<u32>,
    }

    struct CircuitTargetsInsideInstructionData {
        gate: String,
        tag: String,
        args: Vec<f64>,
        target_range_start: u64,
        target_range_end: u64,
        targets_in_range: Vec<GateTargetWithCoordsData>,
    }

    struct FlippedMeasurementData {
        record_index: u64,
        observable: Vec<GateTargetWithCoordsData>,
    }

    struct CircuitErrorLocationData {
        tick_offset: u64,
        flipped_pauli_product: Vec<GateTargetWithCoordsData>,
        flipped_measurement: FlippedMeasurementData,
        instruction_targets: CircuitTargetsInsideInstructionData,
        stack_frames: Vec<CircuitErrorLocationStackFrameData>,
        noise_tag: String,
    }

    struct ExplainedErrorData {
        dem_error_terms: Vec<DemTargetWithCoordsData>,
        circuit_error_locations: Vec<CircuitErrorLocationData>,
    }

    unsafe extern "C++" {
        include!("stim-cxx/include/stim_rs_bridge.h");

        fn read_shot_data_file_packed(
            filepath: &str,
            format_name: &str,
            num_measurements: u64,
            num_detectors: u64,
            num_observables: u64,
        ) -> Result<BitTableData>;
        fn write_shot_data_file_bit_packed(
            data: &[u8],
            shots: u64,
            filepath: &str,
            format_name: &str,
            num_measurements: u64,
            num_detectors: u64,
            num_observables: u64,
        ) -> Result<()>;
        fn run_cli(args: Vec<String>) -> Result<i32>;
        fn random_seed() -> Result<u64>;
        fn parse_flow(text: &str) -> Result<FlowData>;
        fn flow_from_parts(flow: &FlowRef) -> Result<FlowData>;
        fn multiply_flows(lhs: &FlowRef, rhs: &FlowRef) -> Result<FlowData>;

        type CircuitHandle;
        type DetectorErrorModelHandle;
        type TableauHandle;
        type TableauSimulatorHandle;
        type FrameSimulatorHandle;
        type TableauIteratorHandle;
        type PauliStringHandle;
        type CliffordStringHandle;
        type PauliStringIteratorHandle;
        type DetectorSamplerHandle;
        type GateDataHandle;
        type MeasurementSamplerHandle;
        type MeasurementsToDetectionEventsConverterHandle;
        type DemSamplerHandle;
        type SmokeProbe;

        fn gate_data_by_name(name: &str) -> Result<UniquePtr<GateDataHandle>>;
        fn name(self: &GateDataHandle) -> String;
        fn aliases(self: &GateDataHandle) -> Vec<String>;
        fn num_parens_arguments_range(self: &GateDataHandle) -> Vec<u8>;
        fn is_noisy_gate(self: &GateDataHandle) -> bool;
        fn is_reset(self: &GateDataHandle) -> bool;
        fn is_single_qubit_gate(self: &GateDataHandle) -> bool;
        fn is_symmetric_gate(self: &GateDataHandle) -> bool;
        fn is_two_qubit_gate(self: &GateDataHandle) -> bool;
        fn is_unitary(self: &GateDataHandle) -> bool;
        fn produces_measurements(self: &GateDataHandle) -> bool;
        fn takes_measurement_record_targets(self: &GateDataHandle) -> bool;
        fn takes_pauli_targets(self: &GateDataHandle) -> bool;
        fn flows(self: &GateDataHandle) -> Result<Vec<FlowData>>;
        fn tableau(self: &GateDataHandle) -> UniquePtr<TableauHandle>;
        fn gate_data_clone(handle: &GateDataHandle) -> UniquePtr<GateDataHandle>;
        fn inverse(self: &GateDataHandle) -> UniquePtr<GateDataHandle>;
        fn generalized_inverse(self: &GateDataHandle) -> UniquePtr<GateDataHandle>;
        fn hadamard_conjugated(
            self: &GateDataHandle,
            unsigned_only: bool,
        ) -> UniquePtr<GateDataHandle>;

        fn new_circuit() -> UniquePtr<CircuitHandle>;
        fn circuit_from_stim_program_text(text: &str) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_clone(handle: &CircuitHandle) -> UniquePtr<CircuitHandle>;
        fn circuit_add(left: &CircuitHandle, right: &CircuitHandle) -> UniquePtr<CircuitHandle>;
        fn circuit_add_assign(left: Pin<&mut CircuitHandle>, right: &CircuitHandle);
        fn circuit_mul(
            handle: &CircuitHandle,
            repetitions: u64,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_mul_assign(handle: Pin<&mut CircuitHandle>, repetitions: u64) -> Result<()>;
        fn circuit_generated(
            code_task: &str,
            distance: usize,
            rounds: usize,
            after_clifford_depolarization: f64,
            before_round_data_depolarization: f64,
            before_measure_flip_probability: f64,
            after_reset_flip_probability: f64,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_has_flows(
            handle: &CircuitHandle,
            flows: &[FlowRef],
            unsigned_only: bool,
        ) -> Result<bool>;
        fn circuit_flow_generators(handle: &CircuitHandle) -> Result<Vec<FlowData>>;
        fn circuit_solve_flow_measurements(
            handle: &CircuitHandle,
            flows: &[FlowRef],
        ) -> Result<Vec<FlowSolution>>;
        fn circuit_time_reversed_for_flows(
            out: &mut Vec<FlowData>,
            handle: &CircuitHandle,
            flows: &[FlowRef],
            keep_measurements: bool,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_to_stim_program_text(handle: &CircuitHandle) -> String;
        fn circuit_num_qubits(handle: &CircuitHandle) -> usize;
        fn circuit_len(handle: &CircuitHandle) -> usize;
        fn circuit_get_top_level_item(
            handle: &CircuitHandle,
            index: usize,
            measurements: &mut u64,
        ) -> Result<CircuitTopLevelItemData>;
        fn circuit_get_top_level_repeat_block_body(
            handle: &CircuitHandle,
            index: usize,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_get_slice(
            handle: &CircuitHandle,
            start: i64,
            step: i64,
            slice_length: i64,
        ) -> UniquePtr<CircuitHandle>;
        fn circuit_remove_top_level(handle: Pin<&mut CircuitHandle>, index: usize) -> Result<()>;
        fn circuit_num_measurements(handle: &CircuitHandle) -> u64;
        fn circuit_count_determined_measurements(
            handle: &CircuitHandle,
            unknown_input: bool,
        ) -> Result<u64>;
        fn circuit_num_detectors(handle: &CircuitHandle) -> u64;
        fn circuit_num_observables(handle: &CircuitHandle) -> u64;
        fn circuit_num_ticks(handle: &CircuitHandle) -> u64;
        fn circuit_num_sweep_bits(handle: &CircuitHandle) -> usize;
        fn circuit_append_from_stim_program_text(
            handle: Pin<&mut CircuitHandle>,
            text: &str,
        ) -> Result<()>;
        fn circuit_append_gate(
            handle: Pin<&mut CircuitHandle>,
            gate_name: &str,
            targets: &[u32],
            args: &[f64],
            tag: &str,
        ) -> Result<()>;
        fn circuit_append_repeat_block(
            handle: Pin<&mut CircuitHandle>,
            repeat_count: u64,
            body: &CircuitHandle,
            tag: &str,
        ) -> Result<()>;
        fn circuit_insert_gate(
            handle: Pin<&mut CircuitHandle>,
            index: usize,
            gate_name: &str,
            targets: &[u32],
            args: &[f64],
            tag: &str,
        ) -> Result<()>;
        fn circuit_insert_repeat_block(
            handle: Pin<&mut CircuitHandle>,
            index: usize,
            repeat_count: u64,
            body: &CircuitHandle,
            tag: &str,
        ) -> Result<()>;
        fn circuit_insert_circuit(
            handle: Pin<&mut CircuitHandle>,
            index: usize,
            circuit: &CircuitHandle,
        ) -> Result<()>;
        fn circuit_clear(handle: Pin<&mut CircuitHandle>);
        fn circuit_equals(left: &CircuitHandle, right: &CircuitHandle) -> bool;
        fn circuit_approx_equals(left: &CircuitHandle, right: &CircuitHandle, atol: f64) -> bool;
        fn circuit_without_noise(handle: &CircuitHandle) -> UniquePtr<CircuitHandle>;
        fn circuit_with_inlined_feedback(
            handle: &CircuitHandle,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_without_tags(handle: &CircuitHandle) -> UniquePtr<CircuitHandle>;
        fn circuit_flattened(handle: &CircuitHandle) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_decomposed(handle: &CircuitHandle) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_inverse(handle: &CircuitHandle) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_to_qasm(
            handle: &CircuitHandle,
            open_qasm_version: i32,
            skip_dets_and_obs: bool,
        ) -> Result<String>;
        fn circuit_to_quirk_url(handle: &CircuitHandle) -> Result<String>;
        fn circuit_to_crumble_url(
            handle: &CircuitHandle,
            skip_detectors: bool,
            marks: &[CrumbleMark],
        ) -> Result<String>;
        fn circuit_shortest_error_sat_problem(
            handle: &CircuitHandle,
            format_name: &str,
        ) -> Result<String>;
        fn circuit_likeliest_error_sat_problem(
            handle: &CircuitHandle,
            quantization: i32,
            format_name: &str,
        ) -> Result<String>;
        fn circuit_detecting_regions_with_options(
            handle: &CircuitHandle,
            target_texts: &[String],
            ticks: &[u64],
            ignore_anticommutation_errors: bool,
        ) -> Result<Vec<DetectingRegionEntryData>>;
        fn circuit_explain_detector_error_model_errors(
            handle: &CircuitHandle,
            dem_filter_text: &str,
            has_dem_filter: bool,
            reduce_to_one_representative_error: bool,
        ) -> Result<Vec<ExplainedErrorData>>;
        fn circuit_shortest_graphlike_error(
            handle: &CircuitHandle,
            ignore_ungraphlike_errors: bool,
            canonicalize_circuit_errors: bool,
        ) -> Result<Vec<ExplainedErrorData>>;
        fn circuit_flattened_operation_texts(handle: &CircuitHandle) -> Result<Vec<String>>;
        fn circuit_search_for_undetectable_logical_errors(
            handle: &CircuitHandle,
            dont_explore_detection_event_sets_with_size_above: u64,
            dont_explore_edges_with_degree_above: u64,
            dont_explore_edges_increasing_symptom_degree: bool,
            canonicalize_circuit_errors: bool,
        ) -> Result<Vec<ExplainedErrorData>>;
        fn circuit_get_detector_coordinates(
            handle: &CircuitHandle,
            included_detector_indices: &[u64],
        ) -> Result<Vec<CoordinateEntryData>>;
        fn circuit_get_final_qubit_coordinates(
            handle: &CircuitHandle,
        ) -> Result<Vec<CoordinateEntryData>>;
        fn circuit_reference_sample_bit_packed(handle: &CircuitHandle) -> Result<Vec<u8>>;
        fn circuit_reference_signs(handle: &CircuitHandle) -> Result<DetectorSampleBatch>;
        fn new_detector_error_model() -> UniquePtr<DetectorErrorModelHandle>;
        fn circuit_detector_error_model(
            handle: &CircuitHandle,
            decompose_errors: bool,
            flatten_loops: bool,
            allow_gauge_detectors: bool,
            approximate_disjoint_errors: f64,
            ignore_decomposition_failures: bool,
            block_decomposition_from_introducing_remnant_edges: bool,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn circuit_missing_detectors(
            handle: &CircuitHandle,
            unknown_input: bool,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn circuit_to_tableau(
            handle: &CircuitHandle,
            ignore_noise: bool,
            ignore_measurement: bool,
            ignore_reset: bool,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn new_tableau(num_qubits: usize) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_random(num_qubits: usize) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_iter_all(
            num_qubits: usize,
            unsigned_only: bool,
        ) -> Result<UniquePtr<TableauIteratorHandle>>;
        fn tableau_iterator_clone(
            handle: &TableauIteratorHandle,
        ) -> UniquePtr<TableauIteratorHandle>;
        fn tableau_iterator_next(
            handle: Pin<&mut TableauIteratorHandle>,
        ) -> UniquePtr<TableauHandle>;
        fn tableau_from_named_gate(name: &str) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_from_state_vector_data(
            state_vector: &[f32],
            endian: &str,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_from_unitary_matrix_data(
            matrix: &[f32],
            endian: &str,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_to_packed(handle: &TableauHandle) -> Result<PackedTableau>;
        fn tableau_from_packed(
            x2x: &[u8],
            x2z: &[u8],
            z2x: &[u8],
            z2z: &[u8],
            x_signs: &[u8],
            z_signs: &[u8],
            num_qubits: usize,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_from_conjugated_generator_texts(
            xs: &[String],
            zs: &[String],
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_from_stabilizer_texts(
            stabilizers: &[String],
            allow_redundant: bool,
            allow_underconstrained: bool,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_then(
            handle: &TableauHandle,
            second: &TableauHandle,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn new_tableau_simulator(
            seed: u64,
            num_qubits: usize,
        ) -> Result<UniquePtr<TableauSimulatorHandle>>;
        fn new_clifford_string(num_qubits: usize) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_from_text(text: &str) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_from_pauli_string(
            handle: &PauliStringHandle,
        ) -> UniquePtr<CliffordStringHandle>;
        fn clifford_string_from_circuit(
            handle: &CircuitHandle,
        ) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_random(num_qubits: usize) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_all_cliffords_string() -> UniquePtr<CliffordStringHandle>;
        fn new_pauli_string(num_qubits: usize) -> Result<UniquePtr<PauliStringHandle>>;
        fn detector_error_model_from_dem_text(
            text: &str,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn circuit_diagram(
            handle: &CircuitHandle,
            type_name: &str,
            has_tick_range: bool,
            start: u64,
            count: u64,
            rows: usize,
            filter_coords: &[String],
        ) -> Result<String>;
        fn detector_error_model_diagram(
            handle: &DetectorErrorModelHandle,
            type_name: &str,
        ) -> Result<String>;
        fn detector_error_model_clone(
            handle: &DetectorErrorModelHandle,
        ) -> UniquePtr<DetectorErrorModelHandle>;
        fn detector_error_model_add(
            left: &DetectorErrorModelHandle,
            right: &DetectorErrorModelHandle,
        ) -> UniquePtr<DetectorErrorModelHandle>;
        fn detector_error_model_add_assign(
            left: Pin<&mut DetectorErrorModelHandle>,
            right: &DetectorErrorModelHandle,
        );
        fn detector_error_model_mul(
            handle: &DetectorErrorModelHandle,
            repetitions: u64,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn detector_error_model_mul_assign(
            handle: Pin<&mut DetectorErrorModelHandle>,
            repetitions: u64,
        ) -> Result<()>;
        fn detector_error_model_to_dem_text(handle: &DetectorErrorModelHandle) -> String;
        fn detector_error_model_len(handle: &DetectorErrorModelHandle) -> usize;
        fn detector_error_model_get_top_level_item(
            handle: &DetectorErrorModelHandle,
            index: usize,
        ) -> Result<DemTopLevelItemData>;
        fn detector_error_model_get_top_level_repeat_block_body(
            handle: &DetectorErrorModelHandle,
            index: usize,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn detector_error_model_get_slice(
            handle: &DetectorErrorModelHandle,
            start: i64,
            step: i64,
            slice_length: i64,
        ) -> UniquePtr<DetectorErrorModelHandle>;
        fn detector_error_model_num_detectors(handle: &DetectorErrorModelHandle) -> u64;
        fn detector_error_model_num_errors(handle: &DetectorErrorModelHandle) -> u64;
        fn detector_error_model_num_observables(handle: &DetectorErrorModelHandle) -> u64;
        fn detector_error_model_get_detector_coordinates(
            handle: &DetectorErrorModelHandle,
            included_detector_indices: &[u64],
        ) -> Result<Vec<CoordinateEntryData>>;
        fn detector_error_model_clear(handle: Pin<&mut DetectorErrorModelHandle>);
        fn detector_error_model_equals(
            left: &DetectorErrorModelHandle,
            right: &DetectorErrorModelHandle,
        ) -> bool;
        fn detector_error_model_approx_equals(
            left: &DetectorErrorModelHandle,
            right: &DetectorErrorModelHandle,
            atol: f64,
        ) -> bool;
        fn detector_error_model_without_tags(
            handle: &DetectorErrorModelHandle,
        ) -> UniquePtr<DetectorErrorModelHandle>;
        fn detector_error_model_flattened(
            handle: &DetectorErrorModelHandle,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn detector_error_model_rounded(
            handle: &DetectorErrorModelHandle,
            digits: u8,
        ) -> UniquePtr<DetectorErrorModelHandle>;
        fn detector_error_model_append_instruction(
            handle: Pin<&mut DetectorErrorModelHandle>,
            instruction_type: &str,
            args: &[f64],
            targets: &[u64],
            tag: &str,
        ) -> Result<()>;
        fn detector_error_model_append_repeat_block(
            handle: Pin<&mut DetectorErrorModelHandle>,
            repeat_count: u64,
            body: &DetectorErrorModelHandle,
            tag: &str,
        ) -> Result<()>;
        fn detector_error_model_shortest_graphlike_error(
            handle: &DetectorErrorModelHandle,
            ignore_ungraphlike_errors: bool,
        ) -> Result<UniquePtr<DetectorErrorModelHandle>>;
        fn detector_error_model_shortest_error_sat_problem(
            handle: &DetectorErrorModelHandle,
            format_name: &str,
        ) -> Result<String>;
        fn detector_error_model_likeliest_error_sat_problem(
            handle: &DetectorErrorModelHandle,
            quantization: i32,
            format_name: &str,
        ) -> Result<String>;
        fn tableau_clone(handle: &TableauHandle) -> UniquePtr<TableauHandle>;
        fn tableau_equals(left: &TableauHandle, right: &TableauHandle) -> bool;
        fn tableau_add(
            left: &TableauHandle,
            right: &TableauHandle,
        ) -> Result<UniquePtr<TableauHandle>>;
        fn tableau_add_assign(left: Pin<&mut TableauHandle>, right: &TableauHandle) -> Result<()>;
        fn tableau_append(
            handle: Pin<&mut TableauHandle>,
            gate: &TableauHandle,
            targets: &[usize],
        ) -> Result<()>;
        fn tableau_prepend(
            handle: Pin<&mut TableauHandle>,
            gate: &TableauHandle,
            targets: &[usize],
        ) -> Result<()>;
        fn tableau_inverse(handle: &TableauHandle, unsigned_only: bool)
        -> UniquePtr<TableauHandle>;
        fn tableau_raised_to(handle: &TableauHandle, exponent: i64) -> UniquePtr<TableauHandle>;
        fn tableau_sign(handle: &TableauHandle, axis: PauliAxis, target: usize) -> Result<i32>;
        fn tableau_output_pauli(
            handle: &TableauHandle,
            axis: PauliAxis,
            input_index: usize,
            output_index: usize,
            inverse: bool,
        ) -> Result<u8>;
        fn tableau_output(
            handle: &TableauHandle,
            axis: PauliAxis,
            target: usize,
            inverse: bool,
            unsigned_only: bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn tableau_conjugate_pauli_string(
            handle: &TableauHandle,
            pauli_string: &PauliStringHandle,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn tableau_conjugate_pauli_string_within(
            handle: &TableauHandle,
            pauli_string: &PauliStringHandle,
            targets: &[usize],
            inverse: bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn tableau_to_stabilizers(
            handle: &TableauHandle,
            canonicalize: bool,
        ) -> Result<Vec<OwnedPauliString>>;
        fn tableau_simulator_canonical_stabilizers(
            handle: &TableauSimulatorHandle,
        ) -> Result<Vec<OwnedPauliString>>;
        fn tableau_simulator_to_state_vector(
            handle: &TableauSimulatorHandle,
            endian: &str,
        ) -> Result<Vec<f32>>;
        fn tableau_to_circuit(
            handle: &TableauHandle,
            method: &str,
        ) -> Result<UniquePtr<CircuitHandle>>;
        fn tableau_to_pauli_string(handle: &TableauHandle) -> Result<UniquePtr<PauliStringHandle>>;
        fn tableau_simulator_clone(
            handle: &TableauSimulatorHandle,
        ) -> UniquePtr<TableauSimulatorHandle>;
        fn tableau_simulator_num_qubits(handle: &TableauSimulatorHandle) -> usize;
        fn tableau_simulator_set_num_qubits(
            handle: Pin<&mut TableauSimulatorHandle>,
            new_num_qubits: usize,
        ) -> Result<()>;
        fn tableau_simulator_current_inverse_tableau(
            handle: &TableauSimulatorHandle,
        ) -> UniquePtr<TableauHandle>;
        fn tableau_simulator_set_inverse_tableau(
            handle: Pin<&mut TableauSimulatorHandle>,
            tableau: &TableauHandle,
        );
        fn tableau_simulator_current_measurement_record(handle: &TableauSimulatorHandle)
        -> Vec<u8>;
        fn tableau_simulator_do_circuit(
            handle: Pin<&mut TableauSimulatorHandle>,
            circuit: &CircuitHandle,
        ) -> Result<()>;
        fn tableau_simulator_do_pauli_string(
            handle: Pin<&mut TableauSimulatorHandle>,
            pauli_string: &PauliStringHandle,
        ) -> Result<()>;
        fn tableau_simulator_apply_gate(
            handle: Pin<&mut TableauSimulatorHandle>,
            name: &str,
            targets: &[usize],
            args: &[f64],
        ) -> Result<()>;
        fn tableau_simulator_reseed(handle: Pin<&mut TableauSimulatorHandle>, seed: u64);
        fn frame_simulator_reseed(handle: Pin<&mut FrameSimulatorHandle>, seed: u64);
        fn tableau_simulator_do_tableau(
            handle: Pin<&mut TableauSimulatorHandle>,
            tableau: &TableauHandle,
            targets: &[usize],
        ) -> Result<()>;
        fn tableau_simulator_peek_bloch(
            handle: Pin<&mut TableauSimulatorHandle>,
            target: usize,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn tableau_simulator_peek_axis(
            handle: Pin<&mut TableauSimulatorHandle>,
            axis: PauliAxis,
            target: usize,
        ) -> Result<i32>;
        fn tableau_simulator_measure(
            handle: Pin<&mut TableauSimulatorHandle>,
            target: usize,
        ) -> Result<bool>;
        fn tableau_simulator_measure_many(
            handle: Pin<&mut TableauSimulatorHandle>,
            targets: &[usize],
        ) -> Result<Vec<u8>>;
        fn tableau_simulator_peek_observable_expectation(
            handle: &TableauSimulatorHandle,
            observable: &PauliStringHandle,
        ) -> Result<i32>;
        fn tableau_simulator_measure_observable(
            handle: Pin<&mut TableauSimulatorHandle>,
            observable: &PauliStringHandle,
            flip_probability: f64,
        ) -> Result<bool>;
        fn tableau_simulator_postselect_observable(
            handle: Pin<&mut TableauSimulatorHandle>,
            observable: &PauliStringHandle,
            desired_value: bool,
        ) -> Result<()>;
        fn tableau_simulator_postselect_axis(
            handle: Pin<&mut TableauSimulatorHandle>,
            axis: PauliAxis,
            targets: &[usize],
            desired_value: bool,
        ) -> Result<()>;
        fn tableau_simulator_measure_kickback(
            handle: Pin<&mut TableauSimulatorHandle>,
            target: usize,
        ) -> Result<TableauMeasureKickbackData>;
        fn new_frame_simulator(
            batch_size: usize,
            disable_stabilizer_randomization: bool,
            num_qubits: usize,
            seed: u64,
        ) -> Result<UniquePtr<FrameSimulatorHandle>>;
        fn frame_simulator_clone(handle: &FrameSimulatorHandle) -> UniquePtr<FrameSimulatorHandle>;
        fn frame_simulator_batch_size(handle: &FrameSimulatorHandle) -> usize;
        fn frame_simulator_num_qubits(handle: &FrameSimulatorHandle) -> usize;
        fn frame_simulator_num_measurements(handle: &FrameSimulatorHandle) -> usize;
        fn frame_simulator_num_detectors(handle: &FrameSimulatorHandle) -> usize;
        fn frame_simulator_num_observables(handle: &FrameSimulatorHandle) -> usize;
        fn frame_simulator_clear(handle: Pin<&mut FrameSimulatorHandle>);
        fn frame_simulator_do_circuit(
            handle: Pin<&mut FrameSimulatorHandle>,
            circuit: &CircuitHandle,
        ) -> Result<()>;
        fn frame_simulator_set_pauli_flip(
            handle: Pin<&mut FrameSimulatorHandle>,
            pauli: u8,
            qubit_index: i64,
            instance_index: i64,
        ) -> Result<()>;
        fn frame_simulator_peek_pauli_flips(
            handle: &FrameSimulatorHandle,
        ) -> Result<Vec<OwnedPauliString>>;
        fn frame_simulator_peek_pauli_flip(
            handle: &FrameSimulatorHandle,
            instance_index: i64,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn frame_simulator_broadcast_pauli_errors(
            handle: Pin<&mut FrameSimulatorHandle>,
            pauli: u8,
            mask: &[bool],
            mask_num_qubits: usize,
            p: f32,
        ) -> Result<()>;
        fn frame_simulator_generate_bernoulli_samples(
            handle: Pin<&mut FrameSimulatorHandle>,
            num_samples: usize,
            p: f32,
            bit_packed: bool,
        ) -> Result<Vec<u8>>;
        fn frame_simulator_append_measurement_flips(
            handle: Pin<&mut FrameSimulatorHandle>,
            data: &[u8],
            num_measurements: usize,
            bit_packed: bool,
        ) -> Result<()>;
        fn frame_simulator_get_flips(
            handle: &FrameSimulatorHandle,
            kind: FlipTableKind,
            bit_packed: bool,
            transpose: bool,
        ) -> Result<BitTableData>;
        fn clifford_string_clone(handle: &CliffordStringHandle) -> UniquePtr<CliffordStringHandle>;
        fn clifford_string_equals(
            left: &CliffordStringHandle,
            right: &CliffordStringHandle,
        ) -> bool;
        fn clifford_string_num_qubits(handle: &CliffordStringHandle) -> usize;
        fn clifford_string_get_item_name(
            handle: &CliffordStringHandle,
            index: i64,
        ) -> Result<String>;
        fn clifford_string_set_item(
            handle: Pin<&mut CliffordStringHandle>,
            index: i64,
            gate: &str,
        ) -> Result<()>;
        fn clifford_string_get_slice(
            handle: &CliffordStringHandle,
            start: i64,
            step: i64,
            slice_length: i64,
        ) -> UniquePtr<CliffordStringHandle>;
        fn clifford_string_add(
            left: &CliffordStringHandle,
            right: &CliffordStringHandle,
        ) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_add_assign(
            left: Pin<&mut CliffordStringHandle>,
            right: &CliffordStringHandle,
        ) -> Result<()>;
        fn clifford_string_mul(
            left: &CliffordStringHandle,
            right: &CliffordStringHandle,
        ) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_mul_assign(
            left: Pin<&mut CliffordStringHandle>,
            right: &CliffordStringHandle,
        ) -> Result<()>;
        fn clifford_string_repeat(
            handle: &CliffordStringHandle,
            repetitions: u64,
        ) -> Result<UniquePtr<CliffordStringHandle>>;
        fn clifford_string_repeat_assign(
            handle: Pin<&mut CliffordStringHandle>,
            repetitions: u64,
        ) -> Result<()>;
        fn clifford_string_pow(
            handle: &CliffordStringHandle,
            exponent: i64,
        ) -> UniquePtr<CliffordStringHandle>;
        fn clifford_string_ipow(handle: Pin<&mut CliffordStringHandle>, exponent: i64);
        fn clifford_string_axis_outputs(
            handle: &CliffordStringHandle,
            axis: PauliAxis,
        ) -> Result<CliffordAxisOutputs>;
        fn clifford_string_to_string(handle: &CliffordStringHandle) -> String;
        fn clifford_string_to_repr(handle: &CliffordStringHandle) -> String;
        fn pauli_string_from_flex_text(
            text: &str,
            imag: &mut bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn pauli_string_random_with_phase(
            num_qubits: usize,
            imag: &mut bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn pauli_string_set_sign(handle: Pin<&mut PauliStringHandle>, negative: bool);
        fn pauli_string_product_assign(
            left: Pin<&mut PauliStringHandle>,
            left_imag: bool,
            right: &PauliStringHandle,
            right_imag: bool,
            tensor: bool,
        ) -> Result<bool>;
        fn pauli_string_repeat_assign(
            handle: Pin<&mut PauliStringHandle>,
            imag: bool,
            power: usize,
        ) -> Result<bool>;
        fn pauli_string_packed_bits(handle: &PauliStringHandle, zs: bool) -> &[u8];
        fn pauli_string_from_packed(
            xs: &[u8],
            zs: &[u8],
            num_qubits: usize,
            negative: bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn pauli_string_conjugate_circuit(
            handle: &PauliStringHandle,
            circuit: &CircuitHandle,
            inverse: bool,
        ) -> Result<UniquePtr<PauliStringHandle>>;
        fn pauli_string_clone(handle: &PauliStringHandle) -> UniquePtr<PauliStringHandle>;
        fn pauli_string_equals(left: &PauliStringHandle, right: &PauliStringHandle) -> bool;
        fn pauli_string_num_qubits(handle: &PauliStringHandle) -> usize;
        fn pauli_string_weight(handle: &PauliStringHandle) -> usize;
        fn pauli_string_get_item(handle: &PauliStringHandle, index: i64) -> Result<u8>;
        fn pauli_string_set_item(
            handle: Pin<&mut PauliStringHandle>,
            index: i64,
            new_pauli: u8,
        ) -> Result<()>;
        fn pauli_string_get_slice(
            handle: &PauliStringHandle,
            start: i64,
            step: i64,
            slice_length: i64,
        ) -> UniquePtr<PauliStringHandle>;
        fn pauli_string_random(num_qubits: usize) -> Result<UniquePtr<PauliStringHandle>>;
        fn pauli_string_iter_all(
            num_qubits: usize,
            min_weight: usize,
            max_weight: usize,
            allow_x: bool,
            allow_y: bool,
            allow_z: bool,
        ) -> Result<UniquePtr<PauliStringIteratorHandle>>;
        fn pauli_string_iterator_clone(
            handle: &PauliStringIteratorHandle,
        ) -> UniquePtr<PauliStringIteratorHandle>;
        fn pauli_string_iterator_next(
            handle: Pin<&mut PauliStringIteratorHandle>,
        ) -> UniquePtr<PauliStringHandle>;
        fn pauli_string_commutes(handle: &PauliStringHandle, other: &PauliStringHandle) -> bool;
        fn pauli_string_pauli_indices(
            handle: &PauliStringHandle,
            included_paulis: &str,
        ) -> Result<Vec<u64>>;
        fn pauli_string_sign_code(handle: &PauliStringHandle) -> i32;
        fn pauli_string_to_tableau(handle: &PauliStringHandle) -> Result<UniquePtr<TableauHandle>>;
        fn pauli_string_to_string(handle: &PauliStringHandle) -> String;
        fn tableau_num_qubits(handle: &TableauHandle) -> usize;
        fn tableau_to_string(handle: &TableauHandle) -> String;
        fn tableau_to_repr(handle: &TableauHandle) -> String;
        fn tableau_to_unitary_matrix_data(handle: &TableauHandle, endian: &str)
        -> Result<Vec<f32>>;
        fn tableau_to_state_vector_data(handle: &TableauHandle, endian: &str) -> Result<Vec<f32>>;
        fn circuit_compile_sampler(
            handle: &CircuitHandle,
            skip_reference_sample: bool,
            seed: u64,
        ) -> Result<UniquePtr<MeasurementSamplerHandle>>;
        fn circuit_compile_sampler_with_reference(
            handle: &CircuitHandle,
            reference: &[u8],
            seed: u64,
        ) -> Result<UniquePtr<MeasurementSamplerHandle>>;
        fn num_measurements(self: &MeasurementSamplerHandle) -> u64;
        fn sample_bit_packed(
            self: Pin<&mut MeasurementSamplerHandle>,
            shots: u64,
        ) -> Result<Vec<u8>>;
        fn sample_write(
            self: Pin<&mut MeasurementSamplerHandle>,
            shots: u64,
            filepath: &str,
            format: &str,
        ) -> Result<()>;

        fn circuit_compile_detector_sampler(
            handle: &CircuitHandle,
            seed: u64,
        ) -> Result<UniquePtr<DetectorSamplerHandle>>;
        fn num_detectors(self: &DetectorSamplerHandle) -> u64;
        fn num_observables(self: &DetectorSamplerHandle) -> u64;
        fn sample_packed(
            self: Pin<&mut DetectorSamplerHandle>,
            shots: u64,
            mode: ObservableMode,
        ) -> Result<DetectorSampleBatch>;
        fn sample_write(
            self: Pin<&mut DetectorSamplerHandle>,
            shots: u64,
            dets_path: &str,
            dets_format: &str,
            obs_path: &str,
            obs_format: &str,
            prepend: bool,
            append: bool,
        ) -> Result<()>;

        fn detector_error_model_compile_sampler(
            handle: &DetectorErrorModelHandle,
            seed: u64,
        ) -> Result<UniquePtr<DemSamplerHandle>>;
        fn num_detectors(self: &DemSamplerHandle) -> u64;
        fn num_observables(self: &DemSamplerHandle) -> u64;
        fn num_errors(self: &DemSamplerHandle) -> u64;
        fn sample_packed(
            self: Pin<&mut DemSamplerHandle>,
            shots: u64,
            recorded_errors: &[u8],
            replay: bool,
            return_errors: bool,
        ) -> Result<DemSampleBatch>;
        fn sample_write(
            self: Pin<&mut DemSamplerHandle>,
            shots: u64,
            dets_path: &str,
            dets_format: &str,
            obs_path: &str,
            obs_format: &str,
            err_path: &str,
            err_format: &str,
            write_errors: bool,
            replay_path: &str,
            replay_format: &str,
            replay: bool,
        ) -> Result<()>;

        fn circuit_compile_m2d_converter(
            handle: &CircuitHandle,
            skip_reference_sample: bool,
        ) -> Result<UniquePtr<MeasurementsToDetectionEventsConverterHandle>>;
        fn num_measurements(self: &MeasurementsToDetectionEventsConverterHandle) -> u64;
        fn num_detectors(self: &MeasurementsToDetectionEventsConverterHandle) -> u64;
        fn num_observables(self: &MeasurementsToDetectionEventsConverterHandle) -> u64;
        fn num_sweep_bits(self: &MeasurementsToDetectionEventsConverterHandle) -> u64;
        fn convert_packed(
            self: &MeasurementsToDetectionEventsConverterHandle,
            measurements: &[u8],
            sweeps: &[u8],
            has_sweeps: bool,
            shots: u64,
            mode: ObservableMode,
        ) -> Result<DetectorSampleBatch>;
        fn convert_file(
            self: &MeasurementsToDetectionEventsConverterHandle,
            measurements_filepath: &str,
            measurements_format: &str,
            sweep_bits_filepath: &str,
            sweep_bits_format: &str,
            detection_events_filepath: &str,
            detection_events_format: &str,
            append_observables: bool,
            obs_out_filepath: &str,
            obs_out_format: &str,
        ) -> Result<()>;

        fn new_smoke_probe() -> UniquePtr<SmokeProbe>;
        fn describe(self: &SmokeProbe) -> String;
        fn weighted_checksum(self: &SmokeProbe, values: &[u64]) -> u64;
    }
}
