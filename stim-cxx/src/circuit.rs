use crate::{
    CircuitTopLevelItemData, CrumbleMark, DetectorErrorModel, DetectorSampler, FlowData, FlowRef,
    MeasurementSampler, MeasurementsToDetectionEventsConverter, Tableau, check_slice, ffi,
};

bridge_handle!(Circuit, CircuitHandle, circuit_clone, circuit_equals);

impl Circuit {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: ffi::new_circuit(),
        }
    }

    pub fn from_stim_program_text(text: &str) -> Result<Self, cxx::Exception> {
        ffi::circuit_from_stim_program_text(text).map(|inner| Self { inner })
    }

    pub fn generated(
        code_task: &str,
        distance: usize,
        rounds: usize,
        after_clifford_depolarization: f64,
        before_round_data_depolarization: f64,
        before_measure_flip_probability: f64,
        after_reset_flip_probability: f64,
    ) -> Result<Self, cxx::Exception> {
        ffi::circuit_generated(
            code_task,
            distance,
            rounds,
            after_clifford_depolarization,
            before_round_data_depolarization,
            before_measure_flip_probability,
            after_reset_flip_probability,
        )
        .map(|inner| Self { inner })
    }

    pub fn has_flow_refs(
        &self,
        flows: &[FlowRef<'_>],
        unsigned: bool,
    ) -> Result<bool, cxx::Exception> {
        ffi::circuit_has_flows(self.inner(), flows, unsigned)
    }

    pub fn flow_generator_data(&self) -> Result<Vec<FlowData>, cxx::Exception> {
        ffi::circuit_flow_generators(self.inner())
    }

    pub fn solve_flow_refs(
        &self,
        flows: &[FlowRef<'_>],
    ) -> Result<Vec<Option<Vec<i32>>>, cxx::Exception> {
        Ok(ffi::circuit_solve_flow_measurements(self.inner(), flows)?
            .into_iter()
            .map(|s| s.solved.then_some(s.measurements))
            .collect())
    }

    pub fn time_reversed_for_flow_refs(
        &self,
        flows: &[FlowRef<'_>],
        dont_turn_measurements_into_resets: bool,
    ) -> Result<(Self, Vec<FlowData>), cxx::Exception> {
        let mut out = Vec::new();
        let inner = ffi::circuit_time_reversed_for_flows(
            &mut out,
            self.inner(),
            flows,
            dont_turn_measurements_into_resets,
        )?;
        Ok((Self { inner }, out))
    }

    pub fn detector_error_model(
        &self,
        decompose_errors: bool,
        flatten_loops: bool,
        allow_gauge_detectors: bool,
        approximate_disjoint_errors: f64,
        ignore_decomposition_failures: bool,
        block_decomposition_from_introducing_remnant_edges: bool,
    ) -> Result<DetectorErrorModel, cxx::Exception> {
        ffi::circuit_detector_error_model(
            self.inner(),
            decompose_errors,
            flatten_loops,
            allow_gauge_detectors,
            approximate_disjoint_errors,
            ignore_decomposition_failures,
            block_decomposition_from_introducing_remnant_edges,
        )
        .map(|inner| DetectorErrorModel { inner })
    }

    #[must_use]
    pub fn missing_detectors(&self, unknown_input: bool) -> Self {
        self.try_missing_detectors(unknown_input)
            .expect("missing_detectors failed")
    }

    pub fn try_missing_detectors(&self, unknown_input: bool) -> Result<Self, cxx::Exception> {
        ffi::circuit_missing_detectors(self.inner(), unknown_input).map(|inner| Self { inner })
    }

    pub fn to_tableau(
        &self,
        ignore_noise: bool,
        ignore_measurement: bool,
        ignore_reset: bool,
    ) -> Result<Tableau, cxx::Exception> {
        ffi::circuit_to_tableau(self.inner(), ignore_noise, ignore_measurement, ignore_reset)
            .map(|inner| Tableau { inner })
    }

    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: ffi::circuit_add(self.inner(), other.inner()),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        ffi::circuit_add_assign(self.inner_mut(), other.inner());
    }

    #[must_use]
    pub fn repeat(&self, repetitions: u64) -> Self {
        self.try_repeat(repetitions).expect("repeat failed")
    }

    pub fn try_repeat(&self, repetitions: u64) -> Result<Self, cxx::Exception> {
        ffi::circuit_mul(self.inner(), repetitions).map(|inner| Self { inner })
    }

    pub fn repeat_assign(&mut self, repetitions: u64) {
        ffi::circuit_mul_assign(self.inner_mut(), repetitions).expect("repetition overflow");
    }

    #[must_use]
    pub fn to_stim_program_text(&self) -> String {
        ffi::circuit_to_stim_program_text(self.inner())
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::circuit_num_qubits(self.inner())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        ffi::circuit_len(self.inner())
    }

    #[must_use]
    pub fn top_level_item_with_measurements(&self, index: usize) -> (CircuitTopLevelItemData, u64) {
        let mut count = 0;
        let item = ffi::circuit_get_top_level_item(self.inner(), index, &mut count)
            .expect("invalid circuit index");
        (item, count)
    }

    #[must_use]
    pub fn top_level_repeat_block_body(&self, index: usize) -> Self {
        Self {
            inner: ffi::circuit_get_top_level_repeat_block_body(self.inner(), index)
                .expect("invalid repeat block index"),
        }
    }

    #[must_use]
    pub fn get_slice(&self, start: i64, step: i64, slice_length: i64) -> Self {
        check_slice(self.len(), start, step, slice_length);
        Self {
            inner: ffi::circuit_get_slice(self.inner(), start, step, slice_length),
        }
    }

    pub fn remove_top_level(&mut self, index: usize) {
        ffi::circuit_remove_top_level(self.inner_mut(), index).expect("invalid circuit index");
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_measurements(&self) -> u64 {
        ffi::circuit_num_measurements(self.inner())
    }

    #[must_use]
    pub fn count_determined_measurements(&self, unknown_input: bool) -> u64 {
        self.try_count_determined_measurements(unknown_input)
            .expect("failed to count determined measurements")
    }

    pub fn try_count_determined_measurements(
        &self,
        unknown_input: bool,
    ) -> Result<u64, cxx::Exception> {
        ffi::circuit_count_determined_measurements(self.inner(), unknown_input)
    }

    #[must_use]
    pub fn num_detectors(&self) -> u64 {
        ffi::circuit_num_detectors(self.inner())
    }

    #[must_use]
    pub fn num_observables(&self) -> u64 {
        ffi::circuit_num_observables(self.inner())
    }

    #[must_use]
    pub fn num_ticks(&self) -> u64 {
        ffi::circuit_num_ticks(self.inner())
    }

    #[must_use]
    pub fn num_sweep_bits(&self) -> usize {
        ffi::circuit_num_sweep_bits(self.inner())
    }

    pub fn clear(&mut self) {
        ffi::circuit_clear(self.inner_mut());
    }

    pub fn append_from_stim_program_text(&mut self, text: &str) -> Result<(), cxx::Exception> {
        ffi::circuit_append_from_stim_program_text(self.inner_mut(), text)
    }

    pub fn append_with_tag(
        &mut self,
        gate_name: &str,
        targets: &[u32],
        args: &[f64],
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::circuit_append_gate(self.inner_mut(), gate_name, targets, args, tag)
    }

    pub fn append_repeat_block(
        &mut self,
        repeat_count: u64,
        body: &Self,
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::circuit_append_repeat_block(self.inner_mut(), repeat_count, body.inner(), tag)
    }

    pub fn insert_with_tag(
        &mut self,
        index: usize,
        gate_name: &str,
        targets: &[u32],
        args: &[f64],
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::circuit_insert_gate(self.inner_mut(), index, gate_name, targets, args, tag)
    }

    pub fn insert_repeat_block(
        &mut self,
        index: usize,
        repeat_count: u64,
        body: &Self,
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::circuit_insert_repeat_block(self.inner_mut(), index, repeat_count, body.inner(), tag)
    }

    pub fn insert_circuit(&mut self, index: usize, circuit: &Self) {
        ffi::circuit_insert_circuit(self.inner_mut(), index, circuit.inner())
            .expect("invalid circuit insert index");
    }

    #[must_use]
    pub fn approx_equals(&self, other: &Self, atol: f64) -> bool {
        ffi::circuit_approx_equals(self.inner(), other.inner(), atol)
    }

    #[must_use]
    pub fn without_noise(&self) -> Self {
        Self {
            inner: ffi::circuit_without_noise(self.inner()),
        }
    }

    #[must_use]
    pub fn with_inlined_feedback(&self) -> Self {
        self.try_with_inlined_feedback()
            .expect("with_inlined_feedback failed")
    }

    pub fn try_with_inlined_feedback(&self) -> Result<Self, cxx::Exception> {
        ffi::circuit_with_inlined_feedback(self.inner()).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn without_tags(&self) -> Self {
        Self {
            inner: ffi::circuit_without_tags(self.inner()),
        }
    }

    pub fn try_flattened(&self) -> Result<Self, cxx::Exception> {
        ffi::circuit_flattened(self.inner()).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn decomposed(&self) -> Self {
        self.try_decomposed().expect("decomposed failed")
    }

    pub fn try_decomposed(&self) -> Result<Self, cxx::Exception> {
        ffi::circuit_decomposed(self.inner()).map(|inner| Self { inner })
    }

    pub fn inverse(&self) -> Result<Self, cxx::Exception> {
        ffi::circuit_inverse(self.inner()).map(|inner| Self { inner })
    }

    pub fn to_qasm(
        &self,
        open_qasm_version: i32,
        skip_dets_and_obs: bool,
    ) -> Result<String, cxx::Exception> {
        ffi::circuit_to_qasm(self.inner(), open_qasm_version, skip_dets_and_obs)
    }

    pub fn to_quirk_url(&self) -> Result<String, cxx::Exception> {
        ffi::circuit_to_quirk_url(self.inner())
    }

    pub fn to_crumble_url(&self, skip_detectors: bool) -> Result<String, cxx::Exception> {
        self.to_crumble_url_with_marks(skip_detectors, &[])
    }

    pub fn to_crumble_url_with_marks(
        &self,
        skip_detectors: bool,
        marks: &[CrumbleMark],
    ) -> Result<String, cxx::Exception> {
        ffi::circuit_to_crumble_url(self.inner(), skip_detectors, marks)
    }

    pub fn shortest_error_sat_problem(&self, format_name: &str) -> Result<String, cxx::Exception> {
        ffi::circuit_shortest_error_sat_problem(self.inner(), format_name)
    }

    pub fn likeliest_error_sat_problem(
        &self,
        quantization: i32,
        format_name: &str,
    ) -> Result<String, cxx::Exception> {
        ffi::circuit_likeliest_error_sat_problem(self.inner(), quantization, format_name)
    }

    pub fn detecting_regions_with_options(
        &self,
        target_texts: &[String],
        ticks: &[u64],
        ignore_anticommutation_errors: bool,
    ) -> Result<Vec<ffi::DetectingRegionEntryData>, cxx::Exception> {
        ffi::circuit_detecting_regions_with_options(
            self.inner(),
            target_texts,
            ticks,
            ignore_anticommutation_errors,
        )
    }

    pub fn explain_detector_error_model_errors(
        &self,
        dem_filter_text: &str,
        has_dem_filter: bool,
        reduce_to_one_representative_error: bool,
    ) -> Result<Vec<ffi::ExplainedErrorData>, cxx::Exception> {
        ffi::circuit_explain_detector_error_model_errors(
            self.inner(),
            dem_filter_text,
            has_dem_filter,
            reduce_to_one_representative_error,
        )
    }

    pub fn try_flattened_operation_texts(&self) -> Result<Vec<String>, cxx::Exception> {
        ffi::circuit_flattened_operation_texts(self.inner())
    }

    pub fn shortest_graphlike_error(
        &self,
        ignore_ungraphlike_errors: bool,
        canonicalize_circuit_errors: bool,
    ) -> Result<Vec<ffi::ExplainedErrorData>, cxx::Exception> {
        ffi::circuit_shortest_graphlike_error(
            self.inner(),
            ignore_ungraphlike_errors,
            canonicalize_circuit_errors,
        )
    }

    pub fn search_for_undetectable_logical_errors(
        &self,
        dont_explore_detection_event_sets_with_size_above: u64,
        dont_explore_edges_with_degree_above: u64,
        dont_explore_edges_increasing_symptom_degree: bool,
        canonicalize_circuit_errors: bool,
    ) -> Result<Vec<ffi::ExplainedErrorData>, cxx::Exception> {
        ffi::circuit_search_for_undetectable_logical_errors(
            self.inner(),
            dont_explore_detection_event_sets_with_size_above,
            dont_explore_edges_with_degree_above,
            dont_explore_edges_increasing_symptom_degree,
            canonicalize_circuit_errors,
        )
    }

    pub fn get_detector_coordinates(
        &self,
        included_detector_indices: &[u64],
    ) -> Result<Vec<ffi::CoordinateEntryData>, cxx::Exception> {
        ffi::circuit_get_detector_coordinates(self.inner(), included_detector_indices)
    }

    pub fn get_final_qubit_coordinates(
        &self,
    ) -> Result<Vec<ffi::CoordinateEntryData>, cxx::Exception> {
        ffi::circuit_get_final_qubit_coordinates(self.inner())
    }

    pub fn diagram(&self, type_name: &str) -> Result<String, cxx::Exception> {
        self.diagram_with_options(type_name, None, None)
    }

    pub fn diagram_with_options(
        &self,
        type_name: &str,
        tick_range: Option<(u64, u64)>,
        rows: Option<usize>,
    ) -> Result<String, cxx::Exception> {
        self.diagram_with_options_and_filters(type_name, tick_range, rows, Vec::new())
    }

    /// An empty prefix or an empty list selects all detectors, as in Stim.
    pub fn diagram_with_options_and_filters(
        &self,
        type_name: &str,
        tick_range: Option<(u64, u64)>,
        rows: Option<usize>,
        filter_coords: Vec<String>,
    ) -> Result<String, cxx::Exception> {
        let (start, count) = tick_range.unwrap_or((0, u64::MAX));
        ffi::circuit_diagram(
            self.inner(),
            type_name,
            tick_range.is_some(),
            start,
            count,
            rows.unwrap_or(0),
            &filter_coords,
        )
    }

    #[must_use]
    pub fn reference_sample_bit_packed(&self) -> Vec<u8> {
        self.try_reference_sample_bit_packed()
            .expect("reference sampling failed")
    }

    pub fn try_reference_sample_bit_packed(&self) -> Result<Vec<u8>, cxx::Exception> {
        ffi::circuit_reference_sample_bit_packed(self.inner())
    }

    pub fn try_reference_signs(&self) -> Result<(Vec<u8>, Vec<u8>), cxx::Exception> {
        let signs = ffi::circuit_reference_signs(self.inner())?;
        Ok((signs.detectors, signs.observables))
    }

    #[must_use]
    pub fn reference_detector_signs_bit_packed(&self) -> Vec<u8> {
        self.try_reference_signs()
            .expect("invalid detector signs")
            .0
    }

    #[must_use]
    pub fn reference_observable_signs_bit_packed(&self) -> Vec<u8> {
        self.try_reference_signs()
            .expect("invalid observable signs")
            .1
    }

    #[must_use]
    pub fn compile_sampler(&self, skip_reference_sample: bool) -> MeasurementSampler {
        self.compile_sampler_with_seed(skip_reference_sample, 0)
    }

    #[must_use]
    pub fn compile_sampler_with_seed(
        &self,
        skip_reference_sample: bool,
        seed: u64,
    ) -> MeasurementSampler {
        self.try_compile_sampler(skip_reference_sample, seed)
            .expect("failed to compile measurement sampler")
    }

    pub fn try_compile_sampler(
        &self,
        skip_reference_sample: bool,
        seed: u64,
    ) -> Result<MeasurementSampler, cxx::Exception> {
        ffi::circuit_compile_sampler(self.inner(), skip_reference_sample, seed)
            .map(|inner| MeasurementSampler { inner })
    }

    pub fn compile_sampler_with_reference(
        &self,
        reference: &[u8],
        seed: u64,
    ) -> Result<MeasurementSampler, cxx::Exception> {
        ffi::circuit_compile_sampler_with_reference(self.inner(), reference, seed)
            .map(|inner| MeasurementSampler { inner })
    }

    #[must_use]
    pub fn compile_detector_sampler_with_seed(&self, seed: u64) -> DetectorSampler {
        self.try_compile_detector_sampler(seed)
            .expect("failed to compile detector sampler")
    }

    pub fn try_compile_detector_sampler(
        &self,
        seed: u64,
    ) -> Result<DetectorSampler, cxx::Exception> {
        ffi::circuit_compile_detector_sampler(self.inner(), seed)
            .map(|inner| DetectorSampler { inner })
    }

    pub fn compile_m2d_converter(
        &self,
        skip_reference_sample: bool,
    ) -> MeasurementsToDetectionEventsConverter {
        self.try_compile_m2d_converter(skip_reference_sample)
            .expect("failed to compile measurement converter")
    }

    pub fn try_compile_m2d_converter(
        &self,
        skip_reference_sample: bool,
    ) -> Result<MeasurementsToDetectionEventsConverter, cxx::Exception> {
        ffi::circuit_compile_m2d_converter(self.inner(), skip_reference_sample)
            .map(|inner| MeasurementsToDetectionEventsConverter { inner })
    }
}

impl Default for Circuit {
    fn default() -> Self {
        Self::new()
    }
}
