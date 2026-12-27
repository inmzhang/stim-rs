use crate::{DemSampler, check_slice, ffi};

bridge_handle!(
    DetectorErrorModel,
    DetectorErrorModelHandle,
    detector_error_model_clone,
    detector_error_model_equals
);

impl DetectorErrorModel {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: ffi::new_detector_error_model(),
        }
    }

    pub fn from_dem_text(text: &str) -> Result<Self, cxx::Exception> {
        ffi::detector_error_model_from_dem_text(text).map(|inner| Self { inner })
    }

    pub fn diagram(&self, type_name: &str) -> Result<String, cxx::Exception> {
        ffi::detector_error_model_diagram(self.inner(), type_name)
    }

    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: ffi::detector_error_model_add(self.inner(), other.inner()),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        ffi::detector_error_model_add_assign(self.inner_mut(), other.inner());
    }

    #[must_use]
    pub fn repeat(&self, repetitions: u64) -> Self {
        self.try_repeat(repetitions).expect("repetition overflow")
    }

    pub fn try_repeat(&self, repetitions: u64) -> Result<Self, cxx::Exception> {
        ffi::detector_error_model_mul(self.inner(), repetitions).map(|inner| Self { inner })
    }

    pub fn repeat_assign(&mut self, repetitions: u64) {
        ffi::detector_error_model_mul_assign(self.inner_mut(), repetitions)
            .expect("repetition overflow");
    }

    #[must_use]
    pub fn to_dem_text(&self) -> String {
        ffi::detector_error_model_to_dem_text(self.inner())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        ffi::detector_error_model_len(self.inner())
    }

    #[must_use]
    pub fn top_level_item(&self, index: usize) -> ffi::DemTopLevelItemData {
        ffi::detector_error_model_get_top_level_item(self.inner(), index)
            .expect("invalid DEM index")
    }

    #[must_use]
    pub fn top_level_repeat_block_body(&self, index: usize) -> Self {
        Self {
            inner: ffi::detector_error_model_get_top_level_repeat_block_body(self.inner(), index)
                .expect("invalid repeat block index"),
        }
    }

    #[must_use]
    pub fn get_slice(&self, start: i64, step: i64, slice_length: i64) -> Self {
        check_slice(self.len(), start, step, slice_length);
        Self {
            inner: ffi::detector_error_model_get_slice(self.inner(), start, step, slice_length),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_detectors(&self) -> u64 {
        ffi::detector_error_model_num_detectors(self.inner())
    }

    #[must_use]
    pub fn num_errors(&self) -> u64 {
        ffi::detector_error_model_num_errors(self.inner())
    }

    #[must_use]
    pub fn num_observables(&self) -> u64 {
        ffi::detector_error_model_num_observables(self.inner())
    }

    pub fn get_detector_coordinates(
        &self,
        included_detector_indices: &[u64],
    ) -> Result<Vec<ffi::CoordinateEntryData>, cxx::Exception> {
        ffi::detector_error_model_get_detector_coordinates(self.inner(), included_detector_indices)
    }

    pub fn clear(&mut self) {
        ffi::detector_error_model_clear(self.inner_mut());
    }

    #[must_use]
    pub fn approx_equals(&self, other: &Self, atol: f64) -> bool {
        ffi::detector_error_model_approx_equals(self.inner(), other.inner(), atol)
    }

    #[must_use]
    pub fn without_tags(&self) -> Self {
        Self {
            inner: ffi::detector_error_model_without_tags(self.inner()),
        }
    }

    pub fn try_flattened(&self) -> Result<Self, cxx::Exception> {
        ffi::detector_error_model_flattened(self.inner()).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn rounded(&self, digits: u8) -> Self {
        Self {
            inner: ffi::detector_error_model_rounded(self.inner(), digits),
        }
    }

    pub fn append_instruction(
        &mut self,
        instruction_type: &str,
        args: &[f64],
        targets: &[u64],
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::detector_error_model_append_instruction(
            self.inner_mut(),
            instruction_type,
            args,
            targets,
            tag,
        )
    }

    pub fn append_repeat_block_with_tag(
        &mut self,
        repeat_count: u64,
        body: &Self,
        tag: &str,
    ) -> Result<(), cxx::Exception> {
        ffi::detector_error_model_append_repeat_block(
            self.inner_mut(),
            repeat_count,
            body.inner(),
            tag,
        )
    }

    #[must_use]
    pub fn compile_sampler(&self) -> DemSampler {
        self.compile_sampler_with_seed(0)
    }

    #[must_use]
    pub fn compile_sampler_with_seed(&self, seed: u64) -> DemSampler {
        self.try_compile_sampler(seed)
            .expect("failed to compile DEM sampler")
    }

    pub fn try_compile_sampler(&self, seed: u64) -> Result<DemSampler, cxx::Exception> {
        ffi::detector_error_model_compile_sampler(self.inner(), seed)
            .map(|inner| DemSampler { inner })
    }

    pub fn shortest_graphlike_error(
        &self,
        ignore_ungraphlike_errors: bool,
    ) -> Result<Self, cxx::Exception> {
        ffi::detector_error_model_shortest_graphlike_error(self.inner(), ignore_ungraphlike_errors)
            .map(|inner| Self { inner })
    }

    pub fn shortest_error_sat_problem(&self, format_name: &str) -> Result<String, cxx::Exception> {
        ffi::detector_error_model_shortest_error_sat_problem(self.inner(), format_name)
    }

    pub fn likeliest_error_sat_problem(
        &self,
        quantization: i32,
        format_name: &str,
    ) -> Result<String, cxx::Exception> {
        ffi::detector_error_model_likeliest_error_sat_problem(
            self.inner(),
            quantization,
            format_name,
        )
    }
}

impl Default for DetectorErrorModel {
    fn default() -> Self {
        Self::new()
    }
}
