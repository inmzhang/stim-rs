use crate::{BitTableData, DemSampleBatch, ObservableMode, ffi};
use cxx::UniquePtr;

pub fn read_shot_data_file_packed(
    filepath: &str,
    format_name: &str,
    num_measurements: u64,
    num_detectors: u64,
    num_observables: u64,
) -> Result<BitTableData, cxx::Exception> {
    ffi::read_shot_data_file_packed(
        filepath,
        format_name,
        num_measurements,
        num_detectors,
        num_observables,
    )
}

pub fn write_shot_data_file_bit_packed(
    data: &[u8],
    shots: u64,
    filepath: &str,
    format_name: &str,
    num_measurements: u64,
    num_detectors: u64,
    num_observables: u64,
) -> Result<(), cxx::Exception> {
    ffi::write_shot_data_file_bit_packed(
        data,
        shots,
        filepath,
        format_name,
        num_measurements,
        num_detectors,
        num_observables,
    )
}

pub struct MeasurementSampler {
    pub(crate) inner: UniquePtr<ffi::MeasurementSamplerHandle>,
}

pub struct DetectorSampler {
    pub(crate) inner: UniquePtr<ffi::DetectorSamplerHandle>,
}

pub struct DemSampler {
    pub(crate) inner: UniquePtr<ffi::DemSamplerHandle>,
}

pub struct MeasurementsToDetectionEventsConverter {
    pub(crate) inner: UniquePtr<ffi::MeasurementsToDetectionEventsConverterHandle>,
}

impl MeasurementSampler {
    #[must_use]
    pub fn num_measurements(&self) -> u64 {
        self.inner.num_measurements()
    }

    #[must_use]
    pub fn sample_bit_packed(&mut self, shots: u64) -> Vec<u8> {
        self.try_sample_bit_packed(shots)
            .expect("measurement sampling failed")
    }

    pub fn try_sample_bit_packed(&mut self, shots: u64) -> Result<Vec<u8>, cxx::Exception> {
        self.inner.pin_mut().sample_bit_packed(shots)
    }

    pub fn sample_write(
        &mut self,
        shots: u64,
        filepath: &str,
        format_name: &str,
    ) -> Result<(), cxx::Exception> {
        self.inner
            .pin_mut()
            .sample_write(shots, filepath, format_name)
    }
}

impl DetectorSampler {
    #[must_use]
    pub fn num_detectors(&self) -> u64 {
        self.inner.num_detectors()
    }

    #[must_use]
    pub fn num_observables(&self) -> u64 {
        self.inner.num_observables()
    }

    pub fn try_sample_packed(
        &mut self,
        shots: u64,
        mode: ObservableMode,
    ) -> Result<(Vec<u8>, Vec<u8>), cxx::Exception> {
        let batch = self.inner.pin_mut().sample_packed(shots, mode)?;
        Ok((batch.detectors, batch.observables))
    }

    #[must_use]
    pub fn sample_bit_packed(&mut self, shots: u64) -> Vec<u8> {
        self.try_sample_packed(shots, ObservableMode::Omit)
            .expect("detector sampling failed")
            .0
    }

    #[must_use]
    pub fn sample_observables_bit_packed(&mut self, shots: u64) -> Vec<u8> {
        self.try_sample_packed(shots, ObservableMode::Only)
            .expect("observable sampling failed")
            .1
    }

    #[must_use]
    pub fn sample_bit_packed_separate_observables(&mut self, shots: u64) -> (Vec<u8>, Vec<u8>) {
        self.try_sample_packed(shots, ObservableMode::Separate)
            .expect("detector sampling failed")
    }

    pub fn sample_write(
        &mut self,
        shots: u64,
        filepath: &str,
        format_name: &str,
    ) -> Result<(), cxx::Exception> {
        self.sample_write_with_options(shots, filepath, format_name, "", "01", false, false)
    }

    pub fn sample_write_separate_observables(
        &mut self,
        shots: u64,
        dets_filepath: &str,
        dets_format_name: &str,
        obs_filepath: &str,
        obs_format_name: &str,
    ) -> Result<(), cxx::Exception> {
        self.sample_write_with_options(
            shots,
            dets_filepath,
            dets_format_name,
            obs_filepath,
            obs_format_name,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_write_with_options(
        &mut self,
        shots: u64,
        dets_filepath: &str,
        dets_format_name: &str,
        obs_filepath: &str,
        obs_format_name: &str,
        prepend: bool,
        append: bool,
    ) -> Result<(), cxx::Exception> {
        self.inner.pin_mut().sample_write(
            shots,
            dets_filepath,
            dets_format_name,
            obs_filepath,
            obs_format_name,
            prepend,
            append,
        )
    }
}

impl DemSampler {
    #[must_use]
    pub fn num_detectors(&self) -> u64 {
        self.inner.num_detectors()
    }

    #[must_use]
    pub fn num_observables(&self) -> u64 {
        self.inner.num_observables()
    }

    #[must_use]
    pub fn num_errors(&self) -> u64 {
        self.inner.num_errors()
    }

    pub fn try_sample_packed(
        &mut self,
        shots: u64,
        replay: Option<&[u8]>,
        return_errors: bool,
    ) -> Result<DemSampleBatch, cxx::Exception> {
        self.inner.pin_mut().sample_packed(
            shots,
            replay.unwrap_or_default(),
            replay.is_some(),
            return_errors,
        )
    }

    #[must_use]
    pub fn sample_bit_packed(&mut self, shots: u64) -> DemSampleBatch {
        self.try_sample_packed(shots, None, true)
            .expect("DEM sampling failed")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_write(
        &mut self,
        shots: u64,
        dets_filepath: &str,
        dets_format_name: &str,
        obs_filepath: &str,
        obs_format_name: &str,
        err_filepath: &str,
        err_format_name: &str,
        write_errors: bool,
    ) -> Result<(), cxx::Exception> {
        self.inner.pin_mut().sample_write(
            shots,
            dets_filepath,
            dets_format_name,
            obs_filepath,
            obs_format_name,
            err_filepath,
            err_format_name,
            write_errors,
            "",
            "01",
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_write_replay(
        &mut self,
        shots: u64,
        dets_filepath: &str,
        dets_format_name: &str,
        obs_filepath: &str,
        obs_format_name: &str,
        err_filepath: &str,
        err_format_name: &str,
        write_errors: bool,
        replay_err_filepath: &str,
        replay_err_format_name: &str,
    ) -> Result<(), cxx::Exception> {
        self.inner.pin_mut().sample_write(
            shots,
            dets_filepath,
            dets_format_name,
            obs_filepath,
            obs_format_name,
            err_filepath,
            err_format_name,
            write_errors,
            replay_err_filepath,
            replay_err_format_name,
            true,
        )
    }
}

impl MeasurementsToDetectionEventsConverter {
    #[must_use]
    pub fn num_measurements(&self) -> u64 {
        self.inner.num_measurements()
    }

    #[must_use]
    pub fn num_detectors(&self) -> u64 {
        self.inner.num_detectors()
    }

    #[must_use]
    pub fn num_observables(&self) -> u64 {
        self.inner.num_observables()
    }

    #[must_use]
    pub fn num_sweep_bits(&self) -> u64 {
        self.inner.num_sweep_bits()
    }

    pub fn try_convert_packed(
        &self,
        measurements: &[u8],
        sweeps: Option<&[u8]>,
        shots: u64,
        mode: ObservableMode,
    ) -> Result<(Vec<u8>, Vec<u8>), cxx::Exception> {
        let batch = self.inner.convert_packed(
            measurements,
            sweeps.unwrap_or_default(),
            sweeps.is_some(),
            shots,
            mode,
        )?;
        Ok((batch.detectors, batch.observables))
    }

    pub fn convert_measurements_bit_packed(
        &self,
        measurements: &[u8],
        shots: u64,
        append_observables: bool,
    ) -> Vec<u8> {
        let mode = if append_observables {
            ObservableMode::Append
        } else {
            ObservableMode::Omit
        };
        self.try_convert_packed(measurements, None, shots, mode)
            .expect("measurement conversion failed")
            .0
    }

    pub fn convert_measurements_and_sweep_bits_bit_packed(
        &self,
        measurements: &[u8],
        sweep_bits: &[u8],
        shots: u64,
        append_observables: bool,
    ) -> Vec<u8> {
        let mode = if append_observables {
            ObservableMode::Append
        } else {
            ObservableMode::Omit
        };
        self.try_convert_packed(measurements, Some(sweep_bits), shots, mode)
            .expect("measurement conversion failed")
            .0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert_file(
        &self,
        measurements_filepath: &str,
        measurements_format: &str,
        sweep_bits_filepath: &str,
        sweep_bits_format: &str,
        detection_events_filepath: &str,
        detection_events_format: &str,
        append_observables: bool,
        obs_out_filepath: &str,
        obs_out_format: &str,
    ) -> Result<(), cxx::Exception> {
        self.inner.convert_file(
            measurements_filepath,
            measurements_format,
            sweep_bits_filepath,
            sweep_bits_format,
            detection_events_filepath,
            detection_events_format,
            append_observables,
            obs_out_filepath,
            obs_out_format,
        )
    }
}
