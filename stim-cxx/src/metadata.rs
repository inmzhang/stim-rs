use crate::{FlowData, Tableau, ffi};
use cxx::UniquePtr;

/// Build-time configuration of the bridge and linked Stim library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildMetadata {
    pub crate_name: &'static str,
    pub cxx_standard: &'static str,
    pub target: &'static str,
    pub vendor_stim_mode: &'static str,
    pub vendor_stim_dir: &'static str,
}

/// Returns the target, C++ standard, source directory and selected build mode.
pub fn build_metadata() -> BuildMetadata {
    BuildMetadata {
        crate_name: env!("CARGO_PKG_NAME"),
        cxx_standard: env!("STIM_RS_CXX_STANDARD"),
        target: env!("STIM_RS_TARGET"),
        vendor_stim_mode: env!("STIM_RS_VENDOR_STIM_MODE"),
        vendor_stim_dir: env!("STIM_RS_VENDOR_STIM_DIR"),
    }
}

/// Returns the upstream revision recorded in the packaged pin.
pub fn pinned_stim_commit() -> &'static str {
    env!("STIM_RS_PINNED_STIM_COMMIT")
}

pub struct GateData {
    inner: UniquePtr<ffi::GateDataHandle>,
}

impl GateData {
    #[must_use]
    pub fn name(&self) -> String {
        self.inner().name()
    }

    #[must_use]
    pub fn aliases(&self) -> Vec<String> {
        self.inner().aliases()
    }

    #[must_use]
    pub fn num_parens_arguments_range(&self) -> Vec<u8> {
        self.inner().num_parens_arguments_range()
    }

    #[must_use]
    pub fn is_noisy_gate(&self) -> bool {
        self.inner().is_noisy_gate()
    }

    #[must_use]
    pub fn is_reset(&self) -> bool {
        self.inner().is_reset()
    }

    #[must_use]
    pub fn is_single_qubit_gate(&self) -> bool {
        self.inner().is_single_qubit_gate()
    }

    #[must_use]
    pub fn is_symmetric_gate(&self) -> bool {
        self.inner().is_symmetric_gate()
    }

    #[must_use]
    pub fn is_two_qubit_gate(&self) -> bool {
        self.inner().is_two_qubit_gate()
    }

    #[must_use]
    pub fn is_unitary(&self) -> bool {
        self.inner().is_unitary()
    }

    #[must_use]
    pub fn produces_measurements(&self) -> bool {
        self.inner().produces_measurements()
    }

    #[must_use]
    pub fn takes_measurement_record_targets(&self) -> bool {
        self.inner().takes_measurement_record_targets()
    }

    #[must_use]
    pub fn takes_pauli_targets(&self) -> bool {
        self.inner().takes_pauli_targets()
    }

    pub fn flow_data(&self) -> Result<Vec<FlowData>, cxx::Exception> {
        self.inner().flows()
    }

    #[must_use]
    pub fn tableau(&self) -> Option<Tableau> {
        let inner = self.inner().tableau();
        if inner.is_null() {
            None
        } else {
            Some(Tableau { inner })
        }
    }

    #[must_use]
    pub fn inverse(&self) -> Option<Self> {
        let inner = self.inner().inverse();
        if inner.is_null() {
            None
        } else {
            Some(Self { inner })
        }
    }

    #[must_use]
    pub fn generalized_inverse(&self) -> Self {
        Self {
            inner: self.inner().generalized_inverse(),
        }
    }

    #[must_use]
    pub fn hadamard_conjugated(&self, unsigned_only: bool) -> Option<Self> {
        let inner = self.inner().hadamard_conjugated(unsigned_only);
        if inner.is_null() {
            None
        } else {
            Some(Self { inner })
        }
    }

    fn inner(&self) -> &ffi::GateDataHandle {
        self.inner
            .as_ref()
            .expect("stim-cxx gate data construction returned null")
    }
}

pub fn gate_data(name: &str) -> Result<GateData, cxx::Exception> {
    ffi::gate_data_by_name(name).map(|inner| GateData { inner })
}

pub struct SmokeProbe {
    inner: UniquePtr<ffi::SmokeProbe>,
}

impl SmokeProbe {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: ffi::new_smoke_probe(),
        }
    }

    #[must_use]
    pub fn describe(&self) -> String {
        self.inner().describe().to_string()
    }

    #[must_use]
    pub fn weighted_checksum(&self, values: &[u64]) -> u64 {
        self.inner().weighted_checksum(values)
    }

    fn inner(&self) -> &ffi::SmokeProbe {
        self.inner
            .as_ref()
            .expect("stim-cxx smoke probe construction returned null")
    }
}

impl Default for SmokeProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for GateData {
    fn clone(&self) -> Self {
        Self {
            inner: ffi::gate_data_clone(self.inner()),
        }
    }
}
