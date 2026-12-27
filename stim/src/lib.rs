//! Safe Rust bindings for [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0).
//!
//! Building requires Rust 1.88 or later and a C++20 compiler. The
//! [`stim-cxx`](https://docs.rs/stim-cxx/) crate builds the typed `cxx` bridge
//! and links Stim. No Python interpreter is needed to use this crate.
//! The [API map](https://github.com/inmzhang/stim-rs/blob/main/docs/api.md)
//! lists the Rust equivalents of Stim's Python reference entries and deprecated
//! aliases. [`upstream_commit`] returns the pinned source revision.
//!
//! # Sample a circuit
//!
//! A Bell pair gives two correlated measurements. The detector fires when
//! their parity differs from the noiseless reference.
//!
//! ```
//! use stim::{Circuit, noise::UniformDepolarizing};
//!
//! let circuit: Circuit = "H 0\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]".parse()?;
//! let noisy = circuit.with_noise(UniformDepolarizing::new(0.001)?)?;
//! let mut sampler = noisy.try_compile_detector_sampler(42)?;
//! let events = sampler.try_sample_bit_packed(1_000)?;
//! assert_eq!(events.len(), 1_000);
//! assert!(events.iter().all(|&byte| byte <= 1));
//! # Ok::<(), stim::StimError>(())
//! ```
//!
//! # Choosing an interface
//!
//! - Build or parse a [`Circuit`]. Compile it once and reuse the
//!   [`MeasurementSampler`], [`DetectorSampler`] or
//!   [`MeasurementsToDetectionEventsConverter`] across batches.
//! - [`CircuitInstruction::new`] accepts [`TryIntoGateTarget`] items. Use
//!   `u32` for a checked qubit index or [`GateTarget`] for a richer operand.
//!   [`Circuit::iter`] and [`DetectorErrorModel::iter`] read one top-level
//!   item at a time and leave repeat blocks intact.
//! - Derive a [`DetectorErrorModel`] for error analysis and sample or replay
//!   independent errors with [`DemSampler`].
//! - Use [`TableauSimulator`] for interactive simulation or [`FlipSimulator`]
//!   to track many Pauli frames in parallel. [`PauliString`], [`CliffordString`],
//!   [`Tableau`] and [`Flow`] describe operations and stabilizer relations.
//! - [`noise::UniformDepolarizing`] and [`noise::Si1000`] are Rust presets for
//!   [`Circuit::with_noise`]. Implement [`noise::NoiseModel`] for a custom model.
//!
//! # Arrays, files and seeds
//!
//! Unpacked samples use [`Array2<bool>`] with one row per shot. Packed methods
//! store the first bit in the least significant bit of the first byte. Each
//! row is padded independently to a byte boundary. [`read_shot_data_file`] and
//! [`write_shot_data_file`] support the formats in [`ShotDataFormat`].
//! [`read_shot_data_file_separate_observables`] splits off the observable
//! columns. [`FlipSimulator::to_ndarray`] returns one row per batch instance.
//! Use [`FlipSimulator::to_ndarray_with_options`] for record-major output.
//!
//! Sampler constructors without a seed use zero. Use [`random_seed`] for an
//! independent run. Reproducing a stream requires the same seed, Stim version,
//! SIMD width and sequence of calls, including batch sizes.
//!
//! # Errors
//!
//! [`Result`] carries a [`StimError`] with a diagnostic from Rust or Stim.
//! Use [`Circuit::get`] for checked indexing and `try_*` methods such as
//! [`Circuit::try_compile_sampler`] and [`TableauSimulator::try_measure`] for
//! fallible operations. Indexing, operators and the corresponding convenience
//! methods can panic on invalid inputs.
//! [`Circuit::try_flattened`] and [`DetectorErrorModel::try_flattened`] check
//! expansion bounds. A valid expanded circuit can still require substantial memory.
//!
//! The [developer guide](https://github.com/inmzhang/stim-rs#development)
//! covers the upstream pin, conformance tests and native benchmarks.

mod circuit;
mod common;
mod dem;
mod metadata;
pub mod noise;
mod simulators;
mod stabilizers;

pub use circuit::{
    Circuit, CircuitDiagramType, CircuitErrorLocation, CircuitErrorLocationStackFrame,
    CircuitInsertOperation, CircuitInstruction, CircuitItem, CircuitRepeatBlock,
    CircuitTargetsInsideInstruction, DetectingRegionFilter,
};
pub(crate) use common::bit_packing::{pack_bits, unpack_bits};
pub use common::slicing::TopLevelItems;
pub(crate) use common::slicing::{normalize_index, slice_bounds};
pub use common::upstream_commit;
pub use common::{
    Complex32, Endian, OpenQasmVersion, Result, SatProblemFormat, ShotDataFormat, StimError,
    read_shot_data_file, read_shot_data_file_bit_packed,
    read_shot_data_file_bit_packed_separate_observables, read_shot_data_file_separate_observables,
    write_shot_data_file, write_shot_data_file_bit_packed,
};
pub use ndarray::{Array1, Array2};

pub use dem::{
    DemAppendOperation, DemInstruction, DemInstructionTarget, DemInstructionType, DemItem,
    DemRepeatBlock, DemTarget, DemTargetWithCoords, DetectorErrorModel,
    DetectorErrorModelDiagramType,
};
pub use metadata::{
    ExplainedError, FlippedMeasurement, Gate, GateData, GateTarget, GateTargetWithCoords,
    TryIntoGateTarget,
};
pub use simulators::{
    BitTable, ConvertedMeasurements, DemSampler, DetectorSampler, FlipSimulator,
    FlipSimulatorArrays, FlipSimulatorOperation, MeasurementSampler,
    MeasurementsToDetectionEventsConverter, TableauSimulator, TableauSimulatorOperation,
};
pub use stabilizers::{
    CliffordGateValue, CliffordString, Flow, PauliPhase, PauliString, PauliStringConjugation,
    PauliStringIterator, PauliValue, Tableau, TableauIterator, TableauSynthesisMethod,
};

/// Runs Stim's command-line interface in this process, without the executable name.
///
/// Most command errors are printed to stderr and return a nonzero status.
/// Commands can read stdin or write files. Pass only trusted arguments.
/// Embedded NUL bytes and uncaught native errors return [`StimError`].
pub fn main(command_line_args: &[&str]) -> Result<i32> {
    stim_cxx::run_cli(
        command_line_args
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect(),
    )
    .map_err(Into::into)
}

/// Draws a fresh simulation seed from the operating system using Stim.
///
/// Pass this to a `with_seed` constructor for independent runs. The existing
/// constructors without a seed retain their deterministic seed of zero.
pub fn random_seed() -> Result<u64> {
    stim_cxx::random_seed().map_err(Into::into)
}

#[cfg(test)]
pub(crate) mod test_util;

#[cfg(test)]
mod top_level_tests {
    use super::*;

    #[test]
    fn exposes_pinned_upstream_commit_metadata() {
        assert_eq!(upstream_commit().len(), 40);
    }

    #[test]
    fn cli_generates_a_parseable_circuit() {
        let file = test_util::unique_temp_path("gen").with_extension("stim");
        assert_eq!(
            main(&[
                "gen",
                "--code=repetition_code",
                "--task=memory",
                "--distance=3",
                "--rounds=2",
                "--out",
                file.to_str().unwrap()
            ])
            .unwrap(),
            0
        );
        assert_eq!(Circuit::from_file(&file).unwrap().num_qubits(), 5);
        std::fs::remove_file(file).unwrap();
        assert!(main(&["bad\0argument"]).is_err());
        random_seed().unwrap();
    }
}
