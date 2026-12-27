//! Companion to tools/check_conformance.py. Emit labelled values for the same inputs.

use stim::{BitTable, Circuit, CliffordString, FlipSimulator, Flow, Gate, TableauSimulator};

fn emit(label: &str, values: impl IntoIterator<Item = impl std::fmt::Display>) {
    print!("{label}");
    for value in values {
        print!(" {value}");
    }
    println!();
}

fn check_simulators() -> stim::Result<()> {
    let mut flips = FlipSimulator::try_new(3, true, 5, 1)?;
    for (pauli, qubit, instance) in [('X', 4, 0), ('Z', 2, 1), ('Y', 1, 2)] {
        flips.set_pauli_flip(pauli, qubit, instance)?;
    }
    flips.append_measurement_flips(
        ndarray::array![
            [true, false, true],
            [false, true, false],
            [true, false, false],
            [false, false, true]
        ]
        .view(),
    )?;
    flips.r#do(
        &"DETECTOR rec[-1]\nDETECTOR rec[-3] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-2]"
            .parse::<Circuit>()?,
    )?;
    emit("flip.paulis", flips.peek_pauli_flips()?);
    for transpose in [false, true] {
        for packed in [false, true] {
            let arrays = flips.to_ndarray_with_options(packed, transpose);
            for (i, table) in [
                arrays.xs,
                arrays.zs,
                arrays.measurement_flips,
                arrays.detector_flips,
                arrays.observable_flips,
            ]
            .into_iter()
            .enumerate()
            {
                let data = match table {
                    BitTable::BoolMatrix(a) => a.mapv(u8::from),
                    BitTable::PackedMatrix(a) => a,
                };
                let label = format!("flip.{}.{}.{i}", u8::from(transpose), u8::from(packed));
                emit(
                    &label,
                    [data.nrows(), data.ncols()]
                        .into_iter()
                        .chain(data.into_iter().map(usize::from)),
                );
            }
        }
    }
    let mut sim = TableauSimulator::with_seed(1);
    sim.r#do(&"H 0\nCX 0 1\nX 2".parse::<Circuit>()?)?;
    emit("sim.stabilizers", sim.canonical_stabilizers());
    emit(
        "sim.expectation",
        [sim.peek_observable_expectation(&"XX_".parse()?)?],
    );
    emit("sim.measure", [u8::from(sim.try_measure(2)?)]);
    // The random outcome can vary across builds. The kickback is deterministic.
    emit("sim.kickback", sim.try_measure_kickback(0)?.1);

    let mut cs = CliffordString::all_cliffords_string();
    cs.set(-1, "H_XZ")?;
    for (axis, (output, signs)) in [
        ("x", cs.x_outputs_bit_packed()),
        ("y", cs.y_outputs_bit_packed()),
        ("z", cs.z_outputs_bit_packed()),
    ] {
        emit(&format!("clifford.{axis}"), [output]);
        emit(&format!("clifford.{axis}.signs"), signs);
    }
    emit("clifford", [cs]);
    Ok(())
}

fn main() -> stim::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [program, clifford, pauli, measurements, flows @ ..] = args.as_slice() else {
        return Err(stim::StimError::new("run via tools/check_conformance.py"));
    };

    for gate in Gate::ALL {
        let g = gate.data();
        emit(&format!("{gate}.aliases"), g.aliases());
        emit(&format!("{gate}.args"), g.num_parens_arguments_range());
        let flags = [
            g.is_noisy_gate(),
            g.is_reset(),
            g.is_single_qubit_gate(),
            g.is_symmetric_gate(),
            g.is_two_qubit_gate(),
            g.is_unitary(),
            g.produces_measurements(),
            g.takes_measurement_record_targets(),
            g.takes_pauli_targets(),
        ];
        emit(&format!("{gate}.flags"), flags.map(u8::from));
    }

    check_simulators()?;
    let c: Circuit = program.parse()?;
    emit("reference", c.reference_sample_bit_packed());
    let (d, o) = c.reference_detector_and_observable_signs_bit_packed();
    emit("detector_signs", d);
    emit("observable_signs", o);
    let samples = c.compile_sampler(false).sample_bit_packed(3);
    let (d, o) = c
        .compile_detector_sampler()
        .sample_bit_packed_separate_observables(3);
    emit("measurements", &samples);
    emit("detectors", d);
    emit("observables", o);
    for (label, prepend) in [("detectors.prepend", true), ("detectors.append", false)] {
        emit(
            label,
            c.compile_detector_sampler()
                .sample_bit_packed_with_observables(3, prepend)?,
        );
    }
    let converter = c.compile_m2d_converter(false);
    let sweeps = [0, 0, 0, 1, 0, 0];
    emit(
        "converted",
        converter.convert_measurements_and_sweep_bits_bit_packed(&samples, &sweeps, 3, true),
    );
    // Vary the last observation and pass a non-contiguous sweep view.
    let mut unpacked = c.compile_sampler(false).sample(3);
    unpacked[[2, 9]] ^= true;
    let sweeps = stim::Array2::from_shape_fn((9, 3), |index| index == (8, 1));
    let (d, o) = converter
        .convert_measurements_and_sweep_bits_separate_observables(unpacked.view(), sweeps.t())?;
    emit(
        "converted.shapes",
        [d.nrows(), d.ncols(), o.nrows(), o.ncols()],
    );
    emit("converted.detectors", d.into_iter().map(u8::from));
    emit("converted.observables", o.into_iter().map(u8::from));
    let (both, obs) = converter.try_convert_bit_packed(&samples, None, 3, true, true)?;
    emit("converted.both", both);
    emit("converted.both.obs", obs);

    let marked: Circuit = "M(0.25) 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]".parse()?;
    let errors = marked.shortest_graphlike_error_with_options(true, true)?;
    emit(
        "crumble",
        [marked.to_crumble_url_with_marks(true, &[(1, errors)].into())?],
    );

    // Replay each error in isolation so cancellation cannot hide incorrect targets.
    let dem = c.detector_error_model()?;
    let n = dem.num_errors() as usize;
    let width = n.div_ceil(8);
    let mut errors = vec![0; n * width];
    for i in 0..n {
        errors[i * width + i / 8] = 1 << (i % 8);
    }
    let (d, o, e) = dem
        .compile_sampler()
        .sample_bit_packed_replay(&errors, dem.num_errors());
    emit("dem.detectors", d);
    emit("dem.observables", o);
    emit("dem.errors", e);

    let tableau = clifford
        .parse::<Circuit>()?
        .to_tableau(false, false, false)?;
    let (xx, xz, zx, zz, xs, zs) = tableau.to_ndarray_bit_packed()?;
    emit("tableau.xx", xx);
    emit("tableau.xz", xz);
    emit("tableau.zx", zx);
    emit("tableau.zz", zz);
    emit("tableau.x_signs", xs);
    emit("tableau.z_signs", zs);
    let p = tableau.conjugate(&pauli.parse()?);
    let (x, z) = p.to_ndarray_bit_packed();
    emit("pauli.x", x);
    emit("pauli.z", z);
    let phase = p.complex_phase();
    emit("pauli.phase", [phase.re as i8, phase.im as i8]);

    let flows = flows
        .iter()
        .map(|s| s.parse())
        .collect::<stim::Result<Vec<Flow>>>()?;
    let solutions = measurements
        .parse::<Circuit>()?
        .solve_flow_measurements(&flows)?;
    for (i, indices) in solutions.into_iter().enumerate() {
        match indices {
            Some(indices) => emit(&format!("flow.{i}"), indices),
            None => println!("flow.{i} none"),
        }
    }
    Ok(())
}
