use std::hash::{DefaultHasher, Hash, Hasher};

use stim::{
    Circuit, CircuitDiagramType, CircuitInstruction, CircuitItem, CircuitRepeatBlock,
    CircuitTargetsInsideInstruction, CliffordString, Complex32, DemInstruction, DemInstructionType,
    DemItem, DemRepeatBlock, DemTarget, DemTargetWithCoords, DetectingRegionFilter,
    DetectorErrorModel, DetectorErrorModelDiagramType, Endian, FlipSimulator, Flow, Gate,
    GateTarget, GateTargetWithCoords, PauliString, Tableau, TableauSimulator,
    noise::{NoiseModel, Si1000, UniformDepolarizing},
};

#[test]
fn invalid_inputs_do_not_change_a_cached_circuit() -> stim::Result<()> {
    let mut c: Circuit = "H 0".parse()?;
    let cached = c.get(-1)?;
    for index in [isize::MIN, -2, 2, isize::MAX] {
        assert!(c.get(index).is_err());
        assert!(c.pop(index).is_err());
        assert!(c.insert(index, Circuit::new()).is_err());
    }
    for text in [
        "H 1\nBAD 0",
        "M 0\nDETECTOR rec[-0]",
        "REPEAT(1) 2 {\n}",
        "M[unfinished",
    ] {
        assert!(c.append_from_stim_program_text(text).is_err(), "{text}");
    }
    for q in [1 << 24, 1 << 31, u32::MAX] {
        assert!(c.append(Gate::M, &[q], &[]).is_err());
        assert!(CircuitInstruction::new(Gate::M, [q], [], "").is_err());
    }
    assert!(c.append(Gate::REPEAT, &[2], &[]).is_err());
    assert!(
        c.append(Gate::OBSERVABLE_INCLUDE, &[], &[4294967296.0])
            .is_err()
    );
    assert_eq!(c.get(0)?, cached);
    assert_eq!(c.to_string(), "H 0");
    Ok(())
}

#[test]
fn lookbacks_use_the_record_available_at_the_first_iteration() -> stim::Result<()> {
    assert_eq!(GateTarget::rec(-16_777_215)?.value(), -16_777_215);
    assert!(GateTarget::rec(i32::MIN).is_err());
    for text in [
        "rec[-0]",
        "rec[-+1]",
        "rec[0]",
        "rec[-16777216]",
        "!rec[-1]",
    ] {
        assert!(text.parse::<GateTarget>().is_err(), "{text}");
    }
    let fragment: Circuit = "REPEAT 3 {\nCX rec[-1] 0\nM 0\n}".parse()?;
    assert!(fragment.try_reference_sample_bit_packed().is_err());
    assert!(
        fragment
            .try_reference_detector_and_observable_signs_bit_packed()
            .is_err()
    );
    assert!(fragment.try_compile_sampler(true, 1).is_err());
    assert!(fragment.try_compile_detector_sampler(1).is_err());
    assert!(fragment.try_compile_m2d_converter(false).is_err());
    assert!(fragment.try_count_determined_measurements(false).is_err());
    assert!(fragment.detector_error_model().is_err());
    assert!(fragment.shortest_error_sat_problem().is_err());
    assert!(fragment.likeliest_error_sat_problem().is_err());
    assert!(
        fragment
            .explain_detector_error_model_errors(None, false)
            .is_err()
    );
    assert!(fragment.shortest_graphlike_error().is_err());
    assert!(
        fragment
            .search_for_undetectable_logical_errors(2, 2, true, false)
            .is_err()
    );
    assert!(fragment.has_flow(&"Z -> Z".parse()?, false).is_err());
    assert!(fragment.flow_generators().is_err());
    assert!(fragment.solve_flow_measurements(&[]).is_err());
    assert!(fragment.time_reversed_for_flows(&[], false).is_err());
    let first: Circuit = "M 0".parse()?;
    let mut sim = TableauSimulator::new();
    let mut flips = FlipSimulator::try_new(3, true, 0, 1)?;
    assert!(sim.r#do(&fragment).is_err());
    assert!(flips.r#do(&fragment).is_err());
    sim.r#do(&first)?;
    flips.r#do(&first)?;
    sim.r#do(&fragment)?;
    flips.r#do(&fragment)?;
    assert_eq!(sim.current_measurement_record().len(), 4);
    assert_eq!(flips.num_measurements(), 4);
    let mut full = first + fragment;
    full.append_from_stim_program_text("DETECTOR rec[-4]")?;
    assert_eq!(full.try_reference_sample_bit_packed()?, [0]);
    Ok(())
}

#[test]
fn invalid_probabilities_and_amplitudes_are_errors() -> stim::Result<()> {
    let task = "surface_code:unrotated_memory_z";
    assert!(Circuit::generated(task, 0, 3).is_err());
    assert!(Circuit::generated(task, 3, 0).is_err());
    assert!(Circuit::generated(task, 2048, 1).is_err());
    assert!(Circuit::generated(task, usize::MAX, 3).is_err());
    let mut c = Circuit::new();
    let mut sim = TableauSimulator::new();
    let mut flips = FlipSimulator::new(1, true, 1, 0);
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Circuit::generated_with_noise(task, 3, 2, p, 0., 0., 0.).is_err());
        assert!(c.append(Gate::QUBIT_COORDS, &[0], &[p]).is_err());
        assert!(
            c.detector_error_model_with_options(false, false, false, p, false, false)
                .is_err()
        );
        assert!(
            DemInstruction::new(
                DemInstructionType::Detector,
                [p],
                ["D0".parse::<DemTarget>()?],
                ""
            )
            .is_err()
        );
        assert!(sim.depolarize1(&[0], p).is_err());
        assert!(sim.measure_observable(&"Z".parse()?, p).is_err());
        assert!(flips.generate_bernoulli_samples(1, p as f32, true).is_err());
        assert!(UniformDepolarizing::new(p).is_err());
        assert!(Si1000::new(p).is_err());
        let amp = Complex32::new(1., p as f32);
        assert!(Tableau::from_state_vector(&[amp], Endian::Little).is_err());
        assert!(Tableau::from_unitary_matrix(&[vec![amp]], Endian::Big).is_err());
    }
    for p in [-0.1, 1.1] {
        assert!(sim.measure_observable(&"__X".parse()?, p).is_err());
    }
    assert_eq!(sim.num_qubits(), 0);
    assert!(sim.current_measurement_record().is_empty());
    assert!(c.is_empty());
    Ok(())
}

#[test]
fn checked_simulator_and_tableau_indices_and_empty_targets() -> stim::Result<()> {
    let mut sim = TableauSimulator::new();
    let bad = usize::MAX;
    assert!(sim.try_set_num_qubits(bad).is_err());
    assert!(sim.try_peek_bloch(bad).is_err());
    assert!(sim.try_peek_x(bad).is_err());
    assert!(sim.try_peek_y(bad).is_err());
    assert!(sim.try_peek_z(bad).is_err());
    assert!(sim.try_measure(bad).is_err());
    assert!(sim.try_measure_kickback(bad).is_err());
    assert!(sim.try_measure_many(&[0, bad]).is_err());
    assert!(sim.try_measure_many(&[])?.is_empty());
    assert!(sim.postselect_x(&[bad], true).is_err());
    sim.postselect_z(&[], false)?;
    assert!(sim.cx(&[0]).is_err());
    assert!(sim.h(&[1 << 24]).is_err());
    let t = Tableau::try_new(2)?;
    let mut joined = t.try_add(&Tableau::new(1))?;
    joined.try_add_assign(&t)?;
    assert_eq!(joined, Tableau::new(5));
    sim.try_do_tableau(&Tableau::new(0), &[])?;
    for targets in [&[][..], &[0, 0], &[0, bad]] {
        assert!(sim.try_do_tableau(&t, targets).is_err());
    }
    assert_eq!(sim.num_qubits(), 0);
    assert!(sim.current_measurement_record().is_empty());
    assert!(FlipSimulator::try_new(bad, true, 0, 0).is_err());
    assert!(Tableau::try_new(bad).is_err());
    assert!(Tableau::try_random(bad).is_err());
    assert!(Tableau::try_iter_all(31, false).is_err());
    assert_eq!(Tableau::try_iter_all(0, false)?.count(), 1);
    assert!(t.try_x_output(2).is_err());
    assert!(t.try_y_output(2).is_err());
    assert!(t.try_z_output(2).is_err());
    assert!(t.try_inverse_x_output(bad, false).is_err());
    assert!(t.try_inverse_y_output(bad, true).is_err());
    assert!(t.try_inverse_z_output(bad, false).is_err());
    assert!(t.x_output_pauli(0, 2).is_err());
    assert!(t.inverse_y_output_pauli(2, 0).is_err());
    assert!(t.try_conjugate(&"X".parse()?).is_err());
    assert_eq!(t.try_conjugate(&"-iXY".parse()?)?, "-iXY".parse()?);
    assert_eq!(t.pow(i64::MIN), t);
    Ok(())
}

#[test]
fn repeats_and_slices_own_their_bodies_and_tags() -> stim::Result<()> {
    let body: Circuit = "M 2".parse()?;
    let tag = "a]\\\n\r";
    let block = CircuitRepeatBlock::new(2, &body, tag)?;
    let mut c = Circuit::new();
    c.insert(0, block.clone())?;
    c.insert(0, "REPEAT[first] 3 {\nH 1\n}".parse::<Circuit>()?)?;
    assert_eq!(c.get(-1)?, CircuitItem::RepeatBlock(block.clone()));
    assert_eq!(
        c.pop(0)?,
        "REPEAT[first] 3 {\nH 1\n}".parse::<Circuit>()?.get(0)?
    );
    assert_eq!(c, block.to_string().parse()?);
    assert!(c.try_repeat(u64::MAX).is_err());
    assert_eq!(c.pop(-1)?, CircuitItem::RepeatBlock(block));
    assert_eq!(c, Circuit::new());
    assert!(c.slice(None, None, isize::MIN)?.is_empty());
    assert!(
        "repeat 2 {\nrepeat 0 {\n}\n}"
            .parse::<DetectorErrorModel>()
            .is_err()
    );
    let dem: DetectorErrorModel = "error[inner](0.25) D0".parse()?;
    assert!(DemRepeatBlock::new(0, &dem).is_err());
    let repeat = DemRepeatBlock::with_tag(3, &dem, tag)?;
    let mut model = dem.clone();
    model.append_dem_repeat_block(&repeat);
    let reversed = model.slice(None, None, -1)?;
    drop(model);
    assert_eq!(reversed.get(0)?, DemItem::RepeatBlock(repeat));
    assert_eq!(reversed.get(-1)?, dem.get(0)?);
    assert!(reversed.get(isize::MIN).is_err());
    assert!(reversed.slice(None, None, 0).is_err());
    assert!(reversed.slice(Some(1), Some(1), -1)?.is_empty());
    Ok(())
}

#[test]
fn invalid_dem_appends_preserve_the_model_and_cached_items() -> stim::Result<()> {
    use DemInstructionType::{Detector, Error, Repeat, ShiftDetectors};
    let mut model: DetectorErrorModel = "error[old](0.25) D1".parse()?;
    let cached = model[0].clone();
    let detector = DemTarget::relative_detector_id(0)?;
    assert!(model.append(Error, [f64::NAN], [detector], "").is_err());
    assert!(
        model
            .append(Error, [0.5], [DemTarget::separator()], "")
            .is_err()
    );
    assert!(model.append(Detector, [], [1u64], "").is_err());
    assert!(model.append(ShiftDetectors, [], [detector], "").is_err());
    assert!(model.append(ShiftDetectors, [], [u64::MAX], "").is_err());
    assert!(model.append(Repeat, [], [detector], "").is_err());
    assert_eq!(model.to_string(), "error[old](0.25) D1");
    assert_eq!(model[0], cached);
    model.append(ShiftDetectors, [1.0], [3u64], "shift")?;
    assert_eq!(
        model[1],
        DemItem::Instruction("shift_detectors[shift](1) 3".parse()?)
    );
    Ok(())
}

#[test]
fn enormous_detector_counts_can_be_queried_selectively() -> stim::Result<()> {
    let mut c = Circuit::new();
    c.append_repeat_block(u64::MAX, &"DETECTOR(1)".parse()?, "")?;
    assert!(c.get_detector_coordinates(None).is_err());
    assert!(
        c.detecting_regions_with_filters(&[DetectingRegionFilter::AllDetectors], None, false)
            .is_err()
    );
    assert_eq!(c.get_detector_coordinates(Some(&[0]))?[&0], [1.]);
    let mut dem = DetectorErrorModel::new();
    dem.append(
        DemInstructionType::Detector,
        [2.],
        [DemTarget::relative_detector_id(1 << 61)?],
        "",
    )?;
    assert!(dem.get_detector_coordinates(None).is_err());
    assert!(dem.get_detector_coordinates(Some(&[]))?.is_empty());
    assert!(dem.try_compile_sampler(0).is_err());
    assert!(
        dem.append(DemInstructionType::ShiftDetectors, [], [u64::MAX], "")
            .is_err()
    );
    for body in ["error(0.5) D0", "shift_detectors 1"] {
        let nested: DetectorErrorModel =
            format!("repeat 4294967296 {{\nrepeat 4294967296 {{\n{body}\n}}\n}}").parse()?;
        assert!(nested.try_compile_sampler(0).is_err());
    }
    Ok(())
}

fn same_key<T: Eq + Ord + Hash + std::fmt::Debug>(a: T, b: T) {
    let hash = |v: &T| {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    };
    assert_eq!(a, b);
    assert!(a.cmp(&b).is_eq());
    assert_eq!(hash(&a), hash(&b));
}

#[test]
fn keys_agree_for_signed_zero_and_identical_nan_payloads() -> stim::Result<()> {
    same_key(Gate::CX.data(), stim::GateData::new("CNOT")?);
    for name in [
        "error",
        "shift_detectors",
        "detector",
        "logical_observable",
        "repeat",
    ] {
        assert_eq!(name.parse::<DemInstructionType>()?.to_string(), name);
    }
    assert!("unknown".parse::<DemInstructionType>().is_err());
    let q = GateTarget::qubit(0, false)?;
    let d = DemTarget::relative_detector_id(0)?;
    let coords = |x| vec![x, f64::NAN, f64::INFINITY];
    let gate = |x| GateTargetWithCoords::new(q, coords(x));
    let target = |x| DemTargetWithCoords::new(d, coords(x));
    let location =
        |x| CircuitTargetsInsideInstruction::new("M", "", coords(x), 0, 1, vec![gate(x)]);
    same_key(gate(-0.), gate(0.));
    same_key(target(-0.), target(0.));
    same_key(location(-0.), location(0.));
    let circuit = |x| CircuitInstruction::new(Gate::QUBIT_COORDS, [q], [x], "");
    let dem = |x| DemInstruction::new(DemInstructionType::Detector, [x], [d], "");
    same_key(circuit(-0.)?, circuit(0.)?);
    same_key(dem(-0.)?, dem(0.)?);
    same_key(
        CircuitRepeatBlock::new(2, &"QUBIT_COORDS(-0) 0".parse()?, "")?,
        CircuitRepeatBlock::new(2, &"QUBIT_COORDS(0) 0".parse()?, "")?,
    );
    same_key(
        DemRepeatBlock::new(2, &"detector(-0) D0".parse()?)?,
        DemRepeatBlock::new(2, &"detector(0) D0".parse()?)?,
    );
    assert_ne!(
        target(f64::NAN),
        target(f64::from_bits(f64::NAN.to_bits() + 1))
    );
    Ok(())
}

#[test]
fn public_noise_presets_preserve_measurement_and_detector_layout() -> stim::Result<()> {
    let c: Circuit = "H 0\nTICK\nM 0\nDETECTOR rec[-1]".parse()?;
    for (noisy, flip) in [
        (c.with_noise(UniformDepolarizing::new(0.01)?)?, 0.01),
        (c.with_noise(Si1000::new(0.01)?)?, 0.05),
    ] {
        assert_eq!(noisy.num_measurements(), 1);
        assert_eq!(noisy.num_detectors(), 1);
        assert!(noisy.to_string().contains(&format!("M({flip}) 0")));
        assert_eq!(noisy.without_noise(), c);
    }
    Ok(())
}

#[test]
fn noise_presets_keep_boundary_coordinates_and_reject_duplicate_targets() -> stim::Result<()> {
    let c: Circuit =
        "MPP Z0\nTICK\nREPEAT 3 {\nH 0\nSHIFT_COORDS(2,3)\nTICK\n}\nMPP X0\nDETECTOR(1,2) rec[-1]"
            .parse()?;
    let coords = c.get_detector_coordinates(None)?;
    assert_eq!(coords[&0], [7., 11.]);
    for model in [
        &UniformDepolarizing::new(0.01)? as &dyn NoiseModel,
        &Si1000::new(0.01)?,
    ] {
        let noisy = model.noisy_circuit_skipping_mpp_boundaries(&c)?;
        assert_eq!(noisy.get_detector_coordinates(None)?, coords);
        for text in ["CX 0 1 0 2", "M 0 0", "MR 0 0", "R 0 0", "MXX 0 1 0 2"] {
            assert!(model.noisy_circuit(&text.parse()?).is_err(), "{text}");
        }
    }
    let clean: Circuit = "R 0 1\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nM 0 1".parse()?;
    assert_eq!(clean.with_noise(UniformDepolarizing::new(0.)?)?, clean);
    assert_eq!(clean.with_noise(Si1000::new(0.)?)?, clean);
    Ok(())
}

#[test]
fn typed_and_borrowed_targets_cover_the_stack_and_heap_paths() -> stim::Result<()> {
    for len in [0, 1, 64, 65, 1024] {
        let qubits: Vec<u32> = (0..len).collect();
        let targets: Vec<_> = qubits.iter().copied().map(GateTarget::from).collect();
        let op = CircuitInstruction::new(Gate::M, qubits.as_slice(), [], "m")?;
        assert_eq!(op, CircuitInstruction::new(Gate::M, &targets, [], "m")?);
        let mut circuit = Circuit::new();
        circuit.append_gate_targets_with_tag(Gate::M, &targets, &[], "m")?;
        let mut inserted = Circuit::new();
        inserted.insert(0, op)?;
        assert_eq!(inserted, circuit);
    }
    let bad = [1 << 24_u32];
    assert!(CircuitInstruction::new(Gate::H, bad.as_slice(), [], "").is_err());
    for gate in Gate::ALL
        .iter()
        .filter(|gate| gate.takes_measurement_record_targets())
    {
        let text = match gate {
            Gate::DETECTOR => "DETECTOR rec[-0]".to_owned(),
            Gate::OBSERVABLE_INCLUDE => "OBSERVABLE_INCLUDE(0) rec[-0]".to_owned(),
            Gate::XCZ | Gate::YCZ => format!("{gate} 0 rec[-0]"),
            _ => format!("{gate} rec[-0] 0"),
        };
        assert!(
            text.replace("-0", "-1").parse::<Circuit>().is_ok(),
            "{text}"
        );
        assert!(text.parse::<Circuit>().is_err(), "{text}");
    }
    Ok(())
}

#[test]
fn sparse_paulis_and_flow_indices_use_separate_limits() -> stim::Result<()> {
    for text in [
        "X16777216 -> 1",
        "1 -> -Z16777216",
        "1 -> X9999999999999999999",
        "1 -> -",
    ] {
        assert!(text.parse::<Flow>().is_err(), "{text}");
    }
    "1 -> rec[-16777216] xor obs[4294967295]".parse::<Flow>()?;
    for invalid in ["x", "I", "XY_", "X,Z", "Z🦀"] {
        assert!(PauliString::try_iter_all(1, 0, 1, invalid).is_err());
    }
    assert_eq!(PauliString::try_iter_all(1, 0, 1, "")?.count(), 1);
    assert_eq!(PauliString::try_iter_all(1, 0, 1, "ZZX")?.count(), 3);
    assert!(PauliString::try_new(usize::MAX).is_err());
    assert!(PauliString::try_random(usize::MAX).is_err());
    assert!(PauliString::try_random_with_imaginary(usize::MAX, true).is_err());
    assert!(PauliString::try_iter_all(usize::MAX, 0, 1, "X").is_err());
    assert_eq!(
        "X".parse::<PauliString>()?.try_to_tableau()?,
        Tableau::from_named_gate("X")?
    );
    let mut sim = TableauSimulator::new();
    sim.try_set_num_qubits(31)?;
    assert!(sim.try_state_vector(Endian::Little).is_err());
    Ok(())
}

#[test]
fn oversized_nested_repeats_fail_before_unrolling_or_resizing() -> stim::Result<()> {
    let c: Circuit = "REPEAT 4294967296 {\nREPEAT 4294967296 {\nM 0\n}\n}\nM 0".parse()?;
    assert!(c.try_flattened().is_err());
    assert!(c.detecting_regions().is_err());
    assert!(CliffordString::from_circuit(&c).is_err());
    assert!(c.try_compile_detector_sampler(0).is_err());
    assert!(
        c.try_reference_detector_and_observable_signs_bit_packed()
            .is_err()
    );
    let mut sim = FlipSimulator::try_new(2, true, 1, 0)?;
    assert!(sim.r#do(&c).is_err());
    assert_eq!(sim.num_measurements(), 0);
    let dem: DetectorErrorModel =
        "repeat 4294967296 {\nrepeat 4294967296 {\nshift_detectors 1\n}\n}".parse()?;
    assert!(dem.try_flattened().is_err());
    assert!(
        dem.try_diagram(DetectorErrorModelDiagramType::MatchGraphSvg)
            .is_err()
    );
    assert!(dem.try_shortest_error_sat_problem().is_err());
    assert!(dem.try_compile_sampler(1).is_err());
    let model: DetectorErrorModel = "error(0.1) D0\nshift_detectors 1".parse()?;
    assert_eq!(
        model.try_repeat(2)?.try_flattened()?,
        "error(0.1) D0\nerror(0.1) D1".parse::<DetectorErrorModel>()?
    );
    #[cfg(target_pointer_width = "32")]
    assert!(model.try_repeat(u64::MAX).is_err());
    Ok(())
}

#[test]
fn growing_paulis_only_copy_their_logical_words() -> stim::Result<()> {
    let mut p = PauliString::new(0) + PauliString::new(256);
    let mut sim = TableauSimulator::new();
    sim.set_inverse_tableau(&Tableau::new(256));
    sim.try_do_pauli_string(&p)?;
    assert_eq!(sim.current_inverse_tableau(), Tableau::new(256));
    assert_eq!(
        CliffordString::from_pauli_string(&p),
        CliffordString::new(256)
    );
    p.set(0, 'Z')?;
    p.set(255, 'X')?;
    let flow = Flow::from_parts(&p, &p, &[-1], &[3])?;
    assert_eq!(flow.input(), &p);
    assert_eq!(flow.output(), &p);
    assert_eq!(flow.measurements(), &[-1]);
    assert_eq!(flow.included_observables(), &[3]);
    sim.try_do_pauli_string(&p)?;
    assert_eq!(sim.current_inverse_tableau(), p.try_to_tableau()?);
    assert_eq!(sim.try_peek_z(255)?, -1);
    let clifford = CliffordString::from_pauli_string(&p);
    assert_eq!(clifford.get(0)?, Gate::Z);
    assert_eq!(clifford.get(-1)?, Gate::X);
    assert_eq!(clifford.pow(2), CliffordString::new(256));
    sim.try_do_pauli_string(&p)?;
    assert_eq!(sim.current_inverse_tableau(), Tableau::new(256));
    Ok(())
}

#[test]
fn sparse_observable_filters_only_visit_used_ids() -> stim::Result<()> {
    let circuit: Circuit = "R 0\nTICK\nM 0\nOBSERVABLE_INCLUDE(100000000) rec[-1]".parse()?;
    let target = DemTarget::logical_observable_id(100_000_000)?;
    let regions = circuit.detecting_regions_with_options(Some(&[target]), None, false)?;
    assert!(regions.contains_key(&target));
    assert_eq!(circuit.detecting_regions()?, regions);
    assert_eq!(
        circuit.detecting_regions_with_filters(
            &[DetectingRegionFilter::AllObservables],
            None,
            false
        )?,
        regions
    );
    Ok(())
}

#[test]
fn clifford_random_is_fresh_and_set_is_atomic() -> stim::Result<()> {
    assert_ne!(CliffordString::random(32), CliffordString::random(32));
    assert!(CliffordString::try_new(usize::MAX).is_err());
    assert!(CliffordString::try_random(usize::MAX).is_err());
    assert!(CliffordString::new(1).try_repeat(u64::MAX).is_err());
    let mut value = CliffordString::new(3);
    value.set(-1, "H_XZ")?;
    assert_eq!(value.get(2)?, Gate::H);
    let expected = value.clone();
    for (index, gate) in [(3, "I"), (-4, "H"), (1, "CX"), (0, "M"), (0, "BAD")] {
        assert!(value.set(index, gate).is_err());
        assert_eq!(value, expected);
    }
    Ok(())
}

#[test]
fn filters_share_wildcard_and_error_semantics() -> stim::Result<()> {
    use DetectingRegionFilter::*;
    let c: Circuit = "R 0 1\nTICK\nM 0 1\nDETECTOR(3,4) rec[-2]\nDETECTOR(5,6) rec[-1]".parse()?;
    let regions = |f| c.detecting_regions_with_filters(&[f], None, false);
    let diagram =
        |f| c.diagram_with_filters(CircuitDiagramType::DetSliceText, Some((1, 1)), None, &[f]);
    let prefix = || DetectorCoordinatePrefix(vec![f64::NAN, 6., f64::NAN]);
    let target = Target(DemTarget::relative_detector_id(1)?);
    assert!(!regions(prefix())?.is_empty());
    assert_eq!(regions(prefix())?, regions(target.clone())?);
    assert_eq!(diagram(prefix())?, diagram(target)?);
    assert!(regions(DetectorCoordinatePrefix(vec![5., 6., 7.]))?.is_empty());
    for invalid in [
        Target(DemTarget::separator()),
        DetectorCoordinatePrefix(vec![f64::INFINITY]),
        DetectorCoordinatePrefix(vec![f64::NEG_INFINITY]),
    ] {
        assert!(regions(invalid.clone()).is_err());
        assert!(diagram(invalid).is_err());
    }
    assert!(
        c.detecting_regions_with_options(Some(&[DemTarget::separator()]), None, false)
            .is_err()
    );
    Ok(())
}

#[test]
fn crumble_marks_use_the_first_explained_location() -> stim::Result<()> {
    let c: Circuit = "M(0.25) 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]".parse()?;
    let errors = c.shortest_graphlike_error_with_options(true, true)?;
    let marks = std::collections::BTreeMap::from([(1, errors)]);
    assert_eq!(
        c.to_crumble_url_with_marks(true, &marks)?,
        "https://algassert.com/crumble#circuit=;TICK;MARKX(1)1;MARKX(1)2;MARKX(1)0;TICK;M(0.25)0_1_2;OI(0)rec[-1]_"
    );
    assert_eq!(
        c.to_crumble_url_with_marks(false, &Default::default())?,
        c.to_crumble_url(false)?
    );
    Ok(())
}
