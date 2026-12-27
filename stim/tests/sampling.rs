use stim::{
    Array2, BitTable, Circuit, ConvertedMeasurements, DetectorErrorModel, FlipSimulator,
    ShotDataFormat, read_shot_data_file, read_shot_data_file_bit_packed,
    read_shot_data_file_bit_packed_separate_observables, read_shot_data_file_separate_observables,
    write_shot_data_file, write_shot_data_file_bit_packed,
};

fn path(test: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("stim-sampling-{}-{test}", std::process::id()))
}

#[test]
fn empty_batches_keep_both_dimensions_and_do_not_poison_replay() {
    let c: Circuit = "M 0 1\nDETECTOR rec[-1]".parse().unwrap();
    assert_eq!(c.compile_sampler(false).sample(0).dim(), (0, 2));
    let mut detector = c.compile_detector_sampler();
    let (d, o) = detector.sample_separate_observables(3);
    assert_eq!((d.dim(), o.dim()), ((3, 1), (3, 0)));
    assert_eq!(detector.sample_append_observables(3), d);
    assert_eq!(detector.sample_prepend_observables(0).dim(), (0, 1));
    let empty = Circuit::new();
    assert_eq!(empty.compile_sampler(false).sample(5).dim(), (5, 0));
    let zero = Array2::default((5, 0));
    assert_eq!(
        empty
            .compile_m2d_converter(false)
            .convert_measurements(zero.view(), true)
            .unwrap(),
        zero
    );

    let dem: DetectorErrorModel = "error(1) D0".parse().unwrap();
    let mut sampler = dem.compile_sampler();
    assert_eq!(sampler.sample(0).0.dim(), (0, 1));
    assert_eq!(sampler.sample_replay(&[], 0).2.dim(), (0, 1));
    let dets = path("after-zero-dets");
    let obs = path("after-zero-obs");
    sampler
        .sample_write(
            3,
            &dets,
            ShotDataFormat::Bits01,
            &obs,
            ShotDataFormat::Bits01,
        )
        .unwrap();
    assert_eq!(std::fs::read_to_string(&dets).unwrap(), "1\n1\n1\n");
    std::fs::remove_file(dets).unwrap();
    std::fs::remove_file(obs).unwrap();
}

#[test]
fn packed_errors_are_recoverable_and_do_not_consume_rng() {
    let dem: DetectorErrorModel = "error(0.5) D0 L1".parse().unwrap();
    let mut sampler = dem.compile_sampler_with_seed(7);
    assert!(sampler.try_sample_bit_packed(1, Some(&[]), true).is_err());
    assert!(
        sampler
            .try_sample_bit_packed(u64::MAX, Some(&[]), false)
            .is_err()
    );
    let (d, o, e) = sampler.try_sample_bit_packed(11, None, false).unwrap();
    let expected = dem.compile_sampler_with_seed(7).sample_bit_packed(11);
    assert_eq!((d, o), (expected.0, expected.1));
    assert!(e.is_empty());
    let (d, o, e) = sampler
        .try_sample_bit_packed(1, Some(&[255]), true)
        .unwrap();
    assert_eq!((d, o, e), (vec![1], vec![2], vec![1]));

    let circuit: Circuit = "CX sweep[0] 0\nM 0\nDETECTOR rec[-1]".parse().unwrap();
    let converter = circuit.compile_m2d_converter(false);
    assert!(
        converter
            .try_convert_bit_packed(&[], None, 1, false, false)
            .is_err()
    );
    assert!(
        converter
            .try_convert_bit_packed(&[0], Some(&[]), 1, true, false)
            .is_err()
    );
    assert!(
        converter
            .try_convert_bit_packed(&[], None, u64::MAX, true, false)
            .is_err()
    );
    assert_eq!(
        converter
            .try_convert_bit_packed(&[255], Some(&[1]), 1, true, false)
            .unwrap()
            .0,
        [0]
    );
    assert!(
        circuit
            .compile_sampler(true)
            .try_sample_bit_packed(u64::MAX)
            .is_err()
    );
}

#[test]
fn custom_references_and_non_aligned_observables() {
    let c: Circuit = "M 0 1 2\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
        .parse()
        .unwrap();
    assert!(c.compile_sampler_with_reference(&[true], 0).is_err());
    assert!(c.compile_sampler_with_reference_bit_packed(&[], 0).is_err());
    let mut reference = c
        .compile_sampler_with_reference_bit_packed(&[0xff], 1)
        .unwrap();
    assert_eq!(reference.sample_bit_packed(2), [7, 7]);
    let converter = c.compile_m2d_converter(false);
    let (d, o) = converter.convert_measurements_bit_packed_separate_observables(&[2, 4, 6], 3);
    assert_eq!(d, [0, 1, 1]);
    assert_eq!(o, [1, 0, 1]);
    assert_eq!(
        converter
            .try_convert_bit_packed(&[2, 4, 6], None, 3, true, true)
            .unwrap(),
        (vec![2, 1, 3], vec![1, 0, 1])
    );
    assert_eq!(
        converter
            .convert(
                ndarray::array![[false, true, false], [false, false, true]].view(),
                None,
                true,
                true
            )
            .unwrap(),
        ConvertedMeasurements::DetectionEventsAndObservables(
            ndarray::array![[false, true], [true, false]],
            ndarray::array![[true], [false]],
        )
    );
    assert_eq!(
        converter.convert_measurements_bit_packed(&[2, 4, 6], 3, true),
        [2, 1, 3]
    );

    let c: Circuit = "X_ERROR(1) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
        .parse()
        .unwrap();
    let mut sampler = c.compile_detector_sampler();
    for n in [1, 7, 129, 256, 17] {
        assert_eq!(
            sampler.sample_bit_packed_with_observables(n, true).unwrap(),
            vec![2; n as usize]
        );
        assert_eq!(
            sampler
                .sample_bit_packed_with_observables(n, false)
                .unwrap(),
            vec![1; n as usize]
        );
    }
}

#[test]
fn flip_arrays_share_both_axis_orders_and_pack_the_last_axis() -> stim::Result<()> {
    let mut sim = FlipSimulator::try_new(3, true, 5, 1)?;
    sim.set_pauli_flip('X', 4, 0)?;
    sim.set_pauli_flip('Z', 2, 1)?;
    sim.set_pauli_flip('Y', 1, 2)?;
    let records = ndarray::array![
        [true, false, true],
        [false, true, false],
        [true, false, false],
        [false, false, true]
    ];
    sim.append_measurement_flips(records.view())?;
    sim.r#do(
        &"DETECTOR rec[-1]\nDETECTOR rec[-3] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-2]"
            .parse::<Circuit>()?,
    )?;
    assert_eq!(sim.peek_pauli_flips()?[2], sim.peek_pauli_flip(-1)?);
    let expected = [
        ndarray::array![
            [false, false, false, false, true],
            [false, false, false, false, false],
            [false, true, false, false, false]
        ],
        ndarray::array![
            [false, false, false, false, false],
            [false, false, true, false, false],
            [false, true, false, false, false]
        ],
        records.t().to_owned(),
        ndarray::array![[false, true], [false, true], [true, true]],
        ndarray::array![[true], [false], [false]],
    ];
    for transpose in [false, true] {
        for packed in [false, true] {
            let arrays = sim.to_ndarray_with_options(packed, transpose);
            if transpose {
                assert_eq!(arrays, sim.to_ndarray(packed));
            } else {
                assert_eq!(arrays.measurement_flips, sim.get_measurement_flips(packed));
            }
            let tables = [
                arrays.xs,
                arrays.zs,
                arrays.measurement_flips,
                arrays.detector_flips,
                arrays.observable_flips,
            ];
            for (actual, matrix) in tables.into_iter().zip(&expected) {
                let view = if transpose { matrix.view() } else { matrix.t() };
                let want = if packed {
                    BitTable::PackedMatrix(Array2::from_shape_fn((view.nrows(), 1), |(r, _)| {
                        view.row(r)
                            .iter()
                            .enumerate()
                            .fold(0, |v, (i, &b)| v | (u8::from(b) << i))
                    }))
                } else {
                    BitTable::BoolMatrix(view.to_owned())
                };
                assert_eq!(actual, want);
            }
        }
    }
    Ok(())
}

#[test]
fn packed_tiles_cover_partial_words_reference_xor_and_observable_boundaries() -> stim::Result<()> {
    use std::fmt::Write;
    const D: usize = 131;
    const N: usize = 267;
    let mut text = String::new();
    let mut model = String::new();
    let bit = |q: usize| q % 5 < 2;
    for q in 0..N {
        if bit(q) {
            writeln!(text, "X_ERROR(1) {q}").unwrap();
        }
        writeln!(model, "error(0.5) D{q} L{q}").unwrap();
    }
    for q in 0..N {
        writeln!(text, "M {q}").unwrap();
    }
    for q in 0..N {
        if q < D {
            writeln!(text, "DETECTOR rec[-{}]", N - q).unwrap();
        } else {
            writeln!(text, "OBSERVABLE_INCLUDE({}) rec[-{}]", q - D, N - q).unwrap();
        }
    }
    let c: Circuit = text.parse()?;
    let reference: Vec<_> = (0..N).map(|q| q % 3 == 0).collect();
    let mut measure = c.compile_sampler_with_reference(&reference, 7)?;
    let mut detect = c.compile_detector_sampler_with_seed(11);
    let convert = c.compile_m2d_converter(true);
    let mut dem = model
        .parse::<DetectorErrorModel>()?
        .try_compile_sampler(2)?;
    for shots in [1usize, 63, 64, 65, 127, 128, 129, 256, 259, 17] {
        let measurements = measure.sample(shots as u64);
        let prepended = detect.sample_prepend_observables(shots as u64);
        let appended = detect.sample_append_observables(shots as u64);
        for (q, &reference_bit) in reference.iter().enumerate() {
            assert!(
                measurements
                    .column(q)
                    .iter()
                    .all(|&v| v == (bit(q) ^ reference_bit))
            );
            assert!(appended.column(q).iter().all(|&v| v == bit(q)));
            assert!(
                prepended
                    .column((q + N - D) % N)
                    .iter()
                    .all(|&v| v == bit(q))
            );
        }
        let mut input: Vec<u8> = (0..shots * N.div_ceil(8))
            .map(|i| i.wrapping_mul(37) as u8)
            .collect();
        let (all, obs) = convert.try_convert_bit_packed(&input, None, shots as u64, true, true)?;
        let (d, o, e) = dem.try_sample_bit_packed(shots as u64, Some(&input), true)?;
        for (s, row) in input.chunks_mut(N.div_ceil(8)).enumerate() {
            *row.last_mut().unwrap() &= 7;
            for q in D..N {
                let packed = obs[s * (N - D).div_ceil(8) + (q - D) / 8];
                assert_eq!((packed >> ((q - D) % 8)) & 1, (row[q / 8] >> (q % 8)) & 1);
            }
        }
        for data in [all, d, o, e] {
            assert_eq!(data, input);
        }
    }
    Ok(())
}

#[test]
fn sparse_dem_error_output_round_trips_repeats_padding_and_partial_batches() -> stim::Result<()> {
    // Only one error can fire, at a non-byte-aligned position past the last SIMD boundary.
    let dem: DetectorErrorModel = "repeat 1026 {\nerror(0) D0\n}\nerror(1) D1 L0".parse()?;
    let mut sampler = dem.compile_sampler_with_seed(19);
    for shots in [1, 63, 65, 128, 257, 513] {
        let (d, o, e) = sampler.try_sample_bit_packed(shots, None, true)?;
        assert_eq!(d, vec![2; shots as usize]);
        assert_eq!(o, vec![1; shots as usize]);
        assert_eq!(e.len(), shots as usize * 129);
        for row in e.as_chunks::<129>().0 {
            assert_eq!(&row[..128], &[0; 128]);
            assert_eq!(row[128], 4);
        }
        assert_eq!(sampler.sample_bit_packed_replay(&e, shots), (d, o, e));
    }
    Ok(())
}

#[test]
fn optional_dem_outputs_and_nonexistent_aliases_are_checked_before_opening() -> stim::Result<()> {
    use ShotDataFormat::Bits01;
    let input = path("replay-入力");
    let output = path("obs-測定");
    let alias = output
        .parent()
        .unwrap()
        .join(".")
        .join(output.file_name().unwrap());
    let mut sampler = "error(1) D1 L0"
        .parse::<DetectorErrorModel>()?
        .try_compile_sampler(0)?;
    assert!(
        sampler
            .sample_write_with_options(
                2,
                Some((&output, Bits01)),
                Some((&alias, Bits01)),
                None,
                None
            )
            .is_err()
    );
    assert!(!output.exists());
    sampler.sample_write_with_options(2, None, None, Some((&input, Bits01)), None)?;
    assert_eq!(std::fs::read(&input).unwrap(), b"1\n1\n");
    sampler.sample_write_with_options(
        2,
        None,
        Some((&output, Bits01)),
        None,
        Some((&input, Bits01)),
    )?;
    assert_eq!(std::fs::read(&output).unwrap(), b"1\n1\n");
    sampler.sample_write_with_options(2, Some((&output, Bits01)), None, None, None)?;
    assert_eq!(std::fs::read(&output).unwrap(), b"01\n01\n");
    std::fs::remove_file(input).unwrap();
    std::fs::remove_file(output).unwrap();
    Ok(())
}

#[test]
fn file_read_batches_and_separate_observables_preserve_unaligned_bits() -> stim::Result<()> {
    use ShotDataFormat::B8;
    let file = path("batched");
    for (width, rows) in [(3usize, 22_000), (65537, 2)] {
        let input = Array2::from_shape_fn((rows, width), |(r, c)| (r * 73 + c * 17) as u8);
        write_shot_data_file_bit_packed(input.view(), &file, B8, width * 8, 0, 0)?;
        assert_eq!(
            read_shot_data_file_bit_packed(&file, B8, width * 8, 0, 0)?,
            input
        );
    }
    for split in 0..=21 {
        let shots = Array2::from_shape_fn((9, 21), |(r, c)| (r + c) % 3 == 0);
        write_shot_data_file(shots.view(), &file, B8, 0, split, 21 - split)?;
        let (d, o) = read_shot_data_file_separate_observables(&file, B8, 0, split, 21 - split)?;
        let (dp, op) =
            read_shot_data_file_bit_packed_separate_observables(&file, B8, 0, split, 21 - split)?;
        for (bits, packed, offset) in [(d, dp, 0), (o, op, split)] {
            assert_eq!(packed.dim(), (9, bits.ncols().div_ceil(8)));
            for ((r, c), &value) in bits.indexed_iter() {
                assert_eq!(value, shots[[r, c + offset]]);
                assert_eq!(value, (packed[[r, c / 8]] >> (c % 8)) & 1 != 0);
            }
            if bits.ncols() % 8 != 0 {
                assert!(
                    packed
                        .column(packed.ncols() - 1)
                        .iter()
                        .all(|b| b >> (bits.ncols() % 8) == 0)
                );
            }
        }
    }
    std::fs::remove_file(file).unwrap();
    Ok(())
}

#[test]
fn all_formats_round_trip_strided_rows_and_distinct_result_types() {
    use ShotDataFormat::*;
    let file = path("formats");
    let data = Array2::from_shape_fn((11, 64), |(col, row)| (col * 3 + row) % 7 < 2);
    for format in [Bits01, B8, R8, Dets, Hits, Ptb64] {
        write_shot_data_file(data.t(), &file, format, 4, 5, 2).unwrap();
        assert_eq!(
            read_shot_data_file(&file, format, 4, 5, 2).unwrap(),
            data.t()
        );
        let packed = read_shot_data_file_bit_packed(&file, format, 4, 5, 2).unwrap();
        assert_eq!(packed.dim(), (64, 2));
        assert!(packed.column(1).iter().all(|&b| b & !7 == 0));
        write_shot_data_file_bit_packed(packed.view(), &file, format, 4, 5, 2).unwrap();
        assert_eq!(
            read_shot_data_file(&file, format, 4, 5, 2).unwrap(),
            data.t()
        );
    }
    std::fs::write(&file, b"\n\n").unwrap();
    assert_eq!(
        read_shot_data_file(&file, Bits01, 0, 0, 0).unwrap().dim(),
        (2, 0)
    );
    std::fs::remove_file(file).unwrap();
}

#[test]
fn invalid_paths_and_widths_fail_before_truncation() {
    use ShotDataFormat::*;
    let data = ndarray::array![[true]];
    let file = path("preserve");
    std::fs::write(&file, b"1\n").unwrap();
    assert!(write_shot_data_file(data.view(), &file, Ptb64, 1, 0, 0).is_err());
    assert!(write_shot_data_file(data.view(), &file, Bits01, usize::MAX, 1, 0).is_err());
    assert!(
        write_shot_data_file(
            data.view(),
            format!("{}\0more", file.display()),
            Bits01,
            1,
            0,
            0
        )
        .is_err()
    );
    assert!(read_shot_data_file("", Bits01, 1, 0, 0).is_err());
    let circuit: Circuit = "M 0\nDETECTOR rec[-1]".parse().unwrap();
    assert!(
        circuit
            .compile_detector_sampler()
            .sample_write_separate_observables(1, &file, Bits01, "", Bits01)
            .is_err()
    );
    let input = path("measurement-input");
    std::fs::write(&input, b"0\n").unwrap();
    let observable = path("observable-preserve");
    std::fs::write(&observable, b"preserve").unwrap();
    for (program, input_type, output_type, obs_type) in [
        ("M 0", Bits01, Ptb64, Bits01),
        ("M 0", Bits01, Bits01, Ptb64),
        ("", B8, Bits01, Bits01),
        ("", R8, Bits01, Bits01),
        ("", Ptb64, Bits01, Bits01),
    ] {
        assert!(
            program
                .parse::<Circuit>()
                .unwrap()
                .compile_m2d_converter(false)
                .convert_file(
                    &input,
                    input_type,
                    None::<&str>,
                    Bits01,
                    &file,
                    output_type,
                    false,
                    Some(&observable),
                    obs_type
                )
                .is_err()
        );
        assert_eq!(std::fs::read(&file).unwrap(), b"1\n");
        assert_eq!(std::fs::read(&observable).unwrap(), b"preserve");
    }
    std::fs::remove_file(observable).unwrap();
    for (sweep, obs) in [(Some(""), None), (None, Some(""))] {
        assert!(
            circuit
                .compile_m2d_converter(false)
                .convert_file(
                    &input, Bits01, sweep, Bits01, &file, Bits01, false, obs, Bits01,
                )
                .is_err()
        );
    }
    std::fs::remove_file(input).unwrap();
    let converter = "M 0"
        .parse::<Circuit>()
        .unwrap()
        .compile_m2d_converter(false);
    assert!(
        converter
            .convert_file(
                &file,
                Bits01,
                None::<&str>,
                Bits01,
                &file,
                Bits01,
                false,
                None::<&str>,
                Bits01
            )
            .is_err()
    );
    assert_eq!(std::fs::read(&file).unwrap(), b"1\n");
    std::fs::remove_file(file).unwrap();
}

#[test]
fn reusable_samplers_clear_correlated_error_state_across_batches() -> stim::Result<()> {
    let circuit: Circuit = "ELSE_CORRELATED_ERROR(1) X0\nM 0\nDETECTOR rec[-1]".parse()?;
    let mut measurement = circuit.compile_sampler_with_seed(false, 7);
    let mut detector = circuit.compile_detector_sampler_with_seed(7);
    for shots in [4u64, 4, 8, 300, 4] {
        assert_eq!(
            measurement.sample_bit_packed(shots),
            vec![1; shots as usize]
        );
        assert_eq!(detector.sample_bit_packed(shots), vec![1; shots as usize]);
    }
    let mut flips = FlipSimulator::new(4, true, 1, 7);
    for _ in 0..2 {
        flips.r#do(&circuit)?;
        assert_eq!(
            flips.get_detector_flips(true),
            BitTable::PackedMatrix(ndarray::array![[15]])
        );
        flips.clear();
    }
    Ok(())
}

#[test]
#[cfg(target_os = "linux")]
fn disk_full_is_a_write_error() {
    let data = ndarray::array![[true]];
    assert!(
        write_shot_data_file(data.view(), "/dev/full", ShotDataFormat::Bits01, 1, 0, 0).is_err()
    );
}
