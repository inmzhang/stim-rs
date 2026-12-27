use stim_cxx::{Circuit, SmokeProbe, build_metadata, pinned_stim_commit};

#[test]
fn reports_bridge_state_and_handles_batched_input() {
    let metadata = build_metadata();
    assert_eq!(metadata.crate_name, "stim-cxx");
    assert_eq!(metadata.cxx_standard, "c++20");
    assert_eq!(pinned_stim_commit().len(), 40);
    if let Ok(expected) = std::env::var("STIM_RS_TEST_MODE") {
        assert_eq!(metadata.vendor_stim_mode, expected);
    }
    assert!(matches!(
        metadata.vendor_stim_mode,
        "override" | "packaged" | "prebuilt" | "prebuilt-dir"
    ));

    let probe = SmokeProbe::new();
    let description = probe.describe();
    assert!(
        description.contains("stim-cxx bridge smoke"),
        "unexpected description: {description}"
    );
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    assert!(description.contains(std::env::consts::OS));
    assert_eq!(probe.weighted_checksum(&[1, 2, 3, 4]), 30);
}

#[test]
fn links_and_executes_the_native_simulator() {
    let circuit = Circuit::from_stim_program_text("X 0\nM 0 1\nDETECTOR rec[-1]").unwrap();
    let mut sampler = circuit.compile_sampler(false);
    assert_eq!(sampler.sample_bit_packed(257), vec![1; 257]);
    let mut detector = circuit.compile_detector_sampler_with_seed(42);
    assert_eq!(detector.sample_bit_packed(257), vec![0; 257]);
    assert!(Circuit::from_stim_program_text("INVALID_OP 0").is_err());
}

#[test]
fn invalid_repeat_blocks_and_filters_fail_without_mutation() {
    let body = Circuit::from_stim_program_text("M 0").unwrap();
    let mut circuit = Circuit::new();
    assert!(
        circuit
            .insert_repeat_block(1, 2, &body, "bad index")
            .is_err()
    );
    assert!(
        circuit
            .insert_repeat_block(0, 0, &body, "zero count")
            .is_err()
    );
    assert!(circuit.is_empty());
    assert!(
        body.explain_detector_error_model_errors("repeat 0 {\nerror(1) D0\n}", true, false)
            .is_err()
    );
    assert!(body.diagram("matchgraph-svg-invalid").is_err());
    let fragment = Circuit::from_stim_program_text("DETECTOR rec[-1]").unwrap();
    assert!(
        fragment
            .diagram("unknown")
            .unwrap_err()
            .what()
            .contains("Unrecognized diagram")
    );
    let mut clifford = stim_cxx::CliffordString::new(1);
    assert!(clifford.repeat_assign(u64::MAX).is_err());
    assert_eq!(clifford.num_qubits(), 1);
}

#[test]
fn conflicting_observable_modes_fail_before_opening_output() {
    let file = std::env::temp_dir().join(format!("stim-modes-{}", std::process::id()));
    std::fs::write(&file, b"preserve").unwrap();
    let mut sampler = Circuit::new().compile_detector_sampler_with_seed(42);
    assert!(
        sampler
            .sample_write_with_options(0, file.to_str().unwrap(), "01", "", "01", true, true)
            .is_err()
    );
    assert_eq!(std::fs::read(&file).unwrap(), b"preserve");
    sampler
        .sample_write_with_options(3, file.to_str().unwrap(), "01", "", "ptb64", false, false)
        .unwrap();
    std::fs::remove_file(file).unwrap();
}

#[test]
fn m2d_prepend_unused_dem_format_and_huge_repeat_texts_behave_safely() {
    let circuit =
        Circuit::from_stim_program_text("M 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
            .unwrap();
    let converter = circuit.compile_m2d_converter(false);
    let (prepended, separate) = converter
        .try_convert_packed(&[0b10], None, 1, stim_cxx::ObservableMode::Prepend)
        .unwrap();
    assert_eq!(prepended, vec![0b01]);
    assert!(separate.is_empty());

    let dem = stim_cxx::DetectorErrorModel::from_dem_text("error(1) D0 L0").unwrap();
    let mut dem_sampler = dem.try_compile_sampler(0).unwrap();
    let file = std::env::temp_dir().join(format!("stim-dem-opt-{}", std::process::id()));
    dem_sampler
        .sample_write(
            3,
            "",
            "ptb64",
            file.to_str().unwrap(),
            "01",
            "",
            "ptb64",
            false,
        )
        .unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), b"1\n1\n1\n");
    std::fs::remove_file(file).unwrap();

    let huge =
        Circuit::from_stim_program_text("REPEAT 4294967296 {\nREPEAT 4294967296 {\nH 0\n}\n}")
            .unwrap();
    assert!(huge.try_flattened_operation_texts().is_err());
}
