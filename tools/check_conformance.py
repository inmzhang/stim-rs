"""Compare the public Rust binding with the matching upstream Python wheel."""

import subprocess
import tomllib
from itertools import zip_longest
from pathlib import Path

import numpy as np
from check_api import UPSTREAM, audit_wheel, signatures

import stim

ROOT = Path(__file__).resolve().parents[1]
# Only deterministic measurements and errors. Seeds need not agree across SIMD builds.
PROGRAM = """
    R 0 1
    REPEAT 5 {
        X 0
        CX sweep[8] 1
        X_ERROR(1) 0 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1] rec[-2]
        TICK
    }
    OBSERVABLE_INCLUDE(0) rec[-2]
    OBSERVABLE_INCLUDE(8) rec[-1] rec[-5]
"""
CLIFFORD = "H 0 8\nS 1 2 8\nCX 0 1 8 2\nSQRT_YY 2 3\nX 4 7\nSWAP 3 8"
PAULI = "-iYXZ_Z_XXY"
MEASUREMENTS = "MXX 0 1\nMXX 1 2\nM 3"
FLOWS = ["X_X -> 1", "X_ -> 1", "Z3 -> 1"]


def simulator_results():
    flips = stim.FlipSimulator(
        batch_size=3, num_qubits=5, disable_stabilizer_randomization=True, seed=1
    )
    for pauli, qubit, instance in [("X", 4, 0), ("Z", 2, 1), ("Y", 1, 2)]:
        flips.set_pauli_flip(pauli, qubit_index=qubit, instance_index=instance)
    flips.append_measurement_flips(
        np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=bool)
    )
    flips.do(
        stim.Circuit(
            "DETECTOR rec[-1]\nDETECTOR rec[-3] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-2]"
        )
    )
    yield "flip.paulis", flips.peek_pauli_flips()
    for transpose in (False, True):
        for packed in (False, True):
            tables = flips.to_numpy(
                transpose=transpose,
                bit_packed=packed,
                output_xs=True,
                output_zs=True,
                output_measure_flips=True,
                output_detector_flips=True,
                output_observable_flips=True,
            )
            for i, data in enumerate(tables):
                label = f"flip.{int(transpose)}.{int(packed)}.{i}"
                yield label, (*data.shape, *data.astype(np.uint8).flat)

    sim = stim.TableauSimulator(seed=1)
    sim.do(stim.Circuit("H 0\nCX 0 1\nX 2"))
    yield "sim.stabilizers", sim.canonical_stabilizers()
    yield "sim.expectation", [sim.peek_observable_expectation(stim.PauliString("XX_"))]
    yield "sim.measure", [int(sim.measure(2))]
    yield "sim.kickback", [sim.measure_kickback(0)[1]]
    cs = stim.CliffordString.all_cliffords_string()
    cs[-1] = "H_XZ"
    for axis in "xyz":
        output, signs = getattr(cs, axis + "_outputs")(bit_packed_signs=True)
        yield f"clifford.{axis}", [output]
        yield f"clifford.{axis}.signs", signs
    yield "clifford", [cs]


def reference():
    expected = dict(simulator_results())
    for name, gate in stim.gate_data().items():
        expected[name + ".aliases"] = sorted(gate.aliases)
        expected[name + ".args"] = gate.num_parens_arguments_range
        flags = (
            gate.is_noisy_gate,
            gate.is_reset,
            gate.is_single_qubit_gate,
            gate.is_symmetric_gate,
            gate.is_two_qubit_gate,
            gate.is_unitary,
            gate.produces_measurements,
            gate.takes_measurement_record_targets,
            gate.takes_pauli_targets,
        )
        expected[name + ".flags"] = map(int, flags)

    c = stim.Circuit(PROGRAM)
    expected["reference"] = c.reference_sample(bit_packed=True)
    expected["detector_signs"], expected["observable_signs"] = (
        c.reference_detector_and_observable_signs(bit_packed=True)
    )
    expected["measurements"] = c.compile_sampler().sample(3, bit_packed=True)
    expected["detectors"], expected["observables"] = (
        c.compile_detector_sampler().sample(
            3, bit_packed=True, separate_observables=True
        )
    )
    for mode in ("prepend", "append"):
        expected[f"detectors.{mode}"] = c.compile_detector_sampler().sample(
            3, bit_packed=True, **{mode + "_observables": True}
        )
    converter = c.compile_m2d_converter()
    sweeps = np.zeros((3, c.num_sweep_bits), dtype=bool)
    sweeps[1, 8] = True
    expected["converted"] = converter.convert(
        measurements=expected["measurements"],
        sweep_bits=sweeps,
        bit_packed=True,
        append_observables=True,
    )
    unpacked = c.compile_sampler().sample(3)
    unpacked[2, 9] ^= True
    d, o = converter.convert(
        measurements=unpacked, sweep_bits=sweeps, separate_observables=True
    )
    expected["converted.shapes"] = (*d.shape, *o.shape)
    expected["converted.detectors"] = d.astype(np.uint8)
    expected["converted.observables"] = o.astype(np.uint8)
    expected["converted.both"], expected["converted.both.obs"] = converter.convert(
        measurements=expected["measurements"],
        bit_packed=True,
        separate_observables=True,
        append_observables=True,
    )
    marked = stim.Circuit(
        "M(0.25) 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    errors = marked.shortest_graphlike_error(canonicalize_circuit_errors=True)
    expected["crumble"] = [marked.to_crumble_url(skip_detectors=True, mark={1: errors})]

    dem = c.detector_error_model()
    expected["dem.detectors"], expected["dem.observables"], expected["dem.errors"] = (
        dem.compile_sampler().sample(
            dem.num_errors,
            bit_packed=True,
            return_errors=True,
            recorded_errors_to_replay=np.eye(dem.num_errors, dtype=bool),
        )
    )

    tableau = stim.Circuit(CLIFFORD).to_tableau()
    names = ["xx", "xz", "zx", "zz", "x_signs", "z_signs"]
    for name, data in zip(names, tableau.to_numpy(bit_packed=True), strict=True):
        expected["tableau." + name] = data
    p = tableau(stim.PauliString(PAULI))
    expected["pauli.x"], expected["pauli.z"] = p.to_numpy(bit_packed=True)
    expected["pauli.phase"] = [int(p.sign.real), int(p.sign.imag)]
    solutions = stim.Circuit(MEASUREMENTS).solve_flow_measurements(
        list(map(stim.Flow, FLOWS))
    )
    for i, indices in enumerate(solutions):
        expected[f"flow.{i}"] = indices if indices is not None else ["none"]
    return expected


def main():
    version = tomllib.loads(
        (ROOT / "stim-cxx/upstream.toml").read_text(encoding="utf-8")
    )["version"]
    if stim.__version__ != version:
        raise SystemExit(f"Expected Python stim=={version}, got {stim.__version__}")
    stubs = signatures((UPSTREAM / "stim.pyi").read_text(encoding="utf-8"))
    failures = list(audit_wheel(stim, stubs))
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {len(stubs)} stub entries against the Python wheel")
    expected = reference()
    command = [
        "cargo",
        "run",
        "-q",
        "--locked",
        "-p",
        "stim",
        "--example",
        "conformance",
    ]
    inputs = [PROGRAM, CLIFFORD, PAULI, MEASUREMENTS, *FLOWS]
    output = subprocess.check_output([*command, "--", *inputs], cwd=ROOT, text=True)
    lines = output.splitlines()
    for line in lines:
        label, *actual = line.split()
        if label not in expected:
            raise SystemExit(f"Unexpected or duplicate Rust result for {label}")
        values = expected.pop(label)
        if isinstance(values, np.ndarray):
            values = values.flat
        for i, (want, got) in enumerate(zip_longest(map(str, values), actual)):
            if want != got:
                raise SystemExit(f"{label}[{i}] mismatch, Python {want}, Rust {got}")
    if expected:
        raise SystemExit(f"Missing Rust results for {', '.join(expected)}")
    print(f"Matched {len(lines)} results against Python stim {version}")


if __name__ == "__main__":
    main()
