"""Measure warmed batches in isolated Linux processes, including native memory."""

import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def output(*args):
    return subprocess.check_output(args, encoding="utf-8").strip()


def build():
    rust = bridge = None
    messages = output(
        "cargo",
        "bench",
        "--locked",
        "-p",
        "stim",
        "--bench",
        "bindings",
        "--no-run",
        "--message-format=json-render-diagnostics",
    )
    for line in messages.splitlines():
        entry = json.loads(line)
        if entry.get("target", {}).get("name") == "bindings" and entry.get(
            "executable"
        ):
            rust = Path(entry["executable"])
        if entry["reason"] == "build-script-executed" and "STIM_RS_TARGET" in dict(
            entry["env"]
        ):
            bridge = entry
    if not rust or not bridge:
        sys.exit("Cargo did not report the benchmark executable and Stim build script")
    env = dict(bridge["env"])
    native = rust.with_name("native-stim")
    archive = (
        "libstim.a"
        if env["STIM_RS_VENDOR_STIM_MODE"].startswith("prebuilt")
        else "libstim-cxx-bridge.a"
    )
    dirs = [Path(link.removeprefix("native=")) for link in bridge["linked_paths"]]
    lib = next(d / archive for d in dirs if (d / archive).is_file())
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    flags = shlex.split(os.environ.get("CXXFLAGS", ""))
    if archive == "libstim.a" and env["STIM_RS_TARGET"] == "x86_64-unknown-linux-gnu":
        flags.extend(["-mno-avx2", "-msse2"])
    source = ROOT / "tools/bench_native.cc"
    subprocess.run(
        [
            *cxx,
            "-std=c++20",
            "-O3",
            "-fno-strict-aliasing",
            *flags,
            "-I",
            Path(env["STIM_RS_VENDOR_STIM_DIR"]) / "src",
            source,
            lib,
            "-o",
            native,
        ],
        check=True,
    )
    reference = subprocess.check_output([native, "--check", "0"])
    if not reference or reference != subprocess.check_output([rust, "--check"]):
        sys.exit("Seeded native and Rust packed samples differ")
    metadata = {
        "crate_version": tomllib.loads(
            Path("stim/Cargo.toml").read_text(encoding="utf-8")
        )["package"]["version"],
        "harness_sha256": hashlib.sha256(
            source.read_bytes() + Path("stim/benches/bindings.rs").read_bytes()
        ).hexdigest(),
        "stim_commit": env["STIM_RS_PINNED_STIM_COMMIT"],
        "mode": env["STIM_RS_VENDOR_STIM_MODE"],
        "target": env["STIM_RS_TARGET"],
        "rustc": output("rustc", "--version"),
        "cxx": output(*cxx, "--version").splitlines()[0],
        "cxxflags": flags,
        "rustflags": os.getenv("RUSTFLAGS", ""),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        ),
    }
    return rust, native, metadata


def sample(binary, case, ms):
    with subprocess.Popen(
        [binary, case, str(ms)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "STIM_BENCH_RSS": "1"},
    ) as proc:
        try:
            iterations, elapsed = map(int, proc.stdout.readline().split())
            status = Path(f"/proc/{proc.pid}/status").read_text(encoding="utf-8")
            peak = next(
                int(line.split()[1])
                for line in status.splitlines()
                if line.startswith("VmHWM:")
            )
        except (ValueError, StopIteration, OSError):
            sys.exit(
                f"Benchmark {case} exited early or returned invalid data ({binary})"
            )
        proc.stdin.close()
        if proc.wait() or min(iterations, elapsed, peak) <= 0:
            sys.exit(f"Benchmark failed: {case}")
    return {"iterations": iterations, "elapsed_ns": elapsed, "peak_kib": peak}


def summarize(samples):
    times = [s["elapsed_ns"] / s["iterations"] for s in samples]
    center = median(times)
    mad = median(abs(t - center) for t in times)
    return {
        "median_ns": center,
        "mad_ns": mad,
        "relative_mad": mad / center,
        "peak_kib": max(s["peak_kib"] for s in samples),
        "samples": samples,
    }


def check_baseline(before, metadata, ms, trials, cases):
    if cases.keys() != before["cases"].keys():
        raise ValueError("baseline has a different set of workloads")
    if before["trial_ms"] != ms or any(
        len(x["samples"]) != trials for x in before["cases"].values()
    ):
        raise ValueError("baseline uses a different trial count or duration")
    for key, value in metadata.items():
        if (
            key not in ("crate_version", "stim_commit")
            and before["environment"].get(key) != value
        ):
            raise ValueError(f"incompatible benchmark environment: {key}")
    if before["environment"]["stim_commit"] != metadata["stim_commit"]:
        print(
            "Stim changed between runs. Deltas include the upstream change.",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="three 30 ms trials instead of nine 200 ms trials",
    )
    parser.add_argument("--output", type=Path, default=Path("target/benchmark.json"))
    parser.add_argument(
        "--baseline", type=Path, help="report changes from an earlier JSON run"
    )
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error(
            "peak RSS uses Linux /proc. Run cargo bench -p stim --bench bindings for timing only"
        )
    before = (
        json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    )
    rust, native, metadata = build()
    ms, trials = (30, 3) if args.quick else (200, 9)
    cases = {case: rust for case in output(rust, "--list").splitlines()}
    cases.update({"native/measure-packed": native, "native/detect-packed": native})
    if before is not None:
        try:
            check_baseline(before, metadata, ms, trials, cases)
        except (KeyError, ValueError) as error:
            parser.error(str(error))
    rng = random.Random(42)
    results = {name: [] for name in cases}
    for _ in range(trials):
        for name in rng.sample(list(cases), len(cases)):
            results[name].append(sample(cases[name], name.split("/")[-1], ms))

    data = {name: summarize(samples) for name, samples in results.items()}
    report = {"environment": metadata, "trial_ms": ms, "cases": data}
    if before:
        report["baseline_environment"] = before["environment"]
        for name, row in data.items():
            for key in ("median_ns", "peak_kib"):
                row[key + "_change"] = row[key] / before["cases"][name][key] - 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "workload                  median ns      MAD ns   rel MAD    peak KiB"
        + ("    time Δ    RSS Δ" if before else "")
    )
    for name, row in data.items():
        delta = ""
        if before:
            delta = "".join(
                f"{row[key + '_change']:>10.1%}" for key in ["median_ns", "peak_kib"]
            )
        print(
            f"{name:24} {row['median_ns']:>10,.0f} {row['mad_ns']:>10,.0f}"
            f" {row['relative_mad']:>9.2%} {row['peak_kib']:>11,}{delta}"
        )
    print(f"Raw trials and build details saved to {args.output}")


if __name__ == "__main__":
    main()
