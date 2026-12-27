# stim-rs

[![crates.io](https://img.shields.io/crates/v/stim.svg)](https://crates.io/crates/stim)
[![docs.rs](https://docs.rs/stim/badge.svg)](https://docs.rs/stim)
[![CI](https://github.com/inmzhang/stim-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/inmzhang/stim-rs/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/inmzhang/stim-rs/branch/main/graph/badge.svg?token=8OXDnCQ8fx)](https://codecov.io/gh/inmzhang/stim-rs)

`stim-rs` **0.5.0** brings [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0)
to Rust for building stabilizer circuits, sampling detector events, and
analyzing quantum error correction. Both crates require **Rust 1.88 or newer**
and a **C++20 compiler**. Python is only needed for development checks.

## Sample a circuit

Add `stim = "0.5"` to your dependencies. Compile once and reuse the sampler
for successive batches.

```rust
use stim::{Circuit, noise::UniformDepolarizing};

fn main() -> stim::Result<()> {
    let circuit: Circuit = "H 0\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]".parse()?;
    let noisy = circuit.with_noise(UniformDepolarizing::new(0.001)?)?;
    let mut sampler = noisy.try_compile_detector_sampler(42)?;
    let events = sampler.try_sample_bit_packed(1_000)?;
    let fired = events.iter().filter(|&&row| row & 1 != 0).count();
    println!("{fired} shots violated the parity check");
    Ok(())
}
```

The one detector in this example uses bit zero of each byte. In general each
packed shot occupies `ceil(bits / 8)` bytes, least significant bit first,
with zero padding at the end of the row. Use `sampler.sample(shots)` for a
boolean `ndarray` of shape `(shots, detectors)`. Seedless sampler constructors
use zero. Use `stim::random_seed()?` for a fresh seed. Reproducibility also
depends on the Stim version, SIMD width and sequence of calls.

## API and native build

- [`stim`](https://docs.rs/stim/) is the public Rust crate. It provides
  circuits, detector error models, samplers, simulators, Pauli and Clifford
  strings, tableaus, flows, diagrams and shot I/O. Fallible methods return
  `stim::Result<T>`. Use `get` and the checked `try_*` methods for inputs
  that might be invalid. Indexing and convenience methods can panic.
  `CircuitInstruction::new` accepts `TryIntoGateTarget` items, including
  checked `u32` qubit indices, `GateTarget` values and references to either.
  Iterating over a circuit or detector error model reads items lazily and
  leaves repeat blocks intact.
- The [Python-to-Rust API map](docs/api.md) covers the 461 names in the pinned
  reference plus five deprecated names in the stubs. The audit checks that
  the listed Rust symbols exist. Conformance tests compare selected behaviors
  against the matching Python wheel.
- Rust also provides `stim::noise::UniformDepolarizing`, `stim::noise::Si1000`
  and the `NoiseModel` trait. `Circuit::with_noise` returns a new circuit.
  Clones share the preset's validated rules. Both presets expand repeat
  blocks and use `TICK` boundaries to schedule noise.
  A zero rate leaves gates noiseless. The presets reject repeated measurement,
  reset or multi-qubit use of a qubit within a tick, including a single
  instruction with duplicate targets.
- [`stim-cxx`](stim-cxx/README.md) owns native objects behind a typed
  [`cxx`](https://cxx.rs/) bridge. The package includes the pinned sources.
  A release can use a checksum-verified static library for a supported target.
  Set `STIM_RS_BUILD_FROM_SOURCE=1` to compile all of Stim locally.

## Development

A Git checkout needs the Stim submodule. Install Rust with rustfmt and Clippy,
a C++20 compiler, Python 3.11+, [just](https://github.com/casey/just) and
[uv](https://docs.astral.sh/uv/). The conformance recipe uses an isolated
Python 3.13 environment.

```sh
git submodule update --init --recursive
just verify
just conformance
just package-check
DOCS_RS=1 CARGO_TARGET_DIR=target/docs-rs just doc-check
cargo +1.88.0 check --locked --workspace --all-targets
just sanitizers
```

`just verify` checks formatting, the upstream pin and source list, Python
tools, Clippy, workspace tests including doctests, warning-free rustdoc and
the API map. `just package-check` builds both packaged crates offline using
cached Cargo dependencies and bundled C++ sources. The sanitizer recipe
instruments the C++ code with GCC ASan and UBSan on x86-64 Linux.
Keep the docs.rs target directory separate because it skips native linking.
Run `actionlint`, `shellcheck tools/*.sh`, `typos`, `ruff check tools` and
`ruff format --check tools` for workflow and tooling changes.
Optional Git hooks are available through `just pre-commit-install` and
`just pre-commit-run`.

## Benchmarks

On Linux, run the [benchmark driver](tools/benchmark.py) from the repository root.

```sh
just benchmark-quick
just benchmark --output target/benchmark.json
just benchmark --baseline target/baseline.json --output target/benchmark.json
```

The driver first compares the seeded packed measurement and detector bytes
with [direct C++ Stim](tools/bench_native.cc) linked to the same archive.
It then measures [17 Rust workloads](stim/benches/bindings.rs) and the two
native sampling controls in separate processes. Each trial includes an untimed
25 ms warmup. A full run uses nine trials of at least 200 ms each, a quick run three
of at least 30 ms. The JSON records raw samples, median time per operation,
median absolute deviation (MAD), MAD divided by the median, and the largest
process peak RSS (`VmHWM`, KiB). Peak RSS includes startup, native allocations,
executable pages and setup. The Rust samplers reuse Stim's frame simulator and
transpose tiles directly into the output. The native controls use Stim's batch
functions and full transposes to produce the same row layout.

Use the same harness, toolchain, build flags, CPU and trial settings for a
baseline. The [benchmark workflow](.github/workflows/benchmark.yml) accepts a
compatible branch, tag or commit for a same-runner comparison. Deltas across
different Stim commits include upstream changes. Outside Linux, use
`cargo bench --locked -p stim --bench bindings` for Rust timings alone.
To time a single workload, append `-- noise` for the default 100 ms or
`-- noise 500` for a 500 ms run.

## Upgrade Stim

`stim-cxx/upstream.toml` pins the version, commit and hashes of the API
reference and Python stubs. Start from a clean, initialized submodule.

```sh
just upstream-check
just upstream-latest
just upstream-update v1.16.0
```

Replace the example tag with the desired stable release. The update detaches
the submodule at that commit, rewrites the pin and reports signature changes.
Review new and removed entries even if the API check stops the recipe. Update
the bridge, safe wrappers, [inventory](docs/api.md) and tests together. Run
the development checks and benchmarks, then include both the submodule
revision and pin in the change. The [upstream workflow](.github/workflows/upstream.yml)
checks weekly and can prepare a patch and report for review without pushing.

## Releases and license

Use Conventional Commits for the release-plz changelog. The
[release workflow](.github/workflows/release.yml) builds and tests static
libraries for Linux x86-64 and Arm64, macOS Arm64 and Windows x86-64 MSVC.
It verifies the checksum manifest before publishing both crates and uploading
the assets for a merged release PR. A manual run builds and tests the libraries
by default. Select `publish` on the upstream repository's `main` branch to
publish an already bumped version or retry publication before the GitHub
release exists. The workflow uploads assets only when it creates a release.
If an upload fails after release creation, recover the original workflow
artifacts and verify them against the checksums in the published crate
before attaching the missing files to that release.

The bindings and vendored Stim sources use the [Apache-2.0 license](LICENSE).
