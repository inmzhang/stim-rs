# stim-cxx

Low-level [`cxx`](https://cxx.rs/) bridge to [Stim 1.16.0](https://github.com/quantumlib/Stim/tree/v1.16.0).
For the safe application API, use [`stim`](https://docs.rs/stim/).
Both crates require Rust 1.88+ and a C++20 compiler.

## Building

Cargo compiles the bridge on every supported platform. The crate includes
the upstream C++ sources and builds them in parallel when no verified
prebuilt archive is available. A Git checkout also needs
`git submodule update --init --recursive`.

Release packages can provide SHA-256 checksums for Linux x86-64 and Arm64,
macOS Arm64 and Windows x86-64 MSVC. The build checks the cached or downloaded
archive against the packaged manifest. Missing downloads or failed checksum
verification fall back to source. The repository's development manifest
contains no release checksums. Windows builds using `crt-static` compile
Stim from source to match the selected C runtime.

- Set `STIM_RS_BUILD_FROM_SOURCE=1` to skip all prebuilt libraries.
- Set `CARGO_NET_OFFLINE=true` to prevent build-script downloads while allowing
  a verified cached archive. A fully offline Cargo build also needs cached
  Rust dependencies.
- Set `STIM_RS_VENDOR_DIR` to build an alternate Stim source checkout.
  Its headers and source list must match the bridge.
- Set `STIM_RS_PREBUILT_DIR` to use a local library on a supported target.
  A plain `libstim.a` or `libstim.lib` is trusted as supplied. A release-named
  asset is checked when its checksum is in the manifest. Use the pinned
  source revision and matching compiler ABI and SIMD width.
- Set `STIM_RS_PREBUILT_BASE_URL` to change the release download directory.
  The packaged checksums still apply.

[`build_metadata()`](https://docs.rs/stim-cxx/latest/stim_cxx/fn.build_metadata.html)
reports the target and build mode. `pinned_stim_commit()` returns the expected
upstream commit, including when an override is active. See the
[developer guide](https://github.com/inmzhang/stim-rs#development) for
upgrade, conformance, sanitizer and benchmark commands.
