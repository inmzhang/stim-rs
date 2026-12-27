#!/usr/bin/env bash
# Instrument the native code linked into the Rust test executables.
set -euo pipefail
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "The sanitizer runner requires Linux x86_64" >&2
    exit 1
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/asan"
export CARGO_PROFILE_TEST_DEBUG=0
export STIM_RS_BUILD_FROM_SOURCE=1
export CXXFLAGS="-O1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all"
export RUSTFLAGS="-C link-arg=-lasan -C link-arg=-lubsan"
asan=$(gcc -print-file-name=libasan.so)
if [[ ! -f "$asan" ]]; then
    echo "GCC could not locate libasan.so" >&2
    exit 1
fi
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="env LD_PRELOAD=$asan"
cargo test --locked --workspace --lib --tests --jobs "${CARGO_BUILD_JOBS:-4}"
