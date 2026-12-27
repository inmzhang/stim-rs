set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all --check

clippy:
    cargo clippy --locked --workspace --all-targets -- -D warnings

test:
    cargo test --locked --workspace

test-doc:
    cargo test --locked --doc --workspace

doc-check:
    env RUSTDOCFLAGS=-Dwarnings cargo doc --locked --workspace --no-deps

upstream-check:
    python3 tools/upstream.py check

upstream-latest:
    python3 tools/upstream.py latest

upstream-update tag:
    python3 tools/upstream.py update {{quote(tag)}}

api: doc-check
    python3 tools/check_api.py

tool-tests:
    python3 -m unittest discover -s tools

conformance:
    uv run --isolated --no-project --python 3.13 --with "stim==$(python3 tools/upstream.py version)" --with numpy python tools/check_conformance.py

verify: fmt-check upstream-check tool-tests clippy test api

package-check:
    # Cargo caches unpublished workspace crates by temporary registry path and version.
    mkdir -p "${CARGO_TARGET_DIR:-target}/package"
    dir=$(mktemp -d "${CARGO_TARGET_DIR:-target}/package-check.XXXXXXXX"); \
        trap 'rm -rf "$dir"' EXIT; \
        STIM_RS_BUILD_FROM_SOURCE=1 cargo package --workspace --allow-dirty --frozen --target-dir "$dir"; \
        mv "$dir"/package/*.crate "${CARGO_TARGET_DIR:-target}/package/"

sanitizers:
    bash tools/sanitize.sh

benchmark *args:
    python3 tools/benchmark.py {{args}}

benchmark-quick:
    python3 tools/benchmark.py --quick --output target/benchmark-quick.json

pre-commit-install:
    pre-commit install
    pre-commit install --hook-type commit-msg

pre-commit-run:
    pre-commit run --all-files
