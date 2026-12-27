"""Check the reviewed API map against Stim's reference, stubs and public rustdoc."""

import argparse
import ast
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "stim-cxx/vendor/stim/doc"


def signatures(source):
    """Keep all overloads and property setters, ignoring formatting and docstrings."""
    result = {}

    def visit(nodes, prefix):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                result[node.name] = []
                visit(node.body, node.name + ".")
            elif isinstance(node, ast.FunctionDef):
                decorators = "".join(f"@{ast.unparse(d)} " for d in node.decorator_list)
                returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                signature = f"{decorators}({ast.unparse(node.args)}){returns}"
                result.setdefault(prefix + node.name, []).append(signature)

    visit(ast.parse(source).body, "")
    return result


def report_changes(old, new):
    for name in sorted(old.keys() | new.keys()):
        if old.get(name) != new.get(name):
            for marker, api in (("-", old), ("+", new)):
                if name in api:
                    for signature in api[name] or [""]:
                        print(f"{marker} {name} {signature}".rstrip())


def mappings(markdown):
    bindings = {}
    for name, targets in re.findall(
        r"^\| `([\w.]+)` \| (.+) \|$", markdown, re.MULTILINE
    ):
        symbols = re.findall(r"`([^`]+)`", targets)
        if name in bindings or not symbols:
            raise ValueError(f"Duplicate or empty API mapping for {name}")
        bindings[name] = symbols
    return bindings


def rust_symbols(directory):
    # Start at the public index. A previous build can leave stale item pages behind.
    index = (directory / "index.html").read_text(encoding="utf-8")
    symbols = set()
    for module in re.findall(r'class="mod" href="(\w+)/index.html"', index):
        symbols.update(f"{module}::{item}" for item in rust_symbols(directory / module))
    for kind, name in re.findall(
        r'class="(struct|enum|fn|trait)" href="\1\.(\w+)\.html"', index
    ):
        symbols.add(name)
        if kind == "fn":
            continue
        page = (directory / f"{kind}.{name}.html").read_text(encoding="utf-8")
        for member in re.findall(
            r' id="(?:method|tymethod|associatedconstant)\.(\w+)"', page
        ):
            symbols.add(f"{name}::{member}")
        for trait, owner in re.findall(r' id="impl-([^"]+?)-for-([^"]+)"', page):
            symbols.add(unquote(f"impl {trait} for {owner}"))
    return symbols


def reference_names(reference):
    return set(
        re.findall(r"^ *- \[`stim\.([\w.]+)`\]\(#stim\.\1\)", reference, re.MULTILINE)
    )


def audit_wheel(module, stubs):
    """Find public wheel exports and include the special methods listed in the stub."""
    actual = {name for name in dir(module) if not name.startswith("_")}
    for name in sorted(actual):
        item = getattr(module, name)
        if isinstance(item, type):
            for member in dir(item):
                qualified = f"{name}.{member}"
                if not member.startswith("_") or qualified in stubs:
                    actual.add(qualified)
    for name in sorted(actual - stubs.keys()):
        yield f"Missing from stubs: stim.{name}"
    for name in sorted(stubs.keys() - actual):
        yield f"Missing from wheel: stim.{name}"


def audit(documented, stubs, inventory, symbols):
    inventory, _, rust_only = inventory.partition("## Rust-only utilities")
    active = mappings(inventory.split("## Deprecated aliases")[0])
    all_bindings = mappings(inventory)
    for source, actual, expected in (
        ("reference", documented, active.keys()),
        ("stubs", stubs.keys(), all_bindings.keys()),
    ):
        for name in sorted(actual - expected):
            yield f"Unmapped {source} entry: stim.{name}"
        for name in sorted(expected - actual):
            yield f"Missing from {source}: stim.{name}"
    if symbols is not None:
        for target in re.findall(r"`([^`]+)`", rust_only):
            if target not in symbols:
                yield f"Missing Rust-only binding: {target}"
        for name, targets in all_bindings.items():
            for target in targets:
                if target.replace("::r#", "::") not in symbols:
                    yield f"Missing public Rust binding for stim.{name}: {target}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-only", action="store_true", help="skip the rustdoc check"
    )
    parser.add_argument(
        "--previous-stub",
        metavar="PATH",
        help="also show signature changes from an older stim.pyi (or - for stdin)",
    )
    args = parser.parse_args()
    documented = reference_names(
        (UPSTREAM / "python_api_reference_vDev.md").read_text(encoding="utf-8")
    )
    stubs = signatures((UPSTREAM / "stim.pyi").read_text(encoding="utf-8"))
    if args.previous_stub:
        old = (
            sys.stdin.buffer.read().decode("utf-8")
            if args.previous_stub == "-"
            else Path(args.previous_stub).read_text(encoding="utf-8")
        )
        report_changes(signatures(old), stubs)
    inventory = (ROOT / "docs/api.md").read_text(encoding="utf-8")
    symbols = None
    if not args.upstream_only:
        directory = (
            Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "doc/stim"
        )
        if not (directory / "index.html").is_file():
            parser.error(
                f"Missing {directory}/index.html. Run cargo doc -p stim --no-deps first."
            )
        symbols = rust_symbols(directory)
    failures = list(audit(documented, stubs, inventory, symbols))
    if failures:
        sys.exit("\n".join(failures))
    coverage = " against public rustdoc" if symbols is not None else ""
    print(
        f"Checked {len(documented)} reference entries and {len(stubs) - len(documented)} deprecated aliases{coverage}."
    )


if __name__ == "__main__":
    main()
