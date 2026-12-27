import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.check_api import (
    audit,
    audit_wheel,
    mappings,
    reference_names,
    rust_symbols,
    signatures,
)


class ApiTests(unittest.TestCase):
    def test_wheel_and_stub_drift_in_both_directions(self):
        wheel = SimpleNamespace(Gate=type("Gate", (), {"op": None}), _internal=None)
        stubs = signatures(
            "class Gate:\n    def __init__(self): ...\n    def old(self): ..."
        )
        self.assertEqual(
            list(audit_wheel(wheel, stubs)),
            ["Missing from stubs: stim.Gate.op", "Missing from wheel: stim.Gate.old"],
        )

    def test_stub_signatures_capture_overloads_and_ignore_prose(self):
        stub = """
class Gate:
    @overload
    def op(self, n: int = 1) -> bool: ...
    @overload
    def op(self, n: str) -> bool: "Docstring."
"""
        api = signatures(stub)
        self.assertEqual(len(api["Gate.op"]), 2)
        self.assertEqual(api, signatures(stub.replace("Docstring.", "Updated.")))
        self.assertNotEqual(api, signatures(stub.replace("= 1", "= 2")))
        self.assertNotEqual(api, signatures(stub.replace("bool", "int")))

    def test_drift_and_missing_exports(self):
        documented = reference_names(
            "- [`stim.Gate`](#stim.Gate)\n    - [`stim.Gate.op`](#stim.Gate.op)"
        )
        stubs = signatures("class Gate:\n    def op(self): ...\n    def old(self): ...")
        inventory = """| `Gate` | `Gate` |
| `Gate.op` | `Gate::r#do`, `impl Mul<u64> for Gate` |
## Deprecated aliases
| `Gate.old` | `Gate::r#do` |
## Rust-only utilities
- `noise::Model::apply`
"""
        with tempfile.TemporaryDirectory() as folder:
            docs = Path(folder)
            (docs / "index.html").write_text(
                '<a class="struct" href="struct.Gate.html">Gate</a>'
                '<a href="struct.Stale.html">Stale link</a>'
                '<a class="mod" href="noise/index.html">noise</a>'
            )
            (docs / "noise").mkdir()
            (docs / "noise/index.html").write_text(
                '<a class="trait" href="trait.Model.html">Model</a>'
            )
            (docs / "noise/trait.Model.html").write_text('<a id="tymethod.apply"></a>')
            (docs / "struct.Gate.html").write_text(
                '<a id="method.do"></a><a id="impl-Mul%3Cu64%3E-for-Gate"></a>'
            )
            (docs / "struct.Stale.html").write_text('<a id="method.do"></a>')
            symbols = rust_symbols(docs)
        self.assertNotIn("Stale::do", symbols)
        self.assertEqual(list(audit(documented, stubs, inventory, symbols)), [])
        failures = list(
            audit(documented | {"added"}, {"Gate": []}, inventory, {"Gate"})
        )
        self.assertIn("Unmapped reference entry: stim.added", failures)
        self.assertIn("Missing from stubs: stim.Gate.op", failures)
        self.assertIn(
            "Missing public Rust binding for stim.Gate.op: Gate::r#do", failures
        )
        self.assertIn("Missing Rust-only binding: noise::Model::apply", failures)
        with self.assertRaises(ValueError):
            mappings(inventory + inventory)
