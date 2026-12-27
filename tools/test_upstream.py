import unittest
from pathlib import Path
from unittest.mock import patch

from tools.upstream import DOC, STUB, git, metadata, newest_tag, update


class ReleaseTests(unittest.TestCase):
    def test_missing_submodule_never_uses_the_parent_repository(self):
        with (
            patch("tools.upstream.VENDOR", Path("stim-cxx/src")),
            self.assertRaisesRegex(SystemExit, "Missing Stim submodule"),
        ):
            git("rev-parse", "HEAD")

    def test_update_propagates_api_drift_exit_status(self):
        pin = {"version": "1.16.0", "commit": "a" * 40}
        with (
            patch("tools.upstream.git", return_value=pin["commit"]),
            patch("tools.upstream.metadata", return_value=pin),
            patch.object(Path, "read_bytes", return_value=b"old\r\nstub"),
            patch("tools.upstream.subprocess.run") as run,
            self.assertRaises(SystemExit) as error,
        ):
            run.return_value.returncode = 2
            update("v1.16.0", pin)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(run.call_args.kwargs["input"], b"old\nstub")
        self.assertFalse(run.call_args.kwargs["check"])

    def test_release_selection(self):
        refs = ["v1.9.0", "v1.10.0", "v1.11.0-rc1", "vDev", "v3", "v1.10.0^{}"]
        self.assertEqual(
            newest_tag("\n".join(f"abc refs/tags/{tag}" for tag in refs)), "v1.10.0"
        )
        with self.assertRaises(ValueError):
            newest_tag("abc refs/tags/vDev")

    def test_commit_version_and_both_fingerprints(self):
        files = {
            "setup.py": b"__version__ = '1.16.0'",
            DOC: b"reference\n",
            STUB: b"stub\n",
        }
        pin = metadata("1.16.0", "f" * 40, files.get)
        self.assertNotEqual(pin["doc_sha256"], pin["stub_sha256"])
        windows = {k: v.replace(b"\n", b"\r\n") for k, v in files.items()}
        self.assertEqual(pin, metadata("1.16.0", "f" * 40, windows.get))
        for version, commit in [("1.16.0", "HEAD"), ("2.0.0", "f" * 40)]:
            with self.assertRaises(ValueError):
                metadata(version, commit, files.get)
