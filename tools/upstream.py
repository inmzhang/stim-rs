"""Verify the checked-out Stim release, or prepare a reviewed version update."""

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "stim-cxx/vendor/stim"
PIN = ROOT / "stim-cxx/upstream.toml"
STUB = "doc/stim.pyi"
DOC = "doc/python_api_reference_vDev.md"
RELEASE = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")


def git(*args):
    if not (VENDOR / ".git").exists():
        sys.exit("Missing Stim submodule. Run git submodule update --init --recursive")
    return subprocess.check_output(["git", *args], cwd=VENDOR, encoding="utf-8").strip()


def newest_tag(refs):
    versions = []
    for line in refs.splitlines():
        _, ref = line.split()
        match = RELEASE.fullmatch(ref.removeprefix("refs/tags/"))
        if match:
            versions.append(tuple(map(int, match.groups())))
    if not versions:
        raise ValueError("no stable Stim release tags found")
    return "v" + ".".join(map(str, max(versions)))


def metadata(version, commit, read):
    if not RELEASE.fullmatch(f"v{version}") or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid Stim version or commit")
    declared = re.search(
        rb"""^__version__\s*=\s*['"]([^'"]+)['"]""", read("setup.py"), re.MULTILINE
    )
    if not declared or declared[1].decode() != version:
        raise ValueError("Stim's own version does not match the requested release")

    def fingerprint(path):
        return hashlib.sha256(read(path).replace(b"\r\n", b"\n")).hexdigest()

    return {
        "version": version,
        "commit": commit,
        "doc_sha256": fingerprint(DOC),
        "stub_sha256": fingerprint(STUB),
    }


def check(pin):
    if git("status", "--porcelain"):
        sys.exit("The Stim submodule has local changes. Preserve them before updating.")
    actual = metadata(
        pin["version"],
        git("rev-parse", "HEAD"),
        lambda path: (VENDOR / path).read_bytes(),
    )
    if actual != pin:
        sys.exit(f"Stim source or API fingerprint differs from {PIN.relative_to(ROOT)}")
    sources = (
        (VENDOR / "file_lists/source_files_no_main")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    if not sources or len(sources) != len(set(sources)):
        sys.exit("Empty or duplicate entries in the native source list")
    for source in sources:
        if (
            not re.fullmatch(r"src/(?:[\w-]+/)*[\w-]+\.cc", source)
            or not (VENDOR / source).is_file()
        ):
            sys.exit(f"Invalid native source entry {source!r}")
    print(f"Stim v{pin['version']} at {pin['commit']} ({len(sources)} native sources)")


def update(tag, pin):
    if not RELEASE.fullmatch(tag):
        sys.exit("Use a stable release tag such as v1.16.0")
    git("fetch", "--no-tags", "origin", f"refs/tags/{tag}")
    commit = git("rev-parse", "FETCH_HEAD^{commit}")
    if pin["version"] == tag[1:] and pin["commit"] != commit:
        sys.exit(f"Tag {tag} moved. Inspect it before changing the pinned commit.")
    new = metadata(
        tag[1:],
        commit,
        lambda path: subprocess.check_output(
            ["git", "show", f"{commit}:{path}"], cwd=VENDOR
        ),
    )
    old_stub = (VENDOR / STUB).read_bytes().replace(b"\r\n", b"\n")
    if new != pin:
        git("checkout", "--detach", commit)
        pin_text = "".join(f'{key} = "{value}"\n' for key, value in new.items())
        PIN.write_text(pin_text, encoding="utf-8", newline="\n")
        check(new)
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "tools/check_api.py",
            "--upstream-only",
            "--previous-stub",
            "-",
        ],
        input=old_stub,
        check=False,
    )
    if result.returncode:
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("version")
    commands.add_parser("latest")
    commands.add_parser("update").add_argument("tag")
    args = parser.parse_args()
    pin = tomllib.loads(PIN.read_text(encoding="utf-8"))
    if args.command == "version":
        print(pin["version"])
    elif args.command == "latest":
        print(newest_tag(git("ls-remote", "--tags", "--refs", "origin", "v*")))
    else:
        check(pin)
        if args.command == "update":
            update(args.tag, pin)


if __name__ == "__main__":
    main()
