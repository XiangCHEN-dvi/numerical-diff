#!/usr/bin/env python3
"""Verify that every published surface uses the repository release version."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\Z")


def _match(root, path: str, pattern: str, *, flags: int = 0) -> str:
    text = (root / path).read_text(encoding="utf-8")
    found = re.search(pattern, text, flags)
    if found is None:
        raise ValueError(f"could not find version in {path}")
    return found.group(1)


def collected_versions(root=ROOT) -> dict[str, str]:
    benchmark = json.loads((root / "benchmarks/manifest.json").read_text(encoding="utf-8"))
    extension = json.loads((root / "vscode-extension/package.json").read_text(encoding="utf-8"))
    extension_lock = json.loads((root / "vscode-extension/package-lock.json").read_text(encoding="utf-8"))
    versions = {
        "VERSION": (root / "VERSION").read_text(encoding="utf-8").strip(),
        "pyproject.toml": _match(
            root, "pyproject.toml", r'^version\s*=\s*"([^"]+)"', flags=re.MULTILINE,
        ),
        "numerical_diff/__init__.py": _match(
            root, "numerical_diff/__init__.py", r'^__version__\s*=\s*"([^"]+)"',
            flags=re.MULTILINE,
        ),
        "benchmarks/manifest.json": str(benchmark["release"]),
        "benchmarks/README.md": _match(
            root, "benchmarks/README.md", r"^Release ([0-9]+\.[0-9]+\.[0-9]+)\b",
            flags=re.MULTILINE,
        ),
        "vscode-extension/package.json": str(extension["version"]),
        "vscode-extension/package-lock.json": str(extension_lock["version"]),
        "vscode-extension/package-lock.json packages['']": str(
            extension_lock["packages"][""]["version"]
        ),
        "uv.lock": _match(
            root, "uv.lock",
            r'\[\[package\]\]\s*\nname = "numerical-diff"\s*\nversion = "([^"]+)"',
        ),
    }
    for page in (root / "docs").iterdir():
        if not page.name.endswith(".html"):
            continue
        badges = re.findall(r'class="version-badge">v([^<]+)<', page.read_text(encoding="utf-8"))
        if len(badges) != 1:
            raise ValueError(f"expected one version badge in docs/{page.name}")
        versions[f"docs/{page.name}"] = badges[0]
    return versions


def check_versions(tag: str | None = None, *, root=ROOT) -> str:
    versions = collected_versions(root)
    expected = versions["VERSION"]
    if SEMVER.fullmatch(expected) is None:
        raise ValueError(f"VERSION must be major.minor.patch, got {expected!r}")
    mismatches = {name: value for name, value in versions.items() if value != expected}
    if tag is not None and tag != f"v{expected}":
        mismatches["release tag"] = tag
    if mismatches:
        details = "\n".join(f"  {name}: {value}" for name, value in mismatches.items())
        raise ValueError(f"expected every release version to be {expected}:\n{details}")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Also require this tag (vX.Y.Z) to match VERSION")
    args = parser.parse_args()
    try:
        version = check_versions(args.tag)
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"version check failed: {exc}", file=sys.stderr)
        return 1
    print(f"all release versions match {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
