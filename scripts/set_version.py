#!/usr/bin/env python3
"""Set every repository release version, then verify the result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from build_site import build
from check_versions import ROOT, SEMVER, check_versions


def _replace(path: Path, pattern: str, replacement: str, *, count: int = 1) -> None:
    original = path.read_text(encoding="utf-8")
    updated, replacements = re.subn(
        pattern, replacement, original, count=count, flags=re.MULTILINE,
    )
    if replacements != count:
        raise ValueError(f"expected {count} version occurrence(s) in {path.relative_to(ROOT)}")
    path.write_text(updated, encoding="utf-8")


def set_version(version: str) -> None:
    if SEMVER.fullmatch(version) is None:
        raise ValueError("version must use major.minor.patch, for example 0.0.2")
    (ROOT / "VERSION").write_text(version + "\n", encoding="utf-8")
    _replace(ROOT / "pyproject.toml", r'^version\s*=\s*"[^"]+"', f'version = "{version}"')
    _replace(
        ROOT / "numerical_diff/__init__.py",
        r'^__version__\s*=\s*"[^"]+"', f'__version__ = "{version}"',
    )
    _replace(
        ROOT / "benchmarks/README.md",
        r"^Release [0-9]+\.[0-9]+\.[0-9]+\b", f"Release {version}",
    )

    benchmark_path = ROOT / "benchmarks/manifest.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    benchmark["release"] = version
    benchmark_path.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")

    for relative in ("vscode-extension/package.json", "vscode-extension/package-lock.json"):
        path = ROOT / relative
        data = json.loads(path.read_text(encoding="utf-8"))
        data["version"] = version
        if relative.endswith("package-lock.json"):
            data["packages"][""]["version"] = version
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    _replace(
        ROOT / "uv.lock",
        r'(\[\[package\]\]\s*\nname = "numerical-diff"\s*\nversion = ")[^"]+("\s*)',
        rf"\g<1>{version}\g<2>",
    )
    build()
    check_versions()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="New major.minor.patch version")
    args = parser.parse_args()
    set_version(args.version)
    print(f"set all release versions to {args.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
