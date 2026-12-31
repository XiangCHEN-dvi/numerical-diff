"""Run the command-line probe against the shared backend."""

from pathlib import Path
import runpy
from numerical_diff.backends import find_tool

import pytest

PROBE = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                          "scripts" / "probe_language_backends.py"))


def test_python_probe(tmp_path: Path) -> None:
    result = PROBE["probe"](tmp_path, "py")
    assert result["status"] == "passed"
    assert result["assignment_lines"] == [2, 3, 4]


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_native_probe(tmp_path: Path, extension: str) -> None:
    if not find_tool(extension):
        pytest.skip(f"{extension} is unavailable")
    result = PROBE["probe"](tmp_path, extension)
    assert result["status"] == "passed"
    assert result["assignment_lines"] == [3, 4, 5]


def test_trace_verification_rejects_wrong_continuation() -> None:
    with pytest.raises(AssertionError):
        PROBE["verify"]([], [], [])
