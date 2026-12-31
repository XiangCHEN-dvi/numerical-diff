"""Temporary source fixtures shared by CLI, service and engine tests."""

from pathlib import Path

import pytest


@pytest.fixture
def write_module():
    def write(path: Path, body: str) -> str:
        path.write_text(body, encoding="utf-8")
        return str(path)

    return write
