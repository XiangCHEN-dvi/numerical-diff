from pathlib import Path

from scripts.check_versions import check_versions


def test_repository_release_versions_match() -> None:
    expected = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    assert check_versions() == expected


def test_release_tag_must_match() -> None:
    expected = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    assert check_versions(f"v{expected}") == expected
