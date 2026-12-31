from pathlib import Path
import re

import pytest

from scripts.build_site import build, stage_site, validate_site_links


def test_static_site_is_current_and_links_resolve(tmp_path):
    site = tmp_path / "_site"
    build(check=True, output=site)
    assert {p.name for p in site.iterdir()} == {
        ".nojekyll", "assets", "index.html", "contributing.html",
        "python-cli.html", "vscode-extension.html",
    }
    for page in site.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        assert html.count('aria-current="page"') == 1
        assert f'href="./{page.name}" aria-current="page"' in html
        assert "reports/" not in html
    (site / "assets/site.css").unlink()
    with pytest.raises(ValueError, match="assets/site.css"):
        validate_site_links(site)


def test_shared_link_checker_handles_anchors_and_relative_paths(tmp_path):
    (tmp_path / ".nojekyll").touch()
    (tmp_path / "index.html").write_text("<a href='./sub/../guide.html?x=1#part'>guide</a>")
    guide = tmp_path / "guide.html"
    guide.write_text("<section id='part'></section>")
    validate_site_links(tmp_path)
    guide.write_text("<section id='elsewhere'></section>")
    with pytest.raises(ValueError, match="guide.html#part"):
        validate_site_links(tmp_path)


@pytest.mark.parametrize("link", ["reference/cli.md", "design/plan.md", "private/page.html"])
def test_unpublished_file_cannot_satisfy_link(tmp_path, link):
    docs, output = tmp_path / "docs", tmp_path / "_site"
    (docs / link).parent.mkdir(parents=True)
    (docs / link).touch()
    (docs / ".nojekyll").touch()
    (docs / "index.html").write_text(f'<a href="{link}">source only</a>')
    with pytest.raises(ValueError, match="Incomplete release, missing"):
        stage_site(docs, output)
    assert not (output / link).exists()


def test_staging_rejects_stale_output(tmp_path):
    site = tmp_path / "_site"
    site.mkdir()
    stale = site / "stale.html"
    stale.touch()
    with pytest.raises(ValueError, match="empty directory"):
        stage_site(tmp_path / "docs", site)
    assert stale.exists()


def test_repository_map_lists_each_engine_module_once():
    root = Path(__file__).resolve().parents[1]
    page = (root / "docs/contributing.html").read_text(encoding="utf-8")
    tree = page.split('class="repo-tree"', 1)[1].split("</section>", 1)[0]
    for module in (root / "numerical_diff").glob("*.py"):
        if module.name != "__init__.py":
            assert tree.count("── " + module.name + "</code>") == 1, module


def test_repository_markdown_links_resolve():
    root = Path(__file__).resolve().parents[1]
    for page in [*root.glob("*.md"), *(root / "docs").rglob("*.md"),
                 root / "benchmarks/README.md", root / "vscode-extension/README.md"]:
        for url in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            path = url.split("#", 1)[0]
            if path and "://" not in path:
                assert (page.parent / path).exists(), (page, url)
