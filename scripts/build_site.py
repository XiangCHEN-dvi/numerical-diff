"""Synchronize the static pages while preserving their page-specific content."""

import argparse
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import posixpath
import re
from shutil import copyfileobj
from string import Template
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class PageInfo(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.order = None
        self.title = ""
        self.in_title = False
        self.description = ""
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            if attributes.get("name") == "nav-order":
                self.order = int(attributes["content"])
            if attributes.get("name") == "description":
                self.description = attributes["content"]

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title += data


class _Links(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.ids = set()
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src") and value:
                self.links.append(value)
            elif key == "id":
                self.ids.add(value)


def validate_site_links(directory):
    """Check local links against the exact, case-sensitive upload tree."""
    files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    for required in ("index.html", ".nojekyll"):
        if required not in files:
            raise ValueError(f"Incomplete release, missing {required}")
    parsed = {name: _Links((directory / name).read_text(encoding="utf-8"))
              for name in sorted(files) if name.endswith(".html")}
    for page, info in parsed.items():
        for url in info.links:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            path = unquote(parts.path)
            if path.endswith("/") or posixpath.basename(path) in {".", ".."}:
                path = posixpath.join(path, "index.html")
            target = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
            if target not in files:
                raise ValueError(f"Incomplete release, missing {target} linked from {page}")
            if parts.fragment and target in parsed and unquote(parts.fragment) not in parsed[target].ids:
                raise ValueError(f"Incomplete release, missing {target}#{parts.fragment} linked from {page}")


def stage_site(docs, output):
    """Stage a checkout or validated ZIP tree, then check only the staged files."""
    if isinstance(docs, Path) and output.resolve().is_relative_to(docs.resolve()):
        raise ValueError("Choose a Pages output directory outside docs")
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink() or any(output.iterdir()):
        raise ValueError(f"Pages output must be an empty directory: {output}")

    def copy_entries(source, destination, *, assets=False):
        for entry in source.iterdir():
            name = entry.name
            if name.startswith(".") and (assets or name != ".nojekyll"):
                continue
            if not assets and name not in {"assets", ".nojekyll"} and not name.endswith(".html"):
                continue
            if isinstance(entry, Path) and entry.is_symlink():
                raise ValueError(f"Unexpected symbolic link in Pages source: {entry}")
            target = destination / name
            if entry.is_dir():
                if assets or name == "assets":
                    target.mkdir()
                    copy_entries(entry, target, assets=True)
            elif assets or name != "assets":
                with entry.open("rb") as src, target.open("xb") as dst:
                    copyfileobj(src, dst)

    copy_entries(docs, output)
    validate_site_links(output)


def check_site(docs):
    with TemporaryDirectory(prefix="numerical-diff-pages-") as tmp:
        stage_site(docs, Path(tmp))


def build(*, check=False, output=None):
    layout = Template((ROOT / "scripts/site-layout.html").read_text(encoding="utf-8"))
    support = (ROOT / "scripts/language-support.html").read_text(encoding="utf-8").strip()
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    pages = {}
    for path in sorted(DOCS.glob("*.html")):
        html = path.read_text(encoding="utf-8")
        info = PageInfo(html)
        if info.order is None or not info.title.strip() or not info.description:
            raise ValueError(f"{path.name} needs nav-order, title and description")
        pages[path.name] = (html, info)
    if not pages or len({info.order for _, info in pages.values()}) != len(pages):
        raise ValueError("Expected pages with unique nav-order values")
    navigation = sorted(pages, key=lambda name: pages[name][1].order)
    stale = []
    for name, (html, info) in pages.items():
        tabs = []
        for target in navigation:
            label = escape(pages[target][1].title.strip().removesuffix(" — numerical-diff"))
            active = ' aria-current="page"' if target == name else ""
            tabs.append(f'        <a href="./{target}"{active}>{label}</a>')
        main = re.search(r"<main\b.*?</main>", html, re.S)[0]
        if name in {"python-cli.html", "vscode-extension.html"}:
            main, count = re.subn(r"<!-- language-support -->.*?<!-- /language-support -->",
                                  lambda _: f"<!-- language-support -->{support}<!-- /language-support -->",
                                  main, flags=re.S)
            if count != 1:
                raise ValueError(f"Expected one language support block in {name}")
        headings = re.findall(r'<section id="([^"]+)">\s*<p class="section-kicker">([^<]+)</p>', main)
        if headings:
            links = "".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in headings)
            main, count = re.subn(r'<aside class="article-nav">.*?</aside>',
                                  lambda _: f'<aside class="article-nav"><strong>On this page</strong>{links}</aside>',
                                  main, flags=re.S)
            if count != 1:
                raise ValueError(f"Expected one navigation sidebar in {name}")
        rendered = layout.substitute(
            title=f"<title>{escape(info.title.strip())}</title>",
            order=info.order,
            description=f'<meta name="description" content="{escape(info.description)}">',
            version=version, tabs="\n".join(tabs), main=main,
        )
        if html != rendered:
            stale.append(name)
            if not check:
                (DOCS / name).write_text(rendered, encoding="utf-8")
    if check and stale:
        raise SystemExit(f"Run python scripts/build_site.py to update {', '.join(stale)}")
    if output is None:
        check_site(DOCS)
    else:
        stage_site(DOCS, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, help="Stage and validate Pages in a new or empty directory")
    args = parser.parse_args()
    build(check=args.check, output=args.output)
