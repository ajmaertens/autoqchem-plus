"""Structural guards on the single-file React frontend.

The app is authored as htm templates inside `react_app.html`, so there is no
build step and no compiler to catch a malformed template. An unbalanced tag does
not fail loudly: htm hands React a shape it cannot render, React throws
"Objects are not valid as a React child" (minified error #31) and unmounts the
WHOLE app -- the page just goes blank. That is invisible until someone reaches
the one view that renders the broken branch, which is how a missing </div> in
the cluster card shipped: the Compute page was blank for any user who had a
cluster profile, while every other page looked fine.
"""
import re
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "src" / "autoqchem_plus" / "api" / "react_app.html"

# tags the frontend never self-closes; if opens != closes a template is malformed
PAIRED = ["div", "section", "span", "button", "table", "thead", "tbody", "tr", "td", "th", "nav"]


def _without_comments(src: str) -> str:
    """Drop /* block */ and // line comments -- they discuss tags in prose
    ("nav was <div onClick>"), which would otherwise count as real markup."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"^\s*//.*$", "", src, flags=re.M)


@pytest.mark.parametrize("tag", PAIRED)
def test_frontend_tags_are_balanced(tag):
    src = _without_comments(APP.read_text())
    opens = len(re.findall(rf"<{tag}\b", src))
    closes = len(re.findall(rf"</{tag}>", src))
    assert opens == closes, (
        f"<{tag}> is unbalanced in react_app.html: {opens} opened, {closes} closed. "
        "An unbalanced tag makes React unmount the entire app (minified error #31), "
        "so the affected page renders blank."
    )


def test_no_stray_close_before_open():
    """Depth must never go negative -- that means a </div> with no opener."""
    src = _without_comments(APP.read_text())
    depth = 0
    for i, line in enumerate(src.split("\n"), 1):
        depth += len(re.findall(r"<div\b", line)) - len(re.findall(r"</div>", line))
        assert depth >= 0, f"stray </div> at react_app.html:{i}"
    assert depth == 0, f"react_app.html ends with {depth} unclosed <div>"


def _inline_script(src: str) -> str:
    """The app's inline <script> body (the last, largest one)."""
    lines = src.split("\n")
    start = max(i for i, l in enumerate(lines) if l.strip() == "<script>")
    end = next(i for i, l in enumerate(lines) if i > start and l.strip() == "</script>")
    return "\n".join(lines[start + 1:end])


def test_frontend_script_parses():
    """Parse the inline script with a real JS engine.

    Tag balance cannot see an unterminated template literal: dropping the closing
    backtick of an htm`` block is a SyntaxError that kills the ENTIRE script, so
    the page renders blank with nothing in the DOM to inspect. That is a different
    failure from an unbalanced tag and needs a real parser to catch.
    """
    import shutil
    import subprocess
    import tempfile

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available to parse the frontend script")
    body = _inline_script(APP.read_text())
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(body)
        path = fh.name
    proc = subprocess.run([node, "--check", path], capture_output=True, text=True)
    assert proc.returncode == 0, f"react_app.html inline script does not parse:\n{proc.stderr}"


def test_social_preview_matches_space_thumbnail():
    """Both shared URLs should point at the same tracked PNG, even when the Space sleeps."""
    import struct

    root = APP.parents[3]
    readme = (root / "deploy/huggingface-space/README.md").read_text()
    thumbnail = re.search(r"^thumbnail: (https://\S+)$", readme.split("---")[1], re.M)
    assert thumbnail
    url = thumbnail.group(1)
    html = APP.read_text()
    assert f'<meta property="og:image" content="{url}">' in html
    image = root / url.split("/resolve/main/")[1]
    assert image.parent == APP.parent / "static"
    with image.open("rb") as f:
        header = f.read(24)
    assert header.startswith(b"\x89PNG\r\n\x1a\n")
    for key, size in zip(("width", "height"), struct.unpack(">II", header[16:24])):
        assert f'<meta property="og:image:{key}" content="{size}">' in html


def test_icons_the_page_links_exist_and_favicon_ico_is_served():
    """Every icon the page links to ships in static/, and /favicon.ico (asked for
    by pages without an icon link, like /guide and /docs) answers with one."""
    from fastapi.testclient import TestClient

    from autoqchem_plus.api.app import create_app
    from autoqchem_plus.api.services import Services

    html = APP.read_text()
    hrefs = re.findall(r'<link rel="(?:icon|apple-touch-icon)" href="/static/([^"]+)"', html)
    assert {"logo.svg", "favicon-32.png", "apple-touch-icon.png"} <= set(hrefs)
    for name in hrefs:
        assert (APP.parent / "static" / name).is_file(), name
    r = TestClient(create_app(Services())).get("/favicon.ico")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    # served with its real type, not application/octet-stream
    r = TestClient(create_app(Services())).get("/static/benzoic-acid.webp")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"


def test_phone_layout_column_cannot_outgrow_the_screen():
    """Below 900px the shell is one column. A bare `1fr` grows to its widest
    child -- the scrolling nav strip -- so every page scrolled sideways on a
    phone and the header was cut off. It must be minmax(0,1fr)."""
    css = APP.read_text()
    narrow = css[css.index("@media(max-width:900px){\n"):]
    rule = re.search(r"\.app\{grid-template-columns:([^}]+)\}", narrow)
    assert rule and rule.group(1).replace(" ", "") == "minmax(0,1fr)"
