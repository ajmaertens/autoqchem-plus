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
