"""Render the link-preview card and the favicons from their sources with headless Chrome.

    python scripts/render_social_card.py            # all three images
    CHROME=/path/to/chrome python scripts/render_social_card.py

Sources -> outputs (in src/autoqchem_plus/api/static/):
    deploy/social-card/card.html -> autoqchem-social.png  (1200 x 630, link previews)
    static/logo.svg              -> favicon-32.png         (32 x 32, transparent)
    static/logo.svg              -> apple-touch-icon.png   (180 x 180, on night navy)

The PNG sizes are checked by tests/test_frontend_markup.py, which also checks that
the page's og:image tags and the Space's thumbnail agree.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "autoqchem_plus" / "api" / "static"
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def chrome() -> str:
    for c in (os.environ.get("CHROME"), MAC_CHROME, shutil.which("google-chrome"),
              shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and os.path.exists(c):
            return c
    sys.exit("Chrome not found -- set CHROME=/path/to/chrome")


def shoot(html: Path, out: Path, w: int, h: int, transparent: bool = False) -> None:
    cmd = [chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
           "--allow-file-access-from-files", f"--window-size={w},{h}",
           f"--screenshot={out}", html.as_uri()]
    if transparent:
        cmd.insert(2, "--default-background-color=00000000")
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"wrote {out.relative_to(ROOT)} ({w} x {h})")


def icon_page(tmp: Path, name: str, size: int, pad: int, bg: str) -> Path:
    page = tmp / f"{name}.html"
    page.write_text(
        f'<!doctype html><html><body style="margin:0;background:{bg}">'
        f'<img src="{(STATIC / "logo.svg").as_uri()}" width="{size - 2 * pad}" '
        f'height="{size - 2 * pad}" style="display:block;margin:{pad}px"></body></html>')
    return page


def main() -> None:
    shoot(ROOT / "deploy" / "social-card" / "card.html", STATIC / "autoqchem-social.png", 1200, 630)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        shoot(icon_page(tmp, "f32", 32, 0, "transparent"), STATIC / "favicon-32.png", 32, 32,
              transparent=True)
        shoot(icon_page(tmp, "a180", 180, 20, "#0A101E"), STATIC / "apple-touch-icon.png", 180, 180)


if __name__ == "__main__":
    main()
