"""1.1.4.dev13 (CI review, 13 Dec 2026): quick checks of what a version bump or a moved file breaks - run first in CI
(the "quick" job, about a minute) with the spelling and rename tests, before the full suite."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_viewer_page_carries_the_release_and_installs_with_the_bundles_number(tmp_path):
    from rover_photogrammetry import __version__
    page = (ROOT / "src" / "rover_photogrammetry" / "viewer" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const RPV_VERSION = '([^']*)';", page)
    assert m and m.group(1) == __version__.split(".dev")[0], (m and m.group(1), __version__)
    from rover_photogrammetry.ibr.web import stamp_viewer_version
    p = tmp_path / "index.html"
    p.write_text(page, encoding="utf-8")
    assert stamp_viewer_version(p) and f"const RPV_VERSION = '{__version__}';" in p.read_text(encoding="utf-8")


def test_every_file_the_manifest_includes_is_there():
    missing = []
    for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0] == "include":
            missing += [f for f in parts[1:] if not (ROOT / f).is_file()]
    assert not missing, missing


def test_the_stations_extra_declares_what_its_defaults_use():
    """xatlas is the rover texture layout by default since 1.1.3 (CI got the planar-chart fallback without it), and wasmtime packs the
    viewer's 3D files since 1.2.1: without them an install falls back without a word."""
    t = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r"^stations\s*=\s*\[([^\]]*)\]", t, re.M)
    env = (ROOT / "envs" / "rpp.yml").read_text(encoding="utf-8")
    assert m and all(f'"{p}"' in m.group(1) and f"- {p}\n" in env for p in ("xatlas", "wasmtime"))
