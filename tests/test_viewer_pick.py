"""1.2.1: which version of a station the viewer page opens in Stereo, and what its information says of a lent hilltop.  The page's own
lines, run with node."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "viewer" / "index.html"
NODE = shutil.which("node")


def opened(station, mode, rover_on):
    text = PAGE.read_text(encoding="utf-8")
    cut = text[text.index("const MODE_OF = {"):text.index("function modesOf(p)")]
    cut = re.sub(r"^let (mode|want) = .*$", "", cut, flags=re.M)
    pick = text[text.index("function pick(p, m, wname) {"):text.index("function roverShown() {")]
    js = f"""let cur = {{s: 0, v: 0, w: 0}}, mode = 'stereo', roverOn = {json.dumps(rover_on)};
const variants = p => p.variants, views = () => ['standard'];
{cut}
{pick}
const p = {json.dumps(station)};
pick(p, {json.dumps(mode)}, 'standard');
console.log(p.variants[cur.v].key);"""
    r = subprocess.run([NODE, "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def station(*keys, **more):
    return dict(more, id="x", variants=[{"key": k} for k in keys])


@pytest.mark.skipif(not NODE, reason="no node")
@pytest.mark.parametrize("st, mode, rover_on, want", [
    (station("masked", "rover", "rover3d", "scape3d", rover_from="Sol0362"), "stereo", True, "rover3d"),   # Mastcam-Z
    (station("masked", "rover", "rover3d", "scape3d", rover_from="Sol0362"), "stereo", False, "masked"),
    (station("masked", "rover", "rover3d", "scape3d", rover_from="Sol0362"), "full", True, "scape3d"),
    (station("masked", "rover", rover_from="Sol0362"), "stereo", True, "rover"),                           # no surface made
    (station("masked", "rover", "rover3d", "scape3d"), "stereo", True, "rover"),                           # Navcam: as before
    (station("masked", "rover3d"), "stereo", True, "rover3d"),
])
def test_the_version_that_opens(st, mode, rover_on, want):
    assert opened(st, mode, rover_on) == want


@pytest.mark.skipif(not NODE, reason="no node")
def test_the_information_names_a_lent_hilltop():
    text = PAGE.read_text(encoding="utf-8")
    cut = text[text.index("function lentWords(p) {"):text.index("function drawInfo() {")]
    one = {"lent": [{"from": "Sol0789_Z34", "from_deg": 299.0, "to_deg": 310.6, "deg2": 10.9}]}
    two = {"lent": one["lent"] + [{"from": "Sol0789_Z34", "from_deg": 12.6, "to_deg": 17.0, "deg2": 3.2}, {"from": "Sol0784", "from_deg": 1, "to_deg": 2, "deg2": 1}]}
    r = subprocess.run([NODE, "-e", f"{cut}\nfor (const p of {json.dumps([{}, one, two])}) console.log(lentWords(p));"], capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:3] == [
        "", "Hilltop at azimuth 299\u2013311\u00b0 from the Mastcam-Z images of sol 789",
        "Hilltop at azimuth 299\u2013311\u00b0, 13\u201317\u00b0 from the Mastcam-Z images of sol 789; Hilltop at azimuth 1\u20132\u00b0 from the Navcam images of sol 784"]
    assert "const lent = lentWords(p);" in text[text.index("function drawInfo() {"):]
