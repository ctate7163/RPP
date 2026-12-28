"""1.1.0: a Mastcam-Z station whose full 3D rover was copied from its Navcam station shows that station's rover surface."""
import json
from pathlib import Path

from rover_photogrammetry.ibr.web import rover_source


def _station(root: Path, label: str, copied_from=None, surface=True):
    d = root / label / "with_rover"
    d.mkdir(parents=True)
    rec = {"kind": "rover", "files": []}
    if copied_from:
        rec["copied_from"] = copied_from
    (d / f"{label}_station_mesh_rover.json").write_text(json.dumps(rec), encoding="utf-8")
    if surface:
        (d / f"{label}_rover_rover_surface.glb").write_bytes(b"glTF")
    return d


def test_zcam_station_takes_the_navcam_rover_surface(tmp_path):
    nav = _station(tmp_path, "Sol1965")
    z = _station(tmp_path, "Sol1968_Z34", copied_from="D:\\rover_blocks_f3\\single_sites\\Sol1965\\with_rover\\Sol1965_station_mesh_rover.json")
    assert rover_source(z, tmp_path) == (nav, "Sol1965")


def test_own_rover_without_a_copy_or_without_the_navcam_surface(tmp_path):
    z = _station(tmp_path, "Sol1889_Z34")
    assert rover_source(z, tmp_path) == (z, None)
    _station(tmp_path, "Sol1883", surface=False)
    z2 = _station(tmp_path, "Sol1890_Z34", copied_from="/x/single_sites/Sol1883/with_rover/Sol1883_station_mesh_rover.json")
    assert rover_source(z2, tmp_path) == (z2, None)


def test_viewer_leaves_a_station_with_rover_from_alone():
    html = (Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "!p.map || p.rover_from) return null;" in html
    i = html.index("async function loadBackdrop()")
    assert "const names = views(p, cur.v);" in html[i:i + 400]
