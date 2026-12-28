"""1.1.5.dev24 (Christian, 15 Dec 2026): mars2020_stations.json - written at every publish beside panos.json, with
each station's waypoint, block and product versions, indented, without the old version key (rover_photogrammetry.ondisk.VERSION_KEY)."""
import json

import numpy as np


def _station(root, label, site, drive, block="mars2020_sol_0461_rockytop"):
    import cv2
    d = root / label
    d.mkdir(parents=True)
    cv2.imwrite(str(d / f"{label}_360_3DTD.jpg"), np.zeros((64, 64, 3), np.uint8))
    (d / "station.json").write_text(json.dumps({"key": f"S{site:03d}D{drive:04d}", "site": site, "drive": drive}))
    (d / "step_mesh.json").write_text(json.dumps({"rpp": "1.1.5.dev24", "finished": "2026-12-16T10:00:00",
                                                  "code": "abc", "argv": ["rpp", f"D:\\rover_blocks\\{block}\\colmap"]}))
    return d


def test_publish_writes_the_stations_file(tmp_path):
    from rover_photogrammetry.ibr import stations_file as SF
    from rover_photogrammetry.ibr import web
    r, w = tmp_path / "out", tmp_path / "web"
    _station(r, "Sol0461", 26, 630)                 # Rockytop: an exact waypoint of the packaged table
    _station(r, "Sol9999", 999, 1, block="nothing")  # no waypoint, no block
    w.mkdir()
    doc = web.publish(r, w, width=64)
    st = json.loads((w / SF.STATIONS_FILE).read_text(encoding="utf-8"))
    old = json.loads((w / "panos.json").read_text(encoding="utf-8"))
    assert [p["id"] for p in st["panos"]] == [p["id"] for p in old["panos"]] == [p["id"] for p in doc["panos"]]
    e = next(p for p in st["panos"] if p["id"] == "Sol0461")
    assert e["station"] == {"key": "S026D0630", "site": 26, "drive": 630}
    assert e["waypoint"]["match"] == "exact" and e["waypoint"]["site"] == 26 and "lon" in e["waypoint"]
    assert e["block"]["name"] == "mars2020_sol_0461_rockytop"
    assert e["products"]["steps"]["mesh"]["rpp_version"] == "1.1.5.dev24" and e["products"]["rpp_version"]
    from rover_photogrammetry.ondisk import VERSION_KEY
    assert "missing" not in e and VERSION_KEY not in e and VERSION_KEY in next(p for p in old["panos"] if p["id"] == "Sol0461")
    bad = next(p for p in st["panos"] if p["id"] == "Sol9999")
    assert bad["missing"] == ["waypoint", "block"]
    text = (w / SF.STATIONS_FILE).read_text(encoding="utf-8")
    assert text.count("\n") > 50 and st["stations_file"]["name"] == SF.STATIONS_FILE


def test_every_writer_keeps_the_two_lists_the_same(tmp_path):
    from rover_photogrammetry.ibr import stations_file as SF
    from rover_photogrammetry.ibr.single_sites import unpublish
    (tmp_path / "panos.json").write_text(json.dumps({"panos": [{"id": "Sol0001", "rpp": "1.0"}, {"id": "Sol0002"}]}))
    unpublish(tmp_path, ["Sol0001"])
    a = json.loads((tmp_path / "panos.json").read_text())
    b = json.loads((tmp_path / SF.STATIONS_FILE).read_text())
    assert [p["id"] for p in a["panos"]] == [p["id"] for p in b["panos"]] == ["Sol0002"]


def test_short_lists_stay_on_one_line():
    from rover_photogrammetry.ibr.stations_file import dumps
    t = dumps({"map": [1.5, -2.0], "panos": [{"id": "x", "sols": [1, 2, 3]}]})
    assert '"map": [1.5, -2.0]' in t and '"sols": [1, 2, 3]' in t and json.loads(t)["panos"][0]["id"] == "x"


def test_the_page_reads_the_stations_file_first():
    from pathlib import Path
    import rover_photogrammetry.ibr.web as web
    page = (Path(web.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "'mars2020_stations.json'" in page and "new URL('panos.json', location.href)" in page
