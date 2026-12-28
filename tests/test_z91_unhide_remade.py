"""1.1.2 z91: a station taken down comes back once it is remade; rear Hazcams fill only."""
import json
import os
import re
from pathlib import Path

from rover_photogrammetry.ibr.web import hidden_labels, unhide_remade


def _hidden(tmp_path, at=None):
    f = tmp_path / "panos_hidden.json"
    rec = {"hidden": ["Sol1412_Z34", "Sol1618_Z34"]}
    if at:
        rec["hidden_at"] = at
    f.write_text(json.dumps(rec))
    os.utime(f, (1796500000, 1796500000))                       # the file's time: 2026-12-05 (about 18:00 UTC-8)
    return f


def test_remade_after_hiding_comes_back(tmp_path):
    _hidden(tmp_path)
    back = unhide_remade(tmp_path, {"Sol1412_Z34": "2026-12-07T03:10:00"})
    assert back == ["Sol1412_Z34"] and hidden_labels(tmp_path) == ["Sol1618_Z34"]


def test_remade_before_hiding_stays_down(tmp_path):
    _hidden(tmp_path, at={"Sol1412_Z34": "2026-12-08T00:00:00"})
    assert unhide_remade(tmp_path, {"Sol1412_Z34": "2026-12-07T03:10:00"}) == []
    assert "Sol1412_Z34" in hidden_labels(tmp_path)


def test_no_file_nothing(tmp_path):
    assert unhide_remade(tmp_path, {"Sol1412_Z34": "2026-12-07T03:10:00"}) == []


def test_rear_hazcams_fill_only():
    t = (Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "data" / "single_sites.json").read_text(encoding="utf-8")
    vals = re.findall(r'"--fill-cameras",\s*"([A-Z]+)"', t)
    assert vals and all(v.endswith("R") for v in vals)
    assert '"block_cameras"' not in t or "R" not in json.loads(t).get("block_cameras", "")


def test_a_station_remade_by_a_plain_run_counts_as_remade(tmp_path):
    """1.1.4.dev14 (Christian, 13 Dec 2026: "Why isn't Bell island live on RPV?"): Sol1454 was taken down 9 Dec "until it
    is rebuilt"; the RPV runner remade it 13 Dec without --remake, so no remade.json was written and it stayed down.
    Its panorama steps' own times count now."""
    import json
    from rover_photogrammetry.ibr import single_sites as SS
    out = tmp_path / "Sol1454"
    (out / "with_rover").mkdir(parents=True)
    for d in (out, out / "with_rover"):
        (d / SS.STEP_OUTPUT["ods"]).write_text("x")
        SS.step_record(d, "ods").write_text(json.dumps({"exit": 0, "finished": "2026-12-13T02:11:54", "rpp": "1.1.4.dev11"}))
    run = {"label": "Sol1454", "out": str(out), "variants": ["masked", "rover"]}
    assert SS._remade_at(run) == "2026-12-13T02:11:54"
    web = tmp_path / "web"
    web.mkdir()
    (web / "panos_hidden.json").write_text(json.dumps({"hidden": ["Sol1454"], "hidden_at": {"Sol1454": "2026-12-09T08:50:00"}}))
    assert unhide_remade(web, {"Sol1454": SS._remade_at(run)}) == ["Sol1454"] and hidden_labels(web) == []
    SS.step_record(out, "ods").write_text(json.dumps({"exit": 1, "finished": "2026-12-14T00:00:00"}))
    assert SS._remade_at(run) is None                       # a panorama step that failed is not a remake
