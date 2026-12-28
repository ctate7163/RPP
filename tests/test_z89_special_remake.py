"""1.1.2 z89: the five made again first in the heavy pass, once for the tag; Hazcam loss counters."""
import json

import rover_photogrammetry.ibr.single_sites as S


def _setup(tmp_path, monkeypatch, labels):
    runs = []
    for lab in labels:
        d = tmp_path / lab
        d.mkdir()
        runs.append({"label": lab, "out": str(d), "work": None, "variants": []})
    for name, val in {"station_moved": None, "mesh_unclean": None, "made_before": None, "pivot_stale": False,
                      "model_wanted": [], "ktx2_wanted": False, "rover_surface_current": True, "stale_models": []}.items():
        monkeypatch.setattr(S, name, lambda *a, v=val, **k: v)
    monkeypatch.setattr(S, "made_since", lambda r, v: True)
    monkeypatch.setattr(S, "post_current", lambda r: True)
    monkeypatch.setattr(S, "_ods_stamps", lambda r: ["masked:1.1.2"])
    monkeypatch.setattr(S, "model_again", lambda *a, **k: {})
    return runs


def _finish(labels):
    _finish.calls.append(list(labels))
    return "ok"


def test_five_remade_first_once(tmp_path, monkeypatch):
    runs = _setup(tmp_path, monkeypatch, ["Sol0001", "Sol2022", "Sol0474"])
    order = []
    sp = {"tag": "t1", "labels": ["Sol0474", "Sol2022"]}
    _finish.calls = []
    S.finishing_pass(runs, "1.1.2", _finish, upload=False, out_root=tmp_path,
                     remaker=lambda r: order.append(r["label"]) or 0, special_remake=sp)
    assert order == ["Sol0474", "Sol2022"]                         # first, in the list's order
    assert _finish.calls[:2] == [["Sol0474"], ["Sol2022"]]          # then finished (published) like the others
    assert json.loads((tmp_path / "Sol0474" / S.REMADE_FILE).read_text())["tag"] == "t1"
    order.clear()
    S.finishing_pass(runs, "1.1.2", _finish, upload=False, out_root=tmp_path,
                     remaker=lambda r: order.append(r["label"]) or 0, special_remake=sp)
    assert order == []                                              # once for the tag
    S.finishing_pass(runs, "1.1.2", _finish, upload=False, out_root=tmp_path,
                     remaker=lambda r: order.append(r["label"]) or 0, special_remake=dict(sp, tag="t2"))
    assert order == ["Sol0474", "Sol2022"]                          # a new tag asks again


def test_failed_remake_not_retried_for_tag(tmp_path, monkeypatch):
    runs = _setup(tmp_path, monkeypatch, ["Sol0474"])
    monkeypatch.setattr(S, "_ods_stamps", lambda r: None)
    tried = []
    sp = {"tag": "t1", "labels": ["Sol0474"]}
    _finish.calls = []
    for _ in range(2):
        S.finishing_pass(runs, "1.1.2", _finish, upload=False, out_root=tmp_path,
                         remaker=lambda r: tried.append(1) or 1, special_remake=sp)
    assert len(tried) == 1


def test_default_lists_the_six_panoramas_only():
    assert S.SPECIAL_REMAKE["labels"][:2] == ["Sol0474", "Sol1454"]           # z113: South Arm Z34 off the list
    assert sorted(S.SPECIAL_REMAKE["labels"]) == ["Sol0052", "Sol0474", "Sol1454", "Sol1965", "Sol2022"]   # z114: OEB Z34 off
    assert S.SPECIAL_REMAKE["steps"] == ["ods"]           # z98: mesh.py unchanged since z90
    assert S.SPECIAL_REMAKE["tag"] == "z112_six"           # z112: the shell fixes, shell version 10


def test_steps_filter_keeps_the_depth_maps(tmp_path, monkeypatch):
    runs = _setup(tmp_path, monkeypatch, ["Sol0474"])
    runs[0]["commands"] = [{"step": s, "variant": "masked", "argv": [s]} for s in ("mesh", "depthmaps", "ods")]
    got = []
    _finish.calls = []
    S.finishing_pass(runs, "1.1.2", _finish, upload=False, out_root=tmp_path,
                     remaker=lambda r: got.append([c["step"] for c in r["commands"]]) or 0,
                     special_remake={"tag": "t", "labels": ["Sol0474"], "steps": ["mesh", "ods"]})
    assert got == [["mesh", "ods"]]
