"""1.2.1 (Christian, 22 Dec 2026, 12:08: "Yes to all three"): when a station's new version fails a check, the last good version
stays public and the new one goes on a review list (rover_photogrammetry.ibr.review)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

LAB, OTHER = "Sol0001", "Sol0002"


def _station(root: Path, label: str, level=90):
    for sub, pre in (("", label), ("with_rover", label + "_rover")):
        d = root / label / sub
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{pre}_360_3DTD.jpg"), np.full((64, 64, 3), level, np.uint8))
        (d / f"{pre}_ods.json").write_text(json.dumps({"station": label}), encoding="utf-8")
    (root / label / "station.json").write_text("{}", encoding="utf-8")
    (root / label / "ods.json").write_text(json.dumps({"software": f"RPP 1.2.{level}"}), encoding="utf-8")


def _gate(monkeypatch, answers, public="pass"):
    """The checks' answers for each station, and for a picture of it that is public (which no test fetches)."""
    from rover_photogrammetry.ibr import gates, review
    monkeypatch.setattr(review, "public_picture", lambda web, entry, timeout=0: np.zeros((4, 8, 3), np.uint8))
    def station(folder, prefix=None, picture=None):
        a = answers[Path(folder).name] if picture is None else public
        g = {"gate": "land", "answer": a}
        if a == gates.FAIL:
            g["why"] = "sky painted on 41 deg2 of land the frames saw: az 130 to 141"
        return {"verdict": a, "gates": [g]}
    monkeypatch.setattr(gates, "station", station)


def _run(monkeypatch, tmp_path, labels, made="2026-12-20T09:00:00", **more):
    """``rpp single-sites --publish-only`` over finished stations, as the runners call it."""
    from rover_photogrammetry.ibr import single_sites as SS, web
    out, w = tmp_path / "stations", tmp_path / "rpv"
    runs = [{"label": x, "out": str(out / x), "work": str(tmp_path), "variants": ["masked"], "commands": []} for x in labels]
    cfg = {"stations": {x: {"title": x} for x in (LAB, OTHER)}}
    for name, v in {"load_config": lambda *a, **k: cfg, "plan": lambda *a, **k: list(runs), "block_busy": lambda *a: False,
                    "block_aligned": lambda *a: True, "waiting_for_align": lambda *a, **k: [], "busy_elsewhere": lambda *a: False,
                    "_remade_at": lambda r: made}.items():
        monkeypatch.setattr(SS, name, v)
    monkeypatch.setattr(web, "traverse_map", lambda: (None, None))
    monkeypatch.setattr(web, "install_viewer", lambda d: True)
    p = argparse.ArgumentParser()
    SS.add_parser(p.add_subparsers())
    a = p.parse_args(["single-sites", *labels, "--root", str(tmp_path), "--out", str(out), "--publish", str(w), "--publish-only",
                      "--publish-width", "32", *more.get("argv", [])])
    assert SS.cmd_single_sites(a) == more.get("rc", 0)
    read = lambda n: ({e["id"]: e for e in json.loads((w / n).read_text(encoding="utf-8"))["panos"]} if (w / n).is_file() else None)   # noqa: E731
    return read("panos.json"), read("review.json"), w


def _pixel(w, entry):
    return int(cv2.imread(str(w / entry["variants"][0]["views"]["standard"]))[0, 0, 0])


def test_a_failed_station_keeps_its_last_good_version(tmp_path, monkeypatch, capsys):
    root = tmp_path / "stations"
    _station(root, LAB)
    _station(root, OTHER)
    _gate(monkeypatch, {LAB: "pass", OTHER: "not checked"})
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB, OTHER])
    assert set(pub) == {LAB, OTHER} and rev == {}                        # "not checked" does not hold a station back ...
    look = json.loads((w / "review.json").read_text())["look"]           # ... but somebody should look at it (1.2.1.dev20)
    assert [(p["id"], p["why"], p["made"]) for p in look] == [(OTHER, "land: not checked", "2026-12-20T09:00:00")]
    was = pub[LAB]
    _station(root, LAB, level=200)                                       # made again, and worse
    _station(root, OTHER, level=150)
    _gate(monkeypatch, {LAB: "fail", OTHER: "pass"})
    capsys.readouterr()
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB, OTHER])
    assert pub[LAB] == was and abs(_pixel(w, pub[LAB]) - 90) < 3         # the public entry and its picture are the old ones
    assert abs(_pixel(w, pub[OTHER]) - 150) < 3
    assert set(rev) == {LAB} and abs(_pixel(w, rev[LAB]) - 200) < 3 and "41 deg2" in rev[LAB]["review"]["why"]
    said = capsys.readouterr().out
    assert f"{LAB}: NOT public" in said and " stays; it passes the checks of its picture" in said and f"review.json#{LAB}" in said
    assert json.loads((w / "review.json").read_text())["look"] == []     # the other one passes now
    _gate(monkeypatch, {LAB: "pass", OTHER: "pass"})                     # mended: public again, off the list
    _station(root, LAB, level=120)
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB])
    assert abs(_pixel(w, pub[LAB]) - 120) < 3 and rev == {}


def test_approved_by_name_and_only_that_version(tmp_path, monkeypatch, capsys):
    from rover_photogrammetry.ibr import review
    root = tmp_path / "stations"
    _station(root, LAB, level=200)
    _gate(monkeypatch, {LAB: "fail"})
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB])
    assert pub is None and set(rev) == {LAB} and "it has no public version" in capsys.readouterr().out
    assert review.main(["list", "--web", str(w)]) == 0 and "1 waiting" in capsys.readouterr().out
    assert review.main(["approve", "Sol0999", "--web", str(w)]) == 1
    assert review.main(["approve", LAB, "--web", str(w)]) == 0
    now = {e["id"]: e for e in json.loads((w / "panos.json").read_text())["panos"]}
    assert "review" not in now[LAB] and "note" not in now[LAB] and abs(_pixel(w, now[LAB]) - 200) < 3
    assert (w / "mars2020_stations.json").is_file() and review.waiting(w) == {}
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB])                     # the same version published again: not held
    assert set(pub) == {LAB} and rev == {} and "goes live by name" in capsys.readouterr().out
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB], made="2099-01-01T00:00:00")          # a later one is asked again
    assert set(rev) == {LAB}


def test_a_hidden_station_that_fails_stays_hidden(tmp_path, monkeypatch):
    root, w = tmp_path / "stations", tmp_path / "rpv"
    _station(root, LAB)
    w.mkdir()
    (w / "panos_hidden.json").write_text(json.dumps({"hidden": [LAB], "hidden_at": {LAB: "2026-12-01T00:00:00"}}))
    _gate(monkeypatch, {LAB: "fail"})
    pub, rev, _ = _run(monkeypatch, tmp_path, [LAB])
    assert pub is None and set(rev) == {LAB} and json.loads((w / "panos_hidden.json").read_text())["hidden"] == [LAB]
    _gate(monkeypatch, {LAB: "pass"})
    pub, rev, _ = _run(monkeypatch, tmp_path, [LAB])
    assert set(pub) == {LAB} and rev == {}


def test_with_the_dataset_the_waiting_version_has_a_commit_of_its_own(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    from test_hf import FakeApi
    from rover_photogrammetry.ibr import hf, web
    root, api, pushed = tmp_path / "stations", FakeApi(), []
    monkeypatch.setattr(hf, "_api", lambda a=None: a or api)
    monkeypatch.setattr(web, "upload", lambda d, labels=(), **k: pushed.append(list(labels)) or {"ok": True, "message": "pushed"})
    _station(root, LAB)
    _station(root, OTHER)
    _gate(monkeypatch, {LAB: "pass", OTHER: "pass"})
    argv = ["--upload", "--no-hf-record"]
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB, OTHER], argv=argv)
    was = pub[LAB]["variants"][0]["views"]["standard"]
    assert "/resolve/c001" in was
    _gate(monkeypatch, {LAB: "fail", OTHER: "pass"})
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB], argv=argv)
    url = rev[LAB]["variants"][0]["views"]["standard"]
    assert pub[LAB]["variants"][0]["views"]["standard"] == was and url != was and "/resolve/c003" in url
    assert pushed[-1] == [LAB] and not hf.refs(rev[LAB])                 # the lists are pushed although nothing went public


def test_a_check_that_breaks_holds_the_station_back(tmp_path, monkeypatch):
    """Until 1.2.1.dev20 it went live, unasked (the audit of 27 Dec 2026).  By name it still can."""
    from rover_photogrammetry.ibr import gates, review
    monkeypatch.setattr(gates, "station", lambda *a, **k: 1 / 0)
    (tmp_path / LAB).mkdir()
    said = []
    live, held = review.sort_out(tmp_path, [(LAB, tmp_path / LAB, "2026-12-28T01:00:00")], say=said.append)
    assert live == [] and held[0][0] == LAB and "the check broke" in held[0][1] and "NOT public" in said[0]
    (tmp_path / review.APPROVED_FILE).write_text(json.dumps({"approved": {LAB: "2026-12-28T02:00:00"}}))
    live, held = review.sort_out(tmp_path, [(LAB, tmp_path / LAB, "2026-12-28T01:00:00")], say=said.append)
    assert live == [LAB] and held == [] and "goes live by name" in said[-1]


def test_lent_land_is_in_the_public_entry(tmp_path, monkeypatch):
    """The audit of 27 Dec 2026: a visitor learned from the image credit alone that another station's picture is in this one."""
    from rover_photogrammetry.ibr import same_place
    root = tmp_path / "stations"
    _station(root, LAB)
    _station(root, OTHER)
    _gate(monkeypatch, {LAB: "pass", OTHER: "pass"})
    lent = [{"from": OTHER, "from_deg": 299.0, "to_deg": 310.6, "deg2": 10.9}]
    monkeypatch.setattr(same_place, "lent_land", lambda d: list(lent) if Path(d).name == LAB else 1 / 0)
    pub, _, _ = _run(monkeypatch, tmp_path, [LAB, OTHER])
    assert pub[LAB]["lent"] == lent and "lent" not in pub[OTHER]           # what breaks there does not stop the other's publishing


def test_the_public_facts_stay_those_of_the_public_version(tmp_path, monkeypatch):
    """The folder of a held station holds the failed version: another station's publish must not write its facts into the
    public entry."""
    root = tmp_path / "stations"
    _station(root, LAB)
    _station(root, OTHER)
    _gate(monkeypatch, {LAB: "pass", OTHER: "pass"})
    pub, _, _ = _run(monkeypatch, tmp_path, [LAB, OTHER])
    was = pub[LAB]
    _station(root, LAB, level=200)
    _gate(monkeypatch, {LAB: "fail", OTHER: "pass"})
    _run(monkeypatch, tmp_path, [LAB])
    pub, _, _ = _run(monkeypatch, tmp_path, [OTHER])
    assert pub[LAB] == was


def test_the_checks_are_asked_about_the_version_that_stays_public(tmp_path, monkeypatch, capsys):
    """The new version fails and waits; the public one can be the worse of the two (Sol0369_Z34, 20 to 27 Dec 2026)."""
    from rover_photogrammetry.ibr import review
    root = tmp_path / "stations"
    _station(root, LAB)
    _gate(monkeypatch, {LAB: "pass"})
    pub, _, w = _run(monkeypatch, tmp_path, [LAB])
    _gate(monkeypatch, {LAB: "fail"}, public="fail")
    pub, rev, w = _run(monkeypatch, tmp_path, [LAB])
    why = rev[LAB]["review"]["why"]
    assert set(pub) == {LAB} and f"the public version of {pub[LAB]['published']} stays; the checks say of it: land: fail (sky painted" in why
    assert "the checks say of it" in capsys.readouterr().out
    monkeypatch.setattr(review, "public_picture", lambda *a, **k: (_ for _ in ()).throw(OSError("no network")))         # not to be had: said, and it waits
    assert review.sort_out(w, [(LAB, root / LAB, None)], say=lambda m: None)[1][0][1].endswith("nobody asked the checks about it (OSError: no network)")


def test_the_public_picture_is_the_left_eye_without_the_rover(tmp_path):
    from rover_photogrammetry.ibr import review
    (tmp_path / "panos").mkdir()
    both = np.vstack([np.full((32, 64, 3), 40, np.uint8), np.full((32, 64, 3), 200, np.uint8)])
    cv2.imwrite(str(tmp_path / "panos" / "a.png"), both)
    e = {"variants": [{"key": "rover", "views": {"standard": "panos/none.png"}}, {"key": "masked", "views": {"standard": "panos/a.png"}}]}
    im = review.public_picture(tmp_path, e)
    assert im.shape == (32, 64, 3) and (im == 40).all()
    with pytest.raises(ValueError):
        review.public_picture(tmp_path, {"variants": e["variants"][:1]})


def test_the_list_to_look_at(tmp_path, capsys):
    from rover_photogrammetry.ibr import review
    review.note_look(tmp_path, {LAB: None})
    assert not (tmp_path / "review.json").exists()                       # nothing ever waited: no file
    review.note_look(tmp_path, {LAB: ("land: pass (look at 6 deg2)", "2026-12-28"), OTHER: ("skyline: not checked", None)})
    review.add(tmp_path, {"id": "Sol0003"}, "land: fail")                # the other list of the same file
    assert set(review.to_look_at(tmp_path)) == {LAB, OTHER} and set(review.waiting(tmp_path)) == {"Sol0003"}
    assert review.main(["list", "--web", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "1 waiting" in said and "2 public ones to look at" in said and f"https://ctate7163.github.io/rpv/#{LAB}" in said
    assert review.main(["seen", LAB, "--web", str(tmp_path)]) == 0 and set(review.to_look_at(tmp_path)) == {OTHER}
    assert review.main(["seen", LAB, "--web", str(tmp_path)]) == 1       # not on it any more
    review.drop(tmp_path, ["Sol0003"])
    assert set(review.to_look_at(tmp_path)) == {OTHER} and review.waiting(tmp_path) == {}
