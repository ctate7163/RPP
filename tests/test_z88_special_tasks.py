"""1.1.2 z88: one-off tasks at the start of the finishing (heavy) pass."""
import json

import rover_photogrammetry.ibr.single_sites as S


def _tasks(tmp_path):
    return [{"name": "pub", "kind": "publish", "label": "Sol1454", "made_by": "1.1.2"},
            {"name": "deck", "kind": "launch", "cmd": "deck.cmd", "args": ["quick"], "unless": "../hw/out_vits.npz"}]


def _station(tmp_path, monkeypatch, made=True, bad=()):
    root = tmp_path / "single_sites"
    out = root / "Sol1454"
    out.mkdir(parents=True)
    monkeypatch.setattr(S, "made_since", lambda r, v: made)
    monkeypatch.setattr(S, "terribly_wrong", lambda o, lab: list(bad))
    tr = tmp_path / "_transfer"
    tr.mkdir()
    (tr / "deck.cmd").write_text("@echo off")
    return root, [{"label": "Sol1454", "out": str(out)}], tr


def test_publishes_and_launches_once(tmp_path, monkeypatch):
    root, runs, tr = _station(tmp_path, monkeypatch)
    pub, started = [], []
    rec = S.special_tasks(runs, lambda labels: pub.append(labels) or "uploaded", root, tr, _tasks(tmp_path),
                          launch=lambda c, a: started.append((c.name, a)))
    assert pub == [["Sol1454"]] and started == [("deck.cmd", ["quick"])]
    assert rec["pub"]["done"] and rec["deck"]["done"]
    S.special_tasks(runs, lambda labels: pub.append(labels), root, tr, _tasks(tmp_path),
                    launch=lambda c, a: started.append(c))
    assert len(pub) == 1 and len(started) == 1                   # once
    assert json.loads((root / S.SPECIAL_FILE).read_text())["pub"]["done"]


def test_not_made_yet_waits(tmp_path, monkeypatch):
    root, runs, tr = _station(tmp_path, monkeypatch, made=False)
    rec = S.special_tasks(runs, lambda labels: 1 / 0, root, tr, _tasks(tmp_path)[:1])
    assert not rec["pub"]["done"]


def test_terribly_wrong_held(tmp_path, monkeypatch):
    root, runs, tr = _station(tmp_path, monkeypatch, bad=["no panorama (ods.json)"])
    rec = S.special_tasks(runs, lambda labels: 1 / 0, root, tr, _tasks(tmp_path)[:1])
    assert rec["pub"]["done"] and "terribly wrong" in rec["pub"]["note"]


def test_result_there_skips_launch_and_failures_never_raise(tmp_path, monkeypatch):
    root, runs, tr = _station(tmp_path, monkeypatch)
    (tmp_path / "hw").mkdir()
    (tmp_path / "hw" / "out_vits.npz").write_text("x")
    rec = S.special_tasks(runs, lambda labels: 1 / 0, root, tr, _tasks(tmp_path))
    assert rec["deck"]["done"] and "already" in rec["deck"]["note"]
    assert not rec["pub"]["done"] and rec["pub"]["note"].startswith("failed: ZeroDivisionError")
