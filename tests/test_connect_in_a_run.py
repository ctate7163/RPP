"""rover_photogrammetry.sfm.connect in a run that stops half way (the audit of 28 Dec 2026)."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pycolmap")
from test_connect_pieces import A, B, _Project, _block

BROKEN = {"station_components": [A, B]}


def test_a_run_that_stopped_in_its_second_adjustment_is_adjusted_with_its_ties(tmp_path, monkeypatch):
    """The second adjustment takes hours.  It stops (memory, a restart): the ties are in the database, the first adjustment is on disk.
    The next run finds no new tie, but this adjustment was made without them."""
    from rover_photogrammetry import pipeline as PL
    from rover_photogrammetry.sfm import connect as CN
    rec, proj = _block(tmp_path, turn=(0.2, -0.1, 0.27), shift=(0.3, -0.2, 0.1))
    proj = _Project(settings={}, **vars(proj))
    whole = CN.connect
    monkeypatch.setattr(CN, "connect", lambda rec, proj: whole(rec, proj, [A, B]))                # (this model has no points)
    (tmp_path / PL.RUN_SETTINGS).write_text("{}")
    os.utime(tmp_path / PL.RUN_SETTINGS, (1000.0, 1000.0))

    def stops(proj, s):
        raise MemoryError("the second adjustment")
    monkeypatch.setattr(PL, "reconstruct_project", stops)
    with pytest.raises(MemoryError):
        PL.connect_pieces(proj, rec, BROKEN, PL.Settings(connect_pieces=True))
    monkeypatch.setattr(PL, "reconstruct_project", lambda proj, s: ("again", {"station_components": [A + B]}))
    assert PL.connect_pieces(proj, rec, BROKEN, PL.Settings(connect_pieces=True))[0] == "again"
    assert json.loads((tmp_path / "connect.json").read_text())["adjusted"] is True
    # looked at and adjusted: a third run of a block that is still in pieces does not adjust for the same ties again
    assert PL.connect_pieces(proj, rec, BROKEN, PL.Settings(connect_pieces=True))[0] is rec


@pytest.mark.parametrize("said, again", [('{"adjusted": false}', 1), ('{"adjusted": true}', 0), ("{}", 0), ("{", 1)])
def test_a_run_goes_on_where_it_stopped(tmp_path, monkeypatch, said, again):
    """``align`` with the first adjustment on disk: the pieces are looked at again unless the adjustment with the ties is done."""
    from rover_photogrammetry import pipeline as PL
    root, calls = tmp_path / "block" / "colmap", []
    (tmp_path / "block" / "processed").mkdir(parents=True)
    root.mkdir()
    for k, (name, text) in enumerate([(PL.RUN_SETTINGS, "{}"), ("connect.json", said)]):
        (root / name).write_text(text)
        os.utime(root / name, (1000.0 + k, 1000.0 + k))
    monkeypatch.setattr(PL, "resolve_site", lambda work, s: (SimpleNamespace(name="block", sols_text="1", zooms=[], sol_ranges=[]), s))
    monkeypatch.setattr(PL, "load_images", lambda work, s, zooms: [])
    monkeypatch.setattr(PL, "_adjusted_on_disk", lambda *a: (SimpleNamespace(root=root), "rec", BROKEN))
    monkeypatch.setattr(PL, "connect_pieces", lambda proj, rec, summary, s: (calls.append(1), ("again", summary))[1])
    monkeypatch.setattr(PL, "health", lambda proj, rec: ({"rec": rec}, {}))
    monkeypatch.setattr(PL, "finish", lambda *a: {})
    PL.align(tmp_path / "block", PL.Settings())
    assert len(calls) == again


def test_the_ties_are_kept_once(tmp_path):
    from rover_photogrammetry.sfm.connect import TIES, connect
    rec, proj = _block(tmp_path)
    connect(rec, proj, [A, B])
    n = len(np.load(tmp_path / TIES)["kl"])
    connect(rec, proj, [A, B])
    assert len(np.load(tmp_path / TIES)["kl"]) == n
