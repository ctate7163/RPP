"""1.1.0 (Christian, 1 Dec 2026): the two-pass rerun - the fast first pass finishes what each station has (no remake,
no model made again), and the shell follows the station's own terrain part (its radius, its share of 700,000)."""
import json

import numpy as np

from rover_photogrammetry.ibr import shell as SH
from rover_photogrammetry.ibr import single_sites as SS
from rover_photogrammetry.ibr import station_mesh as SM


def _station(tmp_path, code="older"):
    base = tmp_path / "Sol0003"
    (base / "with_rover").mkdir(parents=True)
    cmds = [{"variant": v, "step": "ods", "argv": ["ods", "work", "--out", str(d), "--station-mesh"]}
            for v, d in (("masked", base), ("rover", base / "with_rover"))]
    run = {"label": "Sol0003", "out": str(base), "variants": ["masked", "rover"], "commands": cmds}
    for d in (base, base / "with_rover"):
        (d / "ods.json").write_text("{}")
        (d / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.8", "finished": "2026-11-28T00:00:00"}))
    (base / "Sol0003_station_scape_terrain.npz").write_bytes(b"x")
    for d, kinds in ((base, ("scape", "terrain")), (base / "with_rover", ("rover",))):
        for k in kinds:
            (d / f"Sol0003_{SM.PART[k]}.json").write_text(json.dumps({"model_code": code}))
    return run, base


def test_fast_pass_finishes_without_any_remake(tmp_path, monkeypatch):
    run, base = _station(tmp_path)
    assert SS.model_wanted(run)                                   # the model is of other code ...
    monkeypatch.setitem(SS.FAST_PASS, "on", True)
    remade, modeled, calls = [], [], []

    def finish(labels):
        calls.append(list(labels))
        return "published"
    rc = SS.finishing_pass([run], "1.0.4", finish, upload=True, remake_older="1.1.0", remake=["Sol0003"],
                           remaker=lambda r: remade.append(r["label"]) or 0,
                           model_runner=lambda argv, fh: modeled.append(argv) or 0)
    assert rc == 0 and calls == [["Sol0003"]] and not remade and not modeled   # ... but the fast pass leaves it
    rec = json.loads((base / SS.POST_FILE).read_text())
    assert rec["fast"] is True and rec["post"] == SS.POST_VERSION == 10
    assert SS.finishing_pass([run], "1.0.4", finish, upload=True) == 0 and len(calls) == 1     # current: left alone
    monkeypatch.setitem(SS.FAST_PASS, "on", False)                # the second pass: older panoramas made again whole
    SS.finishing_pass([run], "1.0.4", finish, upload=True, remake_older="1.1.0",
                      remaker=lambda r: remade.append(r["label"]) or 1, model_runner=lambda argv, fh: 1)
    assert remade == ["Sol0003"]


def test_shell_follows_the_stations_own_terrain(tmp_path):
    d, p = tmp_path, "S_"
    assert SH.shell_from_m(d, p) == SH.FROM_M and SH.shell_share(d, p) is None
    (d / "S_station_scape_terrain.json").write_text(json.dumps({"radius_m": 20.0}))
    assert SH.shell_from_m(d, p) == 20.0 - (SM.RADIUS_M - SH.FROM_M) == 15.0
    np.savez(d / "S_station_scape_terrain.npz", F=np.zeros((600_000, 3), np.int32))
    assert SH.shell_share(d, p) == SM.MODEL_TRIANGLES - 600_000 == 100_000
    np.savez(d / "S_station_scape_terrain.npz", F=np.zeros((650_000, 3), np.int32))
    assert SH.shell_share(d, p) == SH.SHELL_MIN_TRIANGLES
