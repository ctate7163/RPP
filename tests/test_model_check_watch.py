"""1.1.2 z83: the model check's records beside its flags - provenance and watch (rover_photogrammetry.ibr.model_check)."""
import json
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry.ibr import model_check as M


def _eye(sun_enu, surge=1.0, H=360, W=720, az0=0.0):
    """A flat gray panorama whose terrain is ``surge`` times brighter within 9 deg of the antisolar point."""
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    az = az0 + (np.arange(W) + 0.5) / W * 360.0
    E, A = np.meshgrid(np.radians(el), np.radians(az), indexing="ij")
    d = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], axis=-1)
    a = -np.asarray(sun_enu, float) / np.linalg.norm(sun_enu)
    g = np.degrees(np.arccos(np.clip(d @ a, -1, 1)))
    L = np.where(g < 9.0, 100.0 * surge, 100.0)
    L[el > 0] = 0.0                                   # no sky in this test
    return np.repeat(L[..., None], 3, axis=2).astype(np.uint8)


def _sun(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])


def test_opposition_flat_terrain_ratio_one():
    s = _sun(270.0, 40.0)
    r = M.opposition_profile(_eye(s), s)
    assert r["antisolar_az_deg"] == pytest.approx(90.0, abs=0.2)
    assert r["antisolar_el_deg"] == pytest.approx(-40.0, abs=0.2)
    assert r["ratio"] == pytest.approx(1.0, abs=1e-6)


def test_opposition_surge_raises_ratio():
    s = _sun(200.0, 35.0)
    r = M.opposition_profile(_eye(s, surge=1.5), s)
    assert r["ratio"] > M.OPPOSITION_WARN


def test_opposition_respects_column_zero_azimuth():
    s = _sun(120.0, 30.0)
    r = M.opposition_profile(_eye(s, surge=1.5, az0=37.0), s, azimuth0_deg=37.0)
    assert r["ratio"] > M.OPPOSITION_WARN


def test_opposition_antisolar_out_of_view():
    s = _sun(90.0, 85.0)                               # antisolar near the nadir, below the rows looked at
    r = M.opposition_profile(_eye(s), s, el_range=(-30.0, -3.0))
    assert r["ratio"] is None and "note" in r


def test_fallbacks_found_one_level_down(tmp_path):
    (tmp_path / "ods.json").write_text(json.dumps({"station_scape": {"failed": "MemoryError"}, "color_products": {"error": "x"}}))
    (tmp_path / "mesh_report.json").write_text(json.dumps({"ok": True}))
    out = M._fallbacks(tmp_path)
    assert any("station_scape" in x and "MemoryError" in x for x in out)
    assert any("color_products" in x for x in out)
    assert len(out) == 2


def test_watch_warns_on_zero_hazcam_points_and_no_relit_shadow(tmp_path):
    (tmp_path / "with_rover").mkdir()
    (tmp_path / "with_rover" / "rover_fit.json").write_text(json.dumps({"hazcam_points": {"frames": ["FLF_a.png", "FRF_a.png"], "points": 0}}))
    (tmp_path / "ods.json").write_text(json.dumps({"shadow_relit": {"frames": [{"frame": "a", "tiles": 0, "skipped": "too little"}]},
                                                   "eyes": {"left": {"sky_model": {"model": "terrain_sky_model.npz", "feature_version": 1}}}}))
    r = M.watch(tmp_path, "X")
    w = " | ".join(r["warnings"])
    assert "0 Hazcam points" in w
    assert "relit in none" in w
    assert "features 1" in w
    assert r["opposition"] == {"note": "no Sun direction for the primary frames"}


def test_watch_quiet_on_a_sound_station(tmp_path):
    (tmp_path / "with_rover").mkdir()
    (tmp_path / "with_rover" / "rover_fit.json").write_text(json.dumps({"hazcam_points": {"frames": ["FLF_a.png"], "points": 12}}))
    (tmp_path / "ods.json").write_text(json.dumps({"shadow_relit": {"frames": [{"frame": "a", "tiles": 7}]},
                                                   "eyes": {"left": {"sky_model": {"model": "terrain_sky_model_v2.npz", "feature_version": 2}}}}))
    assert M.watch(tmp_path, "X")["warnings"] == []


def test_git_commit_of_a_worktree(tmp_path):
    common = tmp_path / "repo" / ".git"
    (common / "refs" / "heads").mkdir(parents=True)
    (common / "refs" / "heads" / "v1p10").write_text("0b9531828ebbf8a9c453d97b8be3452d51043ff9\n")
    wt = common / "worktrees" / "photo"
    wt.mkdir(parents=True)
    (wt / "HEAD").write_text("ref: refs/heads/v1p10\n")
    (wt / "commondir").write_text("../..\n")
    co = tmp_path / "RPP_photo"
    (co / "src" / "rover_photogrammetry").mkdir(parents=True)
    (co / ".git").write_text(f"gitdir: {wt}\n")
    g = M._git_commit(co / "src" / "rover_photogrammetry")
    assert g["commit"] == "0b9531828ebb" and g["ref"] == "refs/heads/v1p10"
    (wt / "HEAD").write_text("13ecfa3aaaabbbbccccddddeeeeffff000011112\n")
    assert M._git_commit(co / "src" / "rover_photogrammetry")["ref"] == "detached"


def test_provenance_hashes_the_camera_models(tmp_path, monkeypatch):
    (tmp_path / "M2020_N_rig.json").write_text('{"t": [0.4237, 0, 0]}')
    monkeypatch.setenv("RPP_CMODS", str(tmp_path))
    a = M.provenance()["cmods"]
    assert a["json_files"] == 1 and "M2020_N_rig.json" in a["rig_files"]
    (tmp_path / "M2020_N_rig.json").write_text('{"t": [0.42391, 0, 0]}')    # a promoted rig: another hash
    assert M.provenance()["cmods"]["hash"] != a["hash"]
