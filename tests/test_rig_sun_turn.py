"""1.2.1 (the audit of 27 Dec 2026): the Navcam rig's Sun terms in an alignment, looked at in the model itself.

tests/test_rig_sun_terms.py reads the record that the temperature bins write (navcam_bin_rigs_turned), and two bins that mirror each
other: with the turn the wrong way, applied twice or not at all all its tests passed.  These look at the rigs' own rotations, bin by bin,
and at the two paths that no test ran: the rig epochs and the mast chain of `rpp cmod build`."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rover_photogrammetry import calib
from rover_photogrammetry.calib import constrain as K
from test_rig_sun_terms import SKY, _rig, _sky, _turn

TERMS = {"pitch": [1.0, -0.4, 0.8, 0.5, 0.0], "yaw": [6.0, 0.0, -5.0, 0.0, 0.9], "roll": [-19.0, 1.7, -3.5, 0.2, 0.0]}
NAMES = ("height", "hour", "ahead", "side", "dT")


def _sun_entry():
    e = {"height0": K.SUN_HEIGHT0, "lmst0_h": K.SUN_LMST0_H, "dT0_degC": K.SUN_DT0_DEGC}
    return dict(e, **{f"{a}_{n}_mdeg": v for a, t in TERMS.items() for n, v in zip(NAMES, t)})


def _law(state):
    return np.array([np.dot(TERMS[a], state) for a in ("pitch", "yaw", "roll")])


def test_the_reference_of_the_terms():
    """The angles in a rig file are those at this Sun.  Another value would shift every block and every file already written."""
    assert (K.SUN_HEIGHT0, K.SUN_LMST0_H, K.SUN_DT0_DEGC) == (0.75, 14.0, -1.3)
    assert np.allclose(K.sun_state(np.degrees(np.arcsin(0.75)), 90.0, 14.0, 90.0, -1.3)[[0, 1, 4]], 0, atol=1e-9)


def test_each_temperature_bin_stands_at_the_law_of_its_own_sun(tmp_path, monkeypatch):
    """The rotation in the model, for each bin by itself.  Three bins of different size, so that no bin mirrors another."""
    pytest.importorskip("pycolmap")
    from helpers import _build_rec, _synthetic
    from rover_photogrammetry.sfm import thermal
    from rover_photogrammetry.sfm.start_cameras import navcam_sun
    proj, truth, Pts, cams, rigT, noise, rng = _synthetic(tmp_path / "blk", noise_native_px=0.1)
    rec, _ = _build_rec(proj, truth, Pts, cams, rigT, noise, rng, perturb=False)
    group = lambda k: 0 if k < 6 else 1 if k < 9 else 2                                                 # noqa: E731
    _sky(proj.images, monkeypatch, lambda k: SKY[group(k)])
    for r in proj.images:
        r["camera_temperature_degC"] = -20.0
    keys = sorted({r["sclk_key"] for r in proj.images})
    temps = {r["name"]: {"T": (-31.0, -19.0, -9.0)[group(keys.index(r["sclk_key"]))]} for r in proj.images}
    proj.settings.setdefault("database", {})["cameras"] = {"NL": 1, "NR": 2}
    mean = np.mean(navcam_sun(proj.images), 0)
    proj.settings["navcam_rig_sun"] = {"state": mean.tolist(), "terms_mdeg": TERMS}
    start = next(iter(rec.rigs.values()))
    R0 = np.asarray(start.sensor_from_rig(start.non_ref_sensors and next(iter(start.non_ref_sensors))).rotation.matrix())
    new, p2, _ = thermal.split_by_temperature(rec, proj, temps, bin_deg=10.0, min_images=1, thermal_model=thermal.thermal_model_for_project(proj))
    by_id, seen = {r["image_id"]: r for r in proj.images}, set()
    for rid, rig in new.rigs.items():
        rows = [by_id[d.id] for f in new.frames.values() if f.rig_id == rid for d in f.data_ids]
        if not rows:
            continue
        T, = {temps[r["name"]]["T"] for r in rows}
        R = np.asarray(rig.sensor_from_rig(next(iter(rig.non_ref_sensors))).rotation.matrix())
        want = _law(np.mean(navcam_sun(rows), 0)) - _law(mean)
        assert np.abs(want).max() > 1.0 and np.allclose(_turn(R, R0), want, atol=2e-3), (T, _turn(R, R0), want)
        seen.add(T)
    assert seen == {-31.0, -19.0, -9.0}


def test_a_rig_epoch_starts_at_the_blocks_sun(tmp_path, monkeypatch):
    """The bins turn every epoch's rig from the block's mean Sun, so it has to stand there first."""
    from rover_photogrammetry.sfm.project import navcam_rig_epochs
    from rover_photogrammetry.sfm.start_cameras import navcam_sun
    ims = [{"instrument": f"N{e}", "sol": s, "camera_temperature_degC": -20.0, "station": f"S{s}", "sclk_key": str(k)}
           for k, s in enumerate((91, 95, 101, 760, 765, 778)) for e in "LR"]
    _sky(ims, monkeypatch, lambda k: SKY[k])
    f = tmp_path / "M2020_N_rig.json"
    f.write_text(json.dumps(_rig(sun=_sun_entry())))
    rig = {"N": {"ref": "NL", "sensor": "NR", "R_sensor_from_ref": np.eye(3).tolist(), "t_sensor_from_ref": [-0.42, 0, 0], "baseline_m": 0.42, "n_pairs": 6}}
    sun = np.mean(navcam_sun(ims), 0)
    info = navcam_rig_epochs(ims, rig, 100.0, {"rig": {"file": str(f)}}, cameras={}, min_images=0, min_stations=0)
    assert len(info["epochs"]) == 2
    for key, e in zip(("N", "N#1"), info["epochs"]):
        want = calib.rig_at(json.loads(f.read_text()), e["sol_median"], None, sun)[0]
        without = calib.rig_at(json.loads(f.read_text()), e["sol_median"])[0]
        assert np.allclose(rig[key]["R_sensor_from_ref"], want, atol=1e-12) and np.abs(_turn(want, without)).max() > 1.0


def _sun_label(heading_deg, el, az, lmst, T_left, T_right):
    h = np.radians(heading_deg) / 2
    return {"ROVER_COORDINATE_SYSTEM": {"ORIGIN_ROTATION_QUATERNION": [float(np.cos(h)), 0.0, 0.0, float(np.sin(h))]},
            "SITE_DERIVED_GEOMETRY_PARMS": {"SOLAR_ELEVATION": el, "SOLAR_AZIMUTH": az}, "LOCAL_MEAN_SOLAR_TIME": lmst,
            "INSTRUMENT_STATE_PARMS": {"INSTRUMENT_TEMPERATURE_NAME": ["NAVCAM_LEFT_CAL", "NAVCAM_RIGHT_CAL"], "INSTRUMENT_TEMPERATURE": [T_left, T_right]}}


def _state(label):
    from rover_photogrammetry import mast as MM
    return MM.label_sun(label)[0] if hasattr(MM, "label_sun") else MM._label_sun(label)                        # (its name up to dev19)


def test_a_label_gives_the_state_that_a_block_uses():
    """`rpp cmod build` reads the Sun from the label alone: the heading from the attitude, clockwise from north, both temperatures."""
    got = _state(_sun_label(70.0, 30.0, 100.0, "Sol-00900M09:30:00.000", -25.0, -22.0))
    c = np.cos(np.radians(30.0))
    want = [0.5 - 0.75, 9.5 - 14.0, c * np.cos(np.radians(30.0)), c * np.sin(np.radians(30.0)), 3.0 + 1.3]
    assert np.allclose(got, want, atol=1e-3)                    # the Sun 30 deg to the right of the rover's nose, the right eye 3 degC warmer


def test_the_right_navcam_on_the_mast_turns_with_the_sun(tmp_path):
    from rover_photogrammetry import mast as MM
    from test_cmod_build import _rsm
    d = tmp_path / "cmods"
    d.mkdir()
    (d / "M2020_N_rig.json").write_text(json.dumps(_rig(sun=_sun_entry())))
    label = dict(_sun_label(70.0, 30.0, 100.0, "Sol-00900M09:30:00.000", -25.0, -22.0), RSM_ARTICULATION_STATE=_rsm(180.0, 60.0))
    mast = MM.load_mast()
    mast["chain"]["params"]["qT_L_rad_per_C"] = [0.0, 0.0, 0.0]                # the left camera's own turn with the temperature is not asked here
    L, R = (MM.camera_pose(mast, "N", e, label, sol=900, T=-22.0, cmods=d) for e in "LR")
    rel = R["R"] @ L["R"].T
    rig = json.loads((d / "M2020_N_rig.json").read_text())
    assert np.allclose(_turn(rel, calib.rig_at(rig, 900, -22.0)[0]), _law(_state(label)), atol=5e-2)


def test_the_pipeline_hands_the_free_zooms_on(tmp_path, monkeypatch):
    """zcam_free_f_zooms (1.2.1.dev18) is in the run key; the project has to get it too."""
    import rover_photogrammetry.pipeline as P
    seen = {}

    class Stop(Exception):
        pass

    def create(images, *a, **k):
        seen.update(k)
        raise Stop
    monkeypatch.setattr("rover_photogrammetry.sfm.project.SfmProject.create", staticmethod(create))
    for on in (True, False):
        seen.clear()
        with pytest.raises(Stop):
            P.build_project(tmp_path / "w", [], P.Settings(include_zcam=on, zcam_free_f_zooms=[26]))
        assert list(seen["zcam_free_f_zooms"]) == ([26] if on else [])
