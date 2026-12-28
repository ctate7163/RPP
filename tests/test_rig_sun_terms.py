"""1.2.1 (Christian, 24 Dec 2026: "the roll with time of day trend could be quadratic ... also measure the trend with rover
heading"): the Navcam rig's Sun terms - the Sun's height, the hour, the Sun ahead of the rover and at its side - in the
rig file, in a block's rigs, in the temperature bins and in the tied joint, where they are a setting that is off by
default and leaves the joint as it was."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROLL = (-18.6, 1.6, -4.3, 1.1, 0.0)                                     # mdeg: about what the pairs of 30 blocks say
SUN = {"height0": 0.75, "lmst0_h": 14.0, **{f"roll_{t}_mdeg": v for t, v in zip(("height", "hour", "ahead", "side", "dT"), ROLL)}}


def _rig(**more):
    R = Rotation.from_rotvec(np.radians(1e-3 * np.array([-100.0, 44.0, -46.0]))).as_matrix()
    return dict({"R_sensor_from_ref": R.tolist(), "t_sensor_from_ref_m": [-0.4235, 0.0, 0.0], "translation": "deck",
                 "drift": {"sol0": 0.0, "roll_mdeg_per_sol": -0.006}}, **more)


def _turn(R1, R0):
    return np.degrees(Rotation.from_matrix(np.asarray(R1) @ np.asarray(R0).T).as_rotvec()) * 1e3


def test_the_state_of_the_sun():
    from rover_photogrammetry.calib.constrain import sun_mean, sun_state
    s = sun_state(30.0, 90.0, 16.5, 0.0)                                # in the east of a rover that looks north: on its right
    assert np.allclose(s, [0.5 - 0.75, 2.5, 0.0, np.cos(np.radians(30)), 0.0])
    assert np.allclose(sun_state(0.0, 200.0, 14.0, 20.0)[2:4], [-1.0, 0.0], atol=1e-12)              # behind it
    assert np.allclose(sun_state(0.0, 350.0, 14.0, 10.0)[2:4], [np.cos(np.radians(20)), -np.sin(np.radians(20))])   # ahead, left
    assert np.allclose(sun_state(30.0, 90.0, 16.5, None)[2:], 0.0)      # no heading: height and hour alone
    assert sun_state(None, 90.0, 12.0, 0.0) is None and sun_state(30.0, 90.0, None, 0.0) is None
    assert np.allclose(sun_mean([s, -s]), 0.0) and np.allclose(sun_mean(s), s) and sun_mean(None) is None


def test_a_stops_heading_is_the_labels():
    from rover_photogrammetry.waypoints.heading import rover_heading_deg
    assert rover_heading_deg(26, 630) == pytest.approx(249.90, abs=0.01)                 # the label of NLF_0461_0707875150
    assert rover_heading_deg("26", 522) == pytest.approx(25.42, abs=0.01)
    assert rover_heading_deg(26, 631) is None and rover_heading_deg(None, 3) is None
    assert rover_heading_deg(1, 52) == rover_heading_deg(3, 0)                           # the landing place, two names


def test_rig_at_turns_by_the_sun_and_only_with_sun_terms():
    from rover_photogrammetry.calib.constrain import rig_at, rig_sun_terms, sun_offset_mdeg, sun_state
    r0, rs = _rig(), _rig(sun=SUN)
    assert rig_sun_terms(r0) is None and rig_sun_terms(_rig(sun={"height0": 0.75, "lmst0_h": 14.0})) is None
    assert rig_sun_terms(rs)["roll"] == ROLL and not any(rig_sun_terms(rs)["yaw"])
    R0 = rig_at(r0, 900.0, -20.0)[0]
    states = [sun_state(e, a, h, 40.0) for e, a, h in ((20.0, 95.0, 8.0), (75.0, 180.0, 12.0), (25.0, 265.0, 16.5))]
    for s in states:
        assert np.array_equal(rig_at(r0, 900.0, -20.0, s)[0], R0)        # a file without the entry: as before
        R, _, applied = rig_at(rs, 900.0, -20.0, s)
        assert np.allclose(_turn(R, R0), [0.0, 0.0, np.dot(ROLL, s)], atol=2e-3)
        assert applied["sun"]["offset_mdeg"]["roll"] == pytest.approx(np.dot(ROLL, s))
    assert np.allclose(rig_at(rs, 900.0, -20.0)[0], R0) and "sun" not in rig_at(rs, 900.0, -20.0)[2]
    assert sun_offset_mdeg(rs, states)["roll_mdeg"] == pytest.approx(np.dot(ROLL, np.mean(states, 0)))
    assert sun_offset_mdeg(rs, states[0], states[2])["roll_mdeg"] == pytest.approx(np.dot(ROLL, states[0] - states[2]))


def test_rig_file_check_and_the_shipped_file():
    from rover_photogrammetry.calib import describe, forms, load_rig
    from rover_photogrammetry.calib.constrain import rig_sun_terms
    assert not forms.validate_rig(_rig(sun=SUN))
    assert any("lmst0_h" in p for p in forms.validate_rig(_rig(sun=dict(SUN, lmst0_h=13.0))))
    assert any("not a number" in p for p in forms.validate_rig(_rig(sun=dict(SUN, roll_side_mdeg="x"))))
    assert any("not a dict" in p for p in forms.validate_rig(_rig(sun=3)))
    assert rig_sun_terms(load_rig("N")) is None and "Sun terms" not in "\n".join(map(str, describe()))   # pf3: as before


HEAD = {0: 40.0, 1: 200.0, 2: 310.0}


def _sky(rows, monkeypatch, states):
    """Sun values for image rows: ``states(k)`` = (elevation, azimuth, hour) of the k-th frame, a heading for each stop."""
    from rover_photogrammetry.waypoints import heading
    stops = sorted({r["station"] for r in rows})
    keys = sorted({r["sclk_key"] for r in rows})
    for r in rows:
        e, a, h = states(keys.index(r["sclk_key"]))
        r.update(solar_elevation_deg=e, solar_azimuth_deg=a, site=900, drive=stops.index(r["station"]),
                 lmst=f"Sol-00900M{int(h):02d}:{int(round(h % 1 * 60)):02d}:00.000")
    monkeypatch.setattr(heading, "rover_heading_deg", lambda s, d, mission="m2020": HEAD.get(int(d) % 3) if s == 900 else None)


SKY = ((20.0, 95.0, 8.0), (72.0, 170.0, 12.0), (28.0, 262.0, 16.5), (45.0, 110.0, 9.5), (60.0, 235.0, 14.0), (12.0, 268.0, 17.5))


def test_a_blocks_start_rig_takes_the_mean_sun(tmp_path, monkeypatch):
    from rover_photogrammetry.sfm.start_cameras import navcam_start_rig, navcam_sun
    ims = [{"instrument": "NL", "sol": 900, "camera_temperature_degC": -20.0, "station": "a", "sclk_key": str(k)} for k in range(3)]
    _sky(ims, monkeypatch, lambda k: SKY[k])
    out = {}
    for name, rig in (("without", _rig()), ("with", _rig(sun=SUN))):
        d = tmp_path / name
        d.mkdir()
        (d / "M2020_N_rig.json").write_text(json.dumps(rig))
        r = {"R_sensor_from_ref": np.eye(3).tolist(), "t_sensor_from_ref": [-0.42, 0, 0]}
        out[name] = (navcam_start_rig(r, ims, folder=d), r["R_sensor_from_ref"])
    assert "sun" not in out["without"][0] and out["with"][0]["sun"]["images"] == 3
    mean = np.mean(navcam_sun(ims), 0)
    assert np.allclose(_turn(out["with"][1], out["without"][1]), [0, 0, np.dot(ROLL, mean)], atol=2e-3)


def test_temperature_bins_turn_the_rig_by_their_own_sun(tmp_path, monkeypatch):
    pytest.importorskip("pycolmap")
    from helpers import _build_rec, _synthetic
    from rover_photogrammetry.sfm import thermal
    from rover_photogrammetry.sfm.start_cameras import navcam_sun
    proj, truth, Pts, cams, rigT, noise, rng = _synthetic(tmp_path / "blk", noise_native_px=0.1)
    rec, _ = _build_rec(proj, truth, Pts, cams, rigT, noise, rng, perturb=False)
    _sky(proj.images, monkeypatch, lambda k: SKY[k % 2])                 # the cold frames in the morning, the warm at noon
    keys = sorted({r["sclk_key"] for r in proj.images})
    temps = {r["name"]: {"T": -9.0 if keys.index(r["sclk_key"]) % 2 else -31.0} for r in proj.images}
    proj.settings.setdefault("database", {})["cameras"] = {"NL": 1, "NR": 2}
    mean = np.mean(navcam_sun(proj.images), 0)
    proj.settings["navcam_rig_sun"] = {"state": mean.tolist(), "terms_mdeg": {"pitch": [0] * 4, "yaw": [0] * 4, "roll": list(ROLL)[:4]}}
    model = thermal.thermal_model_for_project(proj)
    assert model["rig_sun"]["terms_mdeg"]["roll"] == list(ROLL)[:4] and "rig" not in model
    _, p2, _ = thermal.split_by_temperature(rec, proj, temps, bin_deg=10.0, min_images=1, thermal_model=model)
    turned = p2.settings["navcam_bin_rigs_turned"]["rigs"]
    want = [np.dot(ROLL, np.mean(navcam_sun([r for r in proj.images if temps[r["name"]]["T"] == T]), 0) - mean) for T in (-31.0, -9.0)]
    assert len(turned) == 2 and np.allclose(sorted(t["sun_offset_mdeg"]["roll"] for t in turned), sorted(want))
    del proj.settings["navcam_rig_sun"]
    assert "navcam_bin_rigs_turned" not in thermal.split_by_temperature(
        rec, proj, temps, bin_deg=10.0, min_images=1, thermal_model=thermal.thermal_model_for_project(proj))[1].settings


def test_the_two_cameras_temperatures(monkeypatch):
    """1.2.1.dev10: the right camera's temperature less the left one's is the fifth number, of a pair whose both eyes are there."""
    from rover_photogrammetry.calib import forms
    from rover_photogrammetry.calib.constrain import SUN_DT0_DEGC, full_sun, rig_at, sun_mean, sun_state
    from rover_photogrammetry.sfm.start_cameras import navcam_sun
    rows = [{"instrument": e, "station": "a", "sclk_key": k, "camera_temperature_degC": t}
            for k, e, t in (("1", "NL", -20.0), ("1", "NR", -17.5), ("2", "NL", -20.0), ("3", "NR", -30.0), ("3", "NL", -26.0))]
    _sky(rows, monkeypatch, lambda k: SKY[k])
    assert np.allclose([s[4] for s in navcam_sun(rows)], [2.5 - SUN_DT0_DEGC] * 2 + [0.0] + [-4.0 - SUN_DT0_DEGC] * 2)
    assert sun_state(30.0, 90.0, 12.0, 0.0, "x")[4] == 0.0 and sun_state(30.0, 90.0, 12.0, 0.0, SUN_DT0_DEGC)[4] == 0.0
    assert np.allclose(full_sun([[1, 2, 3, 4]]), [[1, 2, 3, 4, 0]]) and len(sun_mean([1.0, 2.0, 3.0, 4.0])) == 5     # a record of dev7
    d = {"height0": 0.75, "lmst0_h": 14.0, "yaw_dT_mdeg": 0.93}
    assert any("dT0_degC" in p for p in forms.validate_rig(_rig(sun=d)))
    rig = _rig(sun=dict(d, dT0_degC=SUN_DT0_DEGC))
    assert not forms.validate_rig(rig) and not forms.validate_rig(_rig(sun=SUN))
    warm, cold = (rig_at(rig, 900.0, -20.0, sun_state(30.0, 90.0, 12.0, 0.0, t))[0] for t in (2.0, -3.0))
    assert np.allclose(_turn(warm, cold), [0.0, 0.93 * 5.0, 0.0], atol=2e-3)
