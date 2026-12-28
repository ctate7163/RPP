"""0.99.11 (Christian, 17 Nov 2026): the rig_T Navcam form - the stereo temperature change on the rig (pitch, yaw, roll
mdeg/degC), the principal points constant in temperature - and the Mastcam-Z bar test.  The rig at a sol and
temperature, the form checks, the temperature bins' rigs, the tied joint's temperature rates, the deck joint's
candidate, the focus bins of a zoom without a model (Seitah Overlook sol 121) and the bar test's fits."""
import json
import shutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def _rig(thermal=None):
    R = Rotation.from_rotvec(np.radians(1e-3 * np.array([-100.0, 44.0, -46.0]))).as_matrix()
    r = {"R_sensor_from_ref": R.tolist(), "t_sensor_from_ref_m": [-0.4235, 0.0, 0.0], "translation": "deck",
         "drift": {"sol0": 0.0, "pitch_mdeg_per_sol": 0.006, "yaw_mdeg_per_sol": 0.004, "roll_mdeg_per_sol": -0.006}}
    if thermal:
        r["thermal"] = dict(thermal)
    return r


def test_rig_at_turns_the_rotation_by_the_temperature_rates():
    from rover_photogrammetry.calib.constrain import rig_at, rig_thermal_terms, thermal_offset_mdeg
    th = {"T0_degC": -20.0, "pitch_mdeg_per_degC": 0.04, "yaw_mdeg_per_degC": -1.2, "roll_mdeg_per_degC": 0.25}
    r0, rT = _rig(), _rig(th)
    assert rig_thermal_terms(r0) is None and rig_thermal_terms(rT)["yaw"] == -1.2
    for sol in (0.0, 1000.0):
        R0, t0, a0 = rig_at(r0, sol)
        Ra, _, aa = rig_at(rT, sol, -20.0)                   # at T0: the file's rotation (with the drift)
        assert np.allclose(R0, Ra, atol=1e-12) and "thermal" in aa and "thermal" not in a0
        Rb, tb, ab = rig_at(rT, sol, -10.0)                  # 10 degC warmer: turned by the rates x 10
        d = np.degrees(Rotation.from_matrix(Rb @ R0.T).as_rotvec()) * 1e3
        assert np.allclose(d, [0.4, -12.0, 2.5], atol=0.01)
        assert ab["thermal"]["offset_mdeg"]["yaw"] == pytest.approx(-12.0)
        assert np.allclose(tb, t0)                           # the translation stays (one baseline)
    Rn, _, an = rig_at(rT, 500.0)                            # no temperature: the rotation at T0
    assert np.allclose(Rn, rig_at(r0, 500.0)[0]) and "thermal" not in an
    off = thermal_offset_mdeg(rT, -15.0, T_ref_degC=-25.0)   # a bin against its block's rig
    assert off["roll_mdeg"] == pytest.approx(2.5) and off["yaw_mdeg"] == pytest.approx(-12.0)


def _cmods(tmp_path):
    from rover_photogrammetry.paths import data_dir
    d = tmp_path / "cmods"
    shutil.copytree(data_dir() / "cmods", d)
    rp = d / "M2020_N_rig.json"                              # the shipped set is rig_T (pf3): these tests start from a
    rig = json.loads(rp.read_text())                         # set with no temperature term on the rig and add their own
    rig.pop("thermal", None)
    rp.write_text(json.dumps(rig))
    return d


def test_form_checks_refuse_both_terms_and_accept_either(tmp_path):
    from rover_photogrammetry.calib import forms, models
    d = _cmods(tmp_path)
    cams = {e: json.loads((d / f"M2020_{e}_fisheye_tangential.json").read_text()) for e in ("NL", "NR")}
    rig = json.loads((d / "M2020_N_rig.json").read_text())
    base_form = forms.navcam_form(cams, rig)
    assert base_form in ("pp_T", "none")
    assert not forms.validate_rig(rig)
    rig["thermal"] = {"T0_degC": -20.0, "pitch_mdeg_per_degC": 0.0, "yaw_mdeg_per_degC": -1.2, "roll_mdeg_per_degC": 0.25}
    assert not forms.validate_rig(rig)                       # 0.99.11: the rig_T form's rates are valid
    (d / "M2020_N_rig.json").write_text(json.dumps(rig))
    chk = models.check_form(d)
    if base_form == "pp_T":                                  # slopes and rates: the change counted twice
        assert not chk["ok"] and any("counted twice" in e for e in chk["errors"]) and chk["navcam_form"] == "both"
    for e in ("NL", "NR"):
        cams[e]["thermal"]["cx_px_per_degC"] = cams[e]["thermal"]["cy_px_per_degC"] = 0.0
        (d / f"M2020_{e}_fisheye_tangential.json").write_text(json.dumps(cams[e]))
    chk = models.check_form(d)
    assert chk["ok"] and chk["navcam_form"] == "rig_T", chk["errors"]
    bad = dict(rig, thermal={"yaw_mdeg_per_degC": -1.2})
    assert any("T0_degC" in p for p in forms.validate_rig(bad))
    assert any("thermal" in line for line in models.describe(d))


def test_temperature_bins_turn_the_navcam_rig(tmp_path):
    pytest.importorskip("pyceres")
    from rover_photogrammetry.sfm.reconstruction import bundle_adjust
    from rover_photogrammetry.sfm.thermal import image_temperatures, split_by_temperature
    from helpers import _build_rec, _synthetic
    proj, truth, P, cams, rigT, noise, rng = _synthetic(tmp_path)
    proj.settings["database"] = {"cameras": {"NL": 1, "NR": 2}}
    for r in proj.images:
        r["camera_temperature_degC"] = -32.0 if r["station"].endswith("0000") else -14.0
    rec, _ = _build_rec(proj, truth, P, cams, rigT, noise, rng)
    bundle_adjust(rec, proj, sigma_px=noise, loss_scale=10.0, max_iterations=5)
    rates = {"pitch_mdeg_per_degC": 0.1, "yaw_mdeg_per_degC": -1.0, "roll_mdeg_per_degC": 0.3}
    model = {"rig": {"T0_degC": -20.0, **rates}}
    rec2, p2, rows = split_by_temperature(rec, proj, image_temperatures(proj), bin_deg=10, min_images=4,
                                          thermal_model=model)
    turned = p2.settings["navcam_bin_rigs_turned"]["rigs"]
    assert turned and {round(t["T_bin_degC"]) for t in turned} == {-32, -14}
    old = next(r for r in rec.rigs.values() if list(r.non_ref_sensors))
    R_old = np.asarray(old.sensor_from_rig(next(iter(old.non_ref_sensors))).rotation.matrix())
    seen = set()
    for rg in rec2.rigs.values():
        sids = list(rg.non_ref_sensors)
        if not sids or rg.rig_id in rec.rigs:
            continue
        R = np.asarray(rg.sensor_from_rig(sids[0]).rotation.matrix())
        d = np.degrees(Rotation.from_matrix(R @ R_old.T).as_rotvec()) * 1e3
        T_ = -32.0 if d[1] > 0 else -14.0                    # yaw -1 mdeg/degC: the cold bin turned by +12, the warm by -6
        want = np.array([0.1, -1.0, 0.3]) * (T_ + 20.0)
        assert np.allclose(d, want, atol=1e-6)
        seen.add(T_)
    assert seen == {-32.0, -14.0}
    # without a rig term the bins copy the rig as before
    rec3, p3, _ = split_by_temperature(rec, proj, image_temperatures(proj), bin_deg=10, min_images=4)
    assert "navcam_bin_rigs_turned" not in p3.settings


def test_thermal_model_for_project_carries_the_rig_rates():
    from types import SimpleNamespace
    from rover_photogrammetry.sfm.thermal import thermal_model_for_project
    th = {"T_degC": -17.5, "T0_degC": -20.0, "rates_mdeg_per_degC": {"pitch": 0.0, "yaw": -1.2, "roll": 0.25}}
    p = SimpleNamespace(settings={"navcam_cameras": {"NL": {}, "rig": {"thermal": th}}, "navcam_rig_thermal": th})
    m = thermal_model_for_project(p)
    assert m["rig"]["T0_degC"] == -17.5 and m["rig"]["yaw_mdeg_per_degC"] == -1.2 and m["rig"]["roll_mdeg_per_degC"] == 0.25
    assert thermal_model_for_project(SimpleNamespace(settings={"navcam_rig_thermal": False})) is None


def test_zoom_without_a_model_starts_high_above_the_label_and_refines_f():
    """Seitah Overlook sol 121 (16 Nov): the 26 and 100 mm frames held at the label f slid along the boresight."""
    from rover_photogrammetry.sfm.project import ZCAM_NO_MODEL_HIGH_RATIO, _split_by_focus
    base = {"model": "FULL_OPENCV", "params": [3550.0, 3550.0, 824, 600, -0.02, 0.0, 0, 0, 0, 0, 0, 0],
            "source": "median label CAHVOR", "fixed_params": []}
    rows = [{"camera_group": "ZL026", "focus_count": 1000 + 5 * i, "label_f_px": 3550.0} for i in range(5)]
    out = _split_by_focus(rows, {"ZL026": base}, {"ZL026": "Z"}, 30.0, "focal_pp", min_zoom_images=6)
    for c in out.values():
        assert c["params"][0] == pytest.approx(3550.0 * ZCAM_NO_MODEL_HIGH_RATIO)
        assert "fx" not in c["fixed_params"] and "fy" not in c["fixed_params"]
        assert {"cx", "cy", "k1", "k2"} <= set(c["fixed_params"]) and c.get("held_except_f")
    rows_r = [dict(r, camera_group="ZL100", focus_state="regular") for r in rows]
    out_r = _split_by_focus(rows_r, {"ZL100": base}, {"ZL100": "Z"}, 30.0, "focal_pp", min_zoom_images=6)
    assert all(c["params"][0] == pytest.approx(3550.0) for c in out_r.values())      # the low state at the label
    rows_s = [dict(r, camera_group="ZL110") for r in rows]                              # 110 mm: one state
    out_s = _split_by_focus(rows_s, {"ZL110": base}, {"ZL110": "Z"}, 30.0, "focal_pp")
    assert all(c["params"][0] == pytest.approx(3550.0) for c in out_s.values())
