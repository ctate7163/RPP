"""pf3's final tests (1.1.0; Christian, 2 Dec 2026): the bar and the half-pixel terms through the label models, the
Mastcam-Z baseline by zoom, the Navcam's e0, the rear Hazcam with its label E, the gauge of NL's cx, the Navcam
ray-origin table - their arithmetic, and the entrance-pupil projection they rest on."""
import json
from pathlib import Path

import numpy as np
import pytest

from rpp.cmod import CameraModel
from rpp_studies.calibration import fiducials as F
from rpp_studies.calibration import hazjoint as HJ
from rpp_studies.calibration import pf3
from rpp_studies.calibration import pf3_tests as T


# ------------------------------------------------------------------------------------------- the entrance pupil
def test_pupil_shift_is_e0_theta_squared_over_six_near_the_axis():
    th = np.array([0.0, 1e-5, 0.01, 0.1])
    s = HJ.pupil_shift(th, [0.006, 0.0, 0.0])
    assert s[0] == 0.0 and np.allclose(s[1:], 0.006 * th[1:] ** 2 / 6.0, rtol=2e-3)
    assert HJ.pupil_shift(np.radians(68.0), [1.0, 0.0, 0.0]) == pytest.approx(np.radians(68.0) / np.sin(np.radians(68.0)) - 1.0)


def test_a_central_camera_on_the_moved_point_is_cahvore():
    """CAHVORE with E projects a point as the same model without E projects the point moved back by s(theta)."""
    C, A = np.zeros(3), np.array([0.0, 0.0, 1.0])
    H, V = np.array([800.0, 0.0, 640.0]), np.array([0.0, 800.0, 480.0])
    E = np.array([0.0033, 0.0069, 0.0062])               # the rear-left Hazcam's label terms (m)
    with_E = CameraModel(C, A, H, V, A.copy(), np.array([0.0, -0.05, 0.01]), E, 2, 0.0, 1280, 960)
    no_E = CameraModel(C, A, H, V, A.copy(), np.array([0.0, -0.05, 0.01]), np.zeros(3), 2, 0.0, 1280, 960)
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-2, 2, 200), rng.uniform(-2, 2, 200), rng.uniform(0.8, 3.0, 200)]
    uv = with_E.project(X)
    assert np.allclose(no_E.project(HJ.apply_pupil(X, E)), uv, atol=1e-6)
    assert np.abs(no_E.project(X) - uv).max() > 1.0       # and E matters at these ranges
    assert HJ.apply_pupil(X, None) is X and HJ.apply_pupil(X, [0, 0, 0]) is X


def test_the_deck_projector_sees_the_moved_pupil():
    pytest.importorskip("pycolmap")
    from rpp.calib import models as M
    cam = M.load_camera("N", "L")
    Xc = np.array([[0.9, -0.5, 1.2], [0.0, 0.0, 1.5], [-1.0, 0.6, 1.0]])
    p0, p5 = F.Projector(cam["model"], cam["params"]), F.Projector(cam["model"], cam["params"], E=[0.005, 0.0, 0.0])
    d = p5(Xc) - p0(Xc)
    assert np.allclose(d[1], 0.0, atol=1e-9)              # on the axis: nothing
    th = np.arctan2(np.hypot(Xc[0, 0], Xc[0, 1]), Xc[0, 2])
    want = cam["params"][0] * 0.005 * (th / np.sin(th) - 1.0) * np.sin(th) / np.linalg.norm(Xc[0])
    assert np.hypot(*d[0]) == pytest.approx(want, rel=0.15) and 0.03 < np.hypot(*d[0]) < 1.0
    assert F.Projector(cam["model"], cam["params"], E=[0.0, 0.0, 0.0]).E is None


def test_the_hazcam_joint_prefers_the_pupil_its_data_were_made_with():
    pytest.importorskip("pycolmap")
    import pycolmap
    from rpp.calib import models as M
    rng = np.random.default_rng(3)
    E_true = {"RL": [0.0033, 0.0069, 0.0062], "RR": [-0.0088, -0.0087, -0.0068]}
    images = []
    for b in range(4):
        for k in range(4):
            for eye in HJ.EYES:
                p = np.asarray(M.load_camera(eye[0], eye[1])["params"], float)
                from scipy.spatial.transform import Rotation
                R, t = Rotation.from_rotvec(rng.normal(0, 0.3, 3)).as_matrix(), rng.normal(0, 0.3, 3)
                Xc = np.c_[rng.uniform(-1.2, 1.2, (150, 2)), np.ones(150)] * rng.uniform(0.8, 4.0, (150, 1))
                cam = pycolmap.Camera(model="THIN_PRISM_FISHEYE", width=5120, height=3840, params=p)
                xy = np.asarray(cam.img_from_cam(HJ.apply_pupil(Xc, E_true.get(eye))), float) + rng.normal(0, 0.2, (150, 2))
                ok = (xy[:, 0] > 0) & (xy[:, 0] < 5120) & (xy[:, 1] > 0) & (xy[:, 1] < 3840)
                images.append({"block": f"b{b}", "eye": eye, "name": f"{eye}_{b}_{k}", "T": rng.uniform(-30, 5), "sol": 500.0 + b,
                               "scale": 1.0, "R": R, "t": t, "X": ((Xc - t) @ R)[ok], "xy": xy[ok], "model": cam.model,
                               "width": 5120, "height": 3840, "E_label": E_true.get(eye)})
    data = {"images": images, "start": {e: np.asarray(M.load_camera(e[0], e[1])["params"], float) for e in HJ.EYES},
            "blocks": ["b0", "b1", "b2", "b3"]}
    cost = {}
    for f in (0.0, 1.0):
        j = HJ.run_joint(data, verbose=False, pupil={"RL": f, "RR": f})
        cost[f] = sum(float(np.sum(HJ.huber_cost(HJ.image_system(im, j["law"])["r"]))) for im in j["images"])
        if f == 1.0:
            assert j["stats"]["rms_px"] < 0.5
            assert all(im["E"] is None for im in j["images"] if im["eye"] in ("FL", "FR"))
    assert cost[1.0] < 0.85 * cost[0.0]            # (the free poses, f and k1 take up much of a wrong E: the test has modest power)


# ------------------------------------------------------------------------------------------- the label models
def _label(C, yaw, scale=1.0, half_pixel=True, E=(0.0, 0.0, 0.0)):
    """A Navcam-like label CAHVORE in RNAV, looking down at the deck; ``scale``: the product's downsample."""
    A = np.array([np.cos(yaw) * 0.8, np.sin(yaw) * 0.8, 0.6])
    A /= np.linalg.norm(A)
    Hd = np.cross(A, [0.0, 0.0, -1.0]); Hd /= np.linalg.norm(Hd)
    Vd = np.cross(A, Hd)
    H, V = 2950.0 * Hd + 2559.5 * A, 2950.0 * Vd + 1919.5 * A
    m = CameraModel(np.asarray(C, float), A, H, V, A.copy(), np.array([0.0, 0.01, 0.0]), np.asarray(E, float), 2, 0.0, 5120, 3840)
    if scale != 1.0:
        if half_pixel:                                    # the SIS: H' = (H + A / 2) s - A / 2
            H2, V2 = (m.H + 0.5 * A) * scale - 0.5 * A, (m.V + 0.5 * A) * scale - 0.5 * A
        else:
            H2, V2 = m.H * scale, m.V * scale
        m = CameraModel(m.C, A, H2, V2, m.O, m.R, m.E, 2, 0.0, int(5120 * scale), int(3840 * scale))
    return dict(m.to_label_dict(precision=14), width=m.width, height=m.height)


def test_the_label_models_alone_give_the_bar():
    P = F.survey_nav_m(list(F.RIGID) + list(F.BAR))
    frames, pairs, dets = [], [], []
    for i, s in enumerate((1.0, 0.5)):
        cL, cR = _label([0.75, -0.21, -1.95], 2.9 + 0.1 * i, s), _label([0.75, 0.21, -1.95], 2.9 + 0.1 * i, s)
        for eye, cm in (("L", cL), ("R", cR)):
            stem = f"N{eye}F_{i}"
            frames.append({"stem": stem, "eye": eye, "scale": s, "cm": cm, "sclk_key": str(i), "T": -20.0, "pred": {}})
            m = CameraModel.from_label(cm, cm["width"], cm["height"])
            for k, X in P.items():
                uv = m.project(X[None])[0]
                if np.all(np.isfinite(uv)):
                    xf, yf = F.native_to_full(uv, s)
                    dets.append({"image": stem, "target": k, "x_full": xf, "y_full": yf})
        pairs.append({"pair": str(i), "station": f"S{i}", "sol": 100 + i, "stem_L": f"NLF_{i}", "stem_R": f"NRF_{i}", "bar_mm": 909.5})
    rows = F.label_bar_rows(frames, pairs, dets)
    assert len(rows) == 2
    for r in rows:
        assert r["bar_mm"] == pytest.approx(909.902, abs=0.01) and abs(r["tri_scale_ppm"]) < 5 and r["tri_shape_rms_mm"] < 0.01
    s = T.label_bar_summary(rows * 2, pairs * 2)          # (four rows: the summary needs three)
    assert s["label"]["mean_mm"] == pytest.approx(909.902, abs=0.01)
    assert s["label_minus_model"]["mean_mm"] == pytest.approx(0.402, abs=0.01)
    assert set(s["label_by_scale"]) == {"1", "0.5"}


def test_half_pixel_terms_found_and_found_missing():
    def frames(half):
        out = []
        for i in range(8):
            for s in (1.0, 0.5, 0.25):
                cm = _label([0.75, -0.21, -1.95], 2.9 + 0.01 * i, s, half_pixel=half)
                out.append({"stem": f"f{i}_{s}", "eye": "L", "scale": s, "cm": cm, "sclk_key": str(i), "T": -30.0 + 5 * i})
        return out
    ok, bad = F.label_half_pixel(frames(True)), F.label_half_pixel(frames(False))
    assert ok["verdict"] == "included" and bad["verdict"] == "missing"
    by = {e["scale_coarse"]: e for e in bad["same_exposure"]}
    assert by[0.5]["d_hc_px"] == pytest.approx(0.5, abs=1e-6) and by[0.25]["d_hc_px"] == pytest.approx(1.5, abs=1e-6)
    assert all(abs(e["d_hc_px"]) < 1e-6 for e in ok["same_exposure"])
    assert {e["verdict"] for e in bad["by_temperature"]} == {"missing"} and {e["verdict"] for e in ok["by_temperature"]} == {"included"}


def test_the_navcam_ray_origin_table():
    P = F.survey_nav_m(["TDF1", "AFT1"])
    cm = _label([0.75, -0.21, -1.95], 2.9, E=(4e-7, 0.0, 0.0))
    fr = [{"stem": "a", "eye": "L", "scale": 1.0, "cm": cm, "pred": {"TDF1": [1, 1], "AFT1": [1, 1]}}]
    t = F.navcam_pupil_table(fr, [1.0, 5.0])
    assert t["focal_px"] == pytest.approx(2950.0, rel=1e-3)
    g = {(r["e0_mm"], r["field_angle_deg"]): r for r in t["grid"]}
    th = np.radians(40.0)
    assert g[(1.0, 40.0)]["origin_shift_mm"] == pytest.approx(th / np.sin(th) - 1.0)
    assert g[(5.0, 40.0)]["image_px_at_1.5m"] == pytest.approx(2950.0 * 5e-3 * (th / np.sin(th) - 1.0) * np.sin(th) / 1.5, rel=1e-3)
    assert g[(5.0, 40.0)]["image_px_at_1.5m"] == pytest.approx(5.0 * g[(1.0, 40.0)]["image_px_at_1.5m"])
    tg = {r["target"]: r for r in t["targets"]}
    C = np.array([0.75, -0.21, -1.95])
    assert tg["TDF1"]["range_m"] == pytest.approx(np.linalg.norm(P["TDF1"] - C)) and tg["TDF1"]["frames"] == 1
    assert tg["TDF1"]["image_px_per_mm_e0"] > 0 and t["label_E"]["E_m"][0] == pytest.approx(4e-7)
    assert abs(t["label_E"]["origin_shift_mm"]["60 deg"]) < 1e-3          # the flight labels' E: nothing


# ------------------------------------------------------------------------------------------- the tables
def test_the_mastcam_z_baseline_by_zoom():
    rows = T.zcam_baseline_rows({34: 243.03, 63: 244.37, 110: 242.62})
    by = {r["zoom"]: r for r in rows}
    assert len(rows) == 7 and by[26]["joint_mm"] is None
    assert by[63]["expected_mm"] == pytest.approx(244.05) and by[63]["joint_minus_expected_mm"] == pytest.approx(0.32)
    assert by[110]["expected_mm"] == pytest.approx(243.30) and by[110]["joint_minus_expected_mm"] == pytest.approx(-0.68)
    assert by[34]["joint_minus_label_ppm"] == pytest.approx(1e6 * (243.03 / 243.31 - 1))


def test_a_zoom_baseline_is_set_along_its_direction(tmp_path):
    f = tmp_path / "M2020_ZCAM063_focus_model.json"
    f.write_text(json.dumps({"rig": {"t_sensor_from_ref": [-0.244, 0.003, 0.004], "baseline_m": 0.24405}}))
    assert T.set_zoom_baseline(tmp_path, 63, 244.05)
    rig = json.loads(f.read_text())["rig"]
    t = np.array(rig["t_sensor_from_ref"])
    assert np.linalg.norm(t) == pytest.approx(0.24405) and rig["baseline_m"] == pytest.approx(0.24405)
    assert np.allclose(t / np.linalg.norm(t), np.array([-0.244, 0.003, 0.004]) / np.linalg.norm([-0.244, 0.003, 0.004]))
    assert not T.set_zoom_baseline(tmp_path, 110, 243.3)


def test_e0_summary_takes_the_larger_sd():
    s = T.e0_summary({"nav_e0": {"e0_mm": 3.0, "sd_mm": 0.2, "observations": 900, "near_m": 3.0}, "final_cost": 1000.0},
                     {"final_cost": 1008.0})
    assert s["dchi2"] == pytest.approx(16.0) and s["sd_profile_mm"] == pytest.approx(0.75)
    assert s["sd_mm"] == pytest.approx(0.75) and s["z"] == pytest.approx(4.0)
    assert T.e0_summary({}, {})["z"] is None


def test_the_gauge_row_tells_a_gauge_from_a_measured_term():
    full = {"NL.cx": {"value": [2560.0], "sd": None}, "NR.cx": {"value": [2561.0], "sd": None},
            "NL.fx": {"value": [2956.0], "sd": None}, "NL.p2": {"value": [1e-4], "sd": None}}
    held = {"NL.cx": {"value": [2561.0], "sd": None}, "NR.cx": {"value": [2562.0], "sd": None},
            "NL.fx": {"value": [2956.01], "sd": None}, "NL.p2": {"value": [2e-4], "sd": None}}
    sd = {"NL.fx": [0.1], "NL.cx": [0.01]}
    jf = {"final_cost": 5000.0, "variance_factor": 1.0, "n_obs": 100000}
    g = T.gauge_row("cx_plus", held, full, sd, {"final_cost": 5001.0}, jf, pf3.compare)
    assert g["dchi2"] == pytest.approx(2.0) and g["verdict"].startswith("gauge") and g["others_over_2"] == 0
    assert "NL.cx +1.000" in g["partners"] and "NR.cx +1.000" in g["partners"] and g["worst_other"] == "NL.fx"
    m = T.gauge_row("cx_plus", held, full, sd, {"final_cost": 5400.0}, jf, pf3.compare)
    assert m["verdict"].startswith("measured")
    held["NL.fx"]["value"] = [2957.0]
    assert "other terms move" in T.gauge_row("cx_plus", held, full, sd, {"final_cost": 5001.0}, jf, pf3.compare)["verdict"]


def test_the_second_gauge_start_moves_both_eyes(tmp_path):
    src = Path(pf3.__file__).resolve().parents[2] / "rpp" / "data" / "cmods"
    dst = T.shifted_cx_start(src, tmp_path / "s", 1.0)
    for e in ("L", "R"):
        a = json.loads((src / f"M2020_N{e}_fisheye_tangential.json").read_text())
        b = json.loads((dst / f"M2020_N{e}_fisheye_tangential.json").read_text())
        i = a["param_names"].index("cx")
        assert b["params"][i] == pytest.approx(a["params"][i] + 1.0)
        assert [x for k, x in enumerate(b["params"]) if k != i] == [x for k, x in enumerate(a["params"]) if k != i]


# ------------------------------------------------------------------------------------------- the chain
def test_the_final_tests_are_a_step_made_again_on_a_new_final_loop():
    assert pf3.STEPS.index("finaltests") == pf3.STEPS.index("bartest") + 1 and pf3.STEPS[-1] == "report"
    i = pf3.STEPS.index
    assert i("errors") < i("zooms") < i("tests") < i("nztest") < i("budget")      # the zooms first; the budget after the jackknife
    assert "finaltests" in pf3.AFTER_LOOP and set(pf3.AFTER_LOOP) == set(pf3.STEPS[pf3.STEPS.index("gauge"):])
    assert pf3.STEPS.index("gauge") == pf3.STEPS.index("loop") + 1 and set(pf3.FUNCS) == set(pf3.STEPS)
    a = pf3.parser().parse_args([])
    assert a.final_tests == ["test8", "test9", "test10", "test11", "test12", "test13"] and a.zbase_zooms == [63, 110]
    assert set(T.FINAL_TESTS) == set(a.final_tests)
    pf3.parser().parse_args(["--redo", "test7", "test13"])          # (test7 could not be made again before)


def test_the_loops_extra_held_terms():
    from rpp_studies.calibration import tied
    assert tuple(tied.HOLD_DEFAULT) == pf3.NAV_HOLD_DEFAULT
    a = pf3.parser().parse_args([])
    assert pf3._hold_args(a) == []
    a = pf3.parser().parse_args(["--loop-hold", "G_NL_cx"])
    assert pf3._hold_args(a) == ["--hold", *pf3.NAV_HOLD_DEFAULT, "G_NL_cx"]
    assert T._sub_argv(a, Path("o"), Path("s"))[-2:] == ["--loop-hold", "G_NL_cx"]


def test_the_zoom_joints_models_are_gathered(tmp_path):
    a = pf3.parser().parse_args(["--out", str(tmp_path), "--tests", "none"])
    r = pf3.Run(a)
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "M2020_NL_fisheye_tangential.json").write_text("{}")
    (tmp_path / "final" / "M2020_ZCAM034_focus_model.json").write_text('{"rig": {"baseline_m": 0.2430}}')
    (tmp_path / "final" / "M2020_ZCAM063_focus_model.json").write_text('{"rig": {"baseline_m": 0.2440}}')
    z = tmp_path / "Z034_held" / "zcam_joint"
    z.mkdir(parents=True)
    (z / "M2020_ZCAM034_focus_model.json").write_text('{"rig": {"baseline_m": 0.2431}}')
    r.status["zooms"] = {"ladder": {"exit": 0}, "34": {"state": "done", "chosen": "held", "held": {"folder": str(tmp_path / "Z034_held")}},
                         "63": {"state": "failed", "chosen": "held", "held": {"folder": str(tmp_path / "Z063_held")}}}
    assert pf3.gather_zooms(r) == 1
    fz = tmp_path / "final_zooms"
    assert pf3._zoom_baseline_mm(fz, 34) == 243.1 and pf3._zoom_baseline_mm(fz, 63) == 244.0
    assert (fz / "M2020_NL_fisheye_tangential.json").is_file()
    assert T.Tests(r).final_z == fz


def test_final_lines_of_the_report(tmp_path):
    (tmp_path / "diff_bar_label.json").write_text(json.dumps({
        "label": {"mean_mm": 908.2, "used": 40, "minus_survey_ppm": -1868.0, "station_jackknife_sd_ppm": 120.0},
        "model": {"minus_survey_ppm": -150.0}, "label_minus_model": {"mean_mm": -1.56, "used": 38},
        "half_pixel": {"verdict": "included"}}))
    (tmp_path / "navcam_e0.json").write_text(json.dumps({"e0_mm": 2.5, "sd_mm": 0.8, "sd_formal_mm": 0.2, "sd_profile_mm": 0.8,
                                                        "z": 3.1, "observations": 4000, "near_m": 3.0, "deck_worst_z": 0.7}))
    (tmp_path / "navcam_pupil.json").write_text(json.dumps({"deck_joint_e0_mm": 2.5, "targets": [
        {"target": "AFT1", "image_px_per_mm_e0": 0.05, "range_m": 1.9, "field_angle_deg": 44.0}]}))
    L = "\n".join(T._final_lines(tmp_path))
    assert "908.200 mm over 40 pairs" in L and "label - model -1.560 mm" in L and "included" in L
    assert "2.50 mm, sd 0.80 mm" in L and "z 3.1" in L and "+0.125 px" in L and "gauge.csv` (not made yet)" in L


def test_the_pupil_test_reads_the_runs_by_cost(monkeypatch):
    pytest.importorskip("pycolmap")
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_hazjoint import synthetic
    data, _ = synthetic(np.random.default_rng(5), n_blocks=3, per_block=4, n_pts=80)
    for im in data["images"]:
        im["E_label"] = [0.003, 0.0, 0.0] if im["eye"][0] == "R" else [1e-8, 0.0, 0.0]
    monkeypatch.setattr(HJ, "collect", lambda blocks, model="cahv_ba": data)
    res = HJ.pupil_test({}, factors=(0.0, 1.0))
    assert res["best_factor"] == 0.0 and res["rows"][0]["dchi2_vs_0"] == 0.0 and res["rows"][1]["dchi2_vs_0"] > 0
    e = res["rows"][1]["eyes"]
    assert e["RL"]["pupil_shift_mm_45deg"] == pytest.approx(3.0 * (np.pi / 4 / np.sin(np.pi / 4) - 1.0)) and e["FL"]["factor"] == 0.0


def test_the_budget_takes_the_block_jackknife(tmp_path):
    a = pf3.parser().parse_args(["--out", str(tmp_path), "--tests", "none"])
    r = pf3.Run(a)
    src = Path(pf3.__file__).resolve().parents[2] / "rpp" / "data" / "cmods"
    pf3._copy_models(src, tmp_path / "final")
    (tmp_path / "datum.json").write_text(json.dumps(pf3.datum_cov(np.eye(3) * 500.0, np.full((3, 3), 0.15))))
    r.status["final_loop"] = 1
    assert pf3.jackknife_sd_of(r) is None
    (tmp_path / "tests_L3").mkdir()
    (tmp_path / "tests_L3" / "jackknife.json").write_text(json.dumps({"sd": {"NL.fx": [0.5], "N_rig.rotvec_mdeg": [1.0, 2.0, 3.0], "x": [None]}}))
    assert pf3.jackknife_sd_of(r)["file"].endswith("jackknife.json")
    pf3.step_budget(r)
    rows = {q["name"]: q for q in json.loads((tmp_path / "budget.json").read_text())}
    assert rows["NL.fx"]["stat"][0] >= 0.5 and rows["N_rig.rotvec_mdeg"]["stat"] == [1.0, 2.0, 3.0]


def test_the_2_dec_site_zooms_and_exclusion():
    """Christian, 2 Dec 2026: the sites' Mastcam-Z zooms (none left without one) and the sol 474 sub-frame."""
    from rpp.pipeline import shipped_exclusions
    z = {k: v["zcam"] for k, v in json.loads((Path(pf3.__file__).resolve().parents[2] / "rpp" / "data" / "sites.json").read_text(encoding="utf-8"))["sites"].items()}
    assert all(z.values())
    assert 26 in z["chal_rocks"] and z["artuby_ridge"] == [34, 63, 110] and z["delta_front_ascent"] == [63]
    assert z["observation_mountain"] == z["tenby_berea"] == z["wild_basin_lake"] == z["witch_hazel_hill"] == [34, 110]
    assert z["hans_amundsen_workspace"] == [63, 110] and z["pico_turquino"] == [48, 110] and z["rio_chiquito"] == [34, 110]
    assert z["vingeanne"] == [34] and z["groloy"] == [34] and z["van_zyl_overlook"] == [110] and z["van_zyl_overlook_huge"] == [110]
    assert any(e.startswith("ZL0_0474_0709011650_943RAD_N0260756ZCAM03389") for e in shipped_exclusions())


def test_the_less_significant_of_two_sliding_terms_is_held():
    """Christian, 2 Dec 2026: "if you find gauge effects, then hold the less significant variable"."""
    cx = {"dchi2": 3.0, "dof": 1, "dbic": 3.0 - 12.0}
    p2 = {"dchi2": 9.0, "dof": 2, "dbic": 9.0 - 24.0}
    d = T.gauge_decision(cx, p2)
    assert d["held"] == "cx" and d["hold"] == ["G_NL_cx", "G_NR_cx"]                # 3.0 against 4.5 per held term
    d = T.gauge_decision(dict(cx, dchi2=30.0, dbic=18.0), p2)
    assert d["held"] == "p2" and d["hold"] == ["G_NL_p2", "G_NR_p2"] and "cx 30.0, measured" in d["why"]
    d = T.gauge_decision(dict(cx, dchi2=30.0, dbic=18.0), dict(p2, dchi2=900.0, dbic=876.0))
    assert d["hold"] == [] and d["why"].startswith("no gauge")
    assert T.gauge_decision(None, None)["hold"] == []


def test_the_gauge_step_holds_the_term_and_goes_on(tmp_path, monkeypatch):
    a = pf3.parser().parse_args(["--out", str(tmp_path), "--max-loops", "3"])
    r = pf3.Run(a)
    r.status["final_loop"] = 3
    r.status["loops"] = {"3": {"compare": {"converged": False}}}
    seen = {}

    class FakeTests:
        def __init__(self, run): self.out = run.out / "tests"
        def gauge_test(self, sub="T12", jk=None):
            return {"rows": [], "decision": {"hold": ["G_NL_cx", "G_NR_cx"], "why": "cx is the less significant", "held": "cx"}}
    monkeypatch.setattr(pf3, "_tests", lambda run: FakeTests(run))
    monkeypatch.setattr(pf3, "step_loop", lambda run: seen.update(loops=run.a.max_loops + run.status["extra_loops"],
                                                                   hold=pf3._hold_args(run.a)))
    pf3.step_gauge(r)
    assert seen == {"loops": 5, "hold": ["--hold", *pf3.NAV_HOLD_DEFAULT, "G_NL_cx", "G_NR_cx"]}
    assert json.loads((tmp_path / "gauge.json").read_text())["decision"]["held"] == "cx"
    r2 = pf3.Run(pf3.parser().parse_args(["--out", str(tmp_path)]))                 # a later start keeps the hold
    assert r2.a.loop_hold == ["G_NL_cx", "G_NR_cx"]
    seen.clear(); pf3.step_gauge(r2)
    assert seen == {}                                                               # decided once
    # a converged loop: no test
    r3 = pf3.Run(pf3.parser().parse_args(["--out", str(tmp_path / "b")]))
    r3.status.update(final_loop=2, loops={"2": {"compare": {"converged": True}}})
    pf3.step_gauge(r3)
    assert "gauge" not in r3.status and not (tmp_path / "b" / "gauge.json").exists()


def test_tests_pick_runs_only_the_named_tests(tmp_path):
    """1.1.1 (Christian, 4 Dec 2026: stop the refits after the jackknife): --tests-pick runs the named tests alone; the
    others are neither run nor marked, so a later run without it would still do them."""
    a = pf3.parser().parse_args(["--out", str(tmp_path), "--tests-pick", "test2", "test8"])
    r = pf3.Run(a)
    t = T.Tests(r)
    ran = []
    for k in ("test1", "test2", "test8", "test13"):
        setattr(t, f"step_{k}", (lambda k_: (lambda: ran.append(k_)))(k))
    for k in ("test1", "test2", "test8", "test13"):
        t.run(k)
    assert ran == ["test2", "test8"]
    assert not t.done("test1") and not t.done("test13")
    assert pf3.parser().parse_args([]).tests_pick is None
