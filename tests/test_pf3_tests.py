"""1.1.0 (Christian, 1 Dec 2026): pf3's six tests for paper 2 - the statistics, the season, the temperature split,
the perturbed start, the bar, and pf3's new steps."""
import json

import numpy as np

from rpp_studies.calibration import pf3_tests as T


def test_statistics():
    assert abs(T.delta_chi2(110.0, 100.0, 2.0) - 10.0) < 1e-12
    assert abs(T.delta_bic(20.0, 2, 1000) - (20.0 - 2 * np.log(1000))) < 1e-12 and T.delta_bic(5.0, 1, None) is None
    x = [1.0, 2.0, 3.0, 4.0]
    assert abs(T.jackknife_sd(x) - np.sqrt(3 / 4 * np.sum((np.array(x) - 2.5) ** 2))) < 1e-12
    names = [f"b{i}" for i in range(12)]
    g = T.groups_of(names, 6)
    assert sorted(sum(g, [])) == sorted(names) and len(g) == 6 and g == T.groups_of(names, 6)


def test_mars_season():
    assert abs(T.mars_ls_deg(0) - 5.2) < 1.5                      # landing, 18 Feb 2021: L_s about 5
    one_year = 668.6
    assert abs(((T.mars_ls_deg(one_year) - T.mars_ls_deg(0) + 180) % 360) - 180) < 2.0


def test_temperature_split_recovers_within_and_between():
    rng = np.random.default_rng(2)
    rows = []
    for b in range(10):
        tb = rng.uniform(-45, 5)
        for k in range(6):
            T_ = tb + rng.uniform(-4, 4)
            for eye in ("NL", "NR"):
                ppm = 30.0 * (T_ - tb) + 58.0 * (tb + 20.0) + rng.normal(0, 8)
                rows.append({"eye": eye, "block": f"b{b}", "T": T_, "sol": 100 + 150 * b, "lmst_h": 12.0, "n": 10, "ppm": ppm})
    r = T.temperature_test(rows)
    e = r["NL"]
    assert abs(e["alpha_within_ppm"] - 30.0) < 3 and abs(e["alpha_between_ppm"] - 58.0) < 4
    assert e["dchi2_split_vs_single"] > 10 and "L_s (sin, cos)" in e["terms"] and e["jk_sd_within"] > 0


def test_temperature_rows_from_a_joint():
    res = {"T0_degC": -20.0, "NL": {"fx_ppm_per_degC": 40.0}, "NR": {"fx_ppm_per_degC": 42.0},
           "diagnostics": {"cameras": [{"eye": "NL", "scape": "a", "T": -10.0, "dfx_ppm": 5.0, "images": 4, "sol": 10, "lmst_h": 11.0},
                                       {"eye": "NR", "scape": "a", "T": -30.0, "dfx_ppm": -3.0, "images": 4}]}}
    rows = T.temperature_rows(res)
    assert len(rows) == 2 and abs(rows[0]["ppm"] - (5.0 + 400.0)) < 1e-9 and abs(rows[1]["ppm"] - (-3.0 - 420.0)) < 1e-9


def test_perturbed_start(tmp_path):
    src = tmp_path / "L0"
    src.mkdir()
    cam = {"model": "THIN_PRISM_FISHEYE", "width": 5120, "height": 3840, "param_names": ["fx", "fy", "cx"], "params": [3000.0, 3000.0, 2560.0],
           "thermal": {"T0_degC": -20.0, "fx_ppm_per_degC": 40.0, "fy_ppm_per_degC": 40.0, "k1_per_degC": -1e-5}}
    for e in ("L", "R"):
        (src / f"M2020_N{e}_fisheye_tangential.json").write_text(json.dumps(cam))
    (src / "M2020_N_rig.json").write_text(json.dumps({"R_sensor_from_ref": np.eye(3).tolist(), "rotvec_rad": [0, 0, 0],
                                                      "t_sensor_from_ref_m": [-0.4236, 0, 0], "baseline_m": 0.4236}))
    d = T.perturbed_start(src, tmp_path / "P")
    L = json.loads((d / "M2020_NL_fisheye_tangential.json").read_text())
    R = json.loads((d / "M2020_NR_fisheye_tangential.json").read_text())
    rig = json.loads((d / "M2020_N_rig.json").read_text())
    assert abs(L["params"][0] - 3000 * (1 + 5e-4)) < 1e-9 and abs(R["params"][0] - 3000 * (1 - 5e-4)) < 1e-9
    assert L["thermal"]["fx_ppm_per_degC"] == 50.0 and R["thermal"]["fx_ppm_per_degC"] == 30.0
    assert abs(rig["baseline_m"] - 0.4239) < 1e-9 and abs(np.degrees(rig["rotvec_rad"][0]) * 1e3 - 10.0) < 1e-6


def test_bar_summary():
    rng = np.random.default_rng(4)
    rows = [{"bar_mm": 909.90 + 0.3 + rng.normal(0, 0.2), "station": f"S{i % 7}", "rig_rms": 0.5, "sol": i} for i in range(60)]
    rows += [{"bar_mm": 925.0, "station": "S1", "rig_rms": 0.5}, {"bar_mm": 909.0, "station": "S2", "rig_rms": 3.0}, {"bar_mm": ""}]
    s = T.bar_summary(rows)
    assert s["pairs"] == 61 and s["used"] == 60 and abs(s["minus_survey_mm"] - 0.3) < 0.1 and s["station_jackknife_sd_mm"] > 0


def test_pf3_has_the_test_steps_and_stops_after():
    from rpp_studies.calibration import pf3
    assert pf3.STEPS.index("tests") > pf3.STEPS.index("errors") and pf3.STEPS.index("nztest") > pf3.STEPS.index("zooms")
    assert pf3.STEPS.index("bartest") > pf3.STEPS.index("budget") and pf3.STEPS[-1] == "report"
    a = pf3.parser().parse_args(["--stop-after", "loop", "--tests", "none", "--t3-start", "f2=D:/x"])
    assert a.stop_after == "loop" and a.tests == "none" and a.t3_start == ["f2=D:/x"] and a.jk_groups == 6
    argv = T._sub_argv(a, __import__("pathlib").Path("o"), __import__("pathlib").Path("s"))
    assert "--stop-after" in argv and "--no-deck-start" in argv and argv[argv.index("--tests") + 1] == "none"


def test_zcam_thermal_fit_recovers_a_slope_and_judges_noise():
    import numpy as np
    from rpp_studies.calibration import pf3_tests as PT
    rng = np.random.default_rng(3)
    T_of = {f"b{i}": float(t) for i, t in enumerate(np.linspace(-40, 10, 8))}
    pools = []
    for b, t in T_of.items():
        for k in range(3):
            pools.append({"eye": "ZL", "block": b, "observations": 5000, "dfx_ppm": 4.0 * t + rng.normal(0, 5), "dfy_ppm": rng.normal(0, 5),
                          "dcx_px": rng.normal(0, 0.05), "dcy_px": 0.01 * t + rng.normal(0, 0.02)})
    pools.append({"eye": "ZL", "block": "b0", "observations": 9e9, "dfx_ppm": 1e5, "weak": True})
    rows = {r["term"]: r for r in PT.zcam_thermal_fit(pools, T_of)}
    fx = rows["focal length (ppm/degC)"]
    assert abs(fx["slope"] - 4.0) < 0.3 and fx["z"] > 10 and fx["blocks"] == 8 and fx["pools"] == 24
    assert rows["focal length y (ppm/degC)"]["z"] < 3
    assert abs(rows["principal point y (px/degC)"]["slope"] - 0.01) < 0.002
    assert PT.zcam_block_temperatures({"rigs": [{"block": "a", "T_optics_degC": -3.0}, {"block": "c", "T_optics_degC": None}], "x": 1}) == {"a": -3.0}
    assert PT.zcam_thermal_fit(pools[:3], T_of)[0]["slope"] is None
