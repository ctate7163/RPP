"""pf3, the post-freeze-3 calibration chain (1.1.0; Christian, 1 Dec 2026): the survey datum in closed form, the
parameters of the deck joint and the laws, the loop comparison, the budget, the distortion freedom, the dry run."""
import json
from pathlib import Path

import numpy as np
import pytest

from rpp_studies.calibration import pf3

HERE = Path(__file__).parent
NAMES = ["AFT1", "RPFA1", "RPFA2", "TDF1", "TDF2", "TDF3"]


def _survey():
    from rpp_studies.calibration.fiducials import survey_nav_m
    sv = survey_nav_m(NAMES)
    return np.array([sv[n] for n in NAMES]) * 1e3


def test_datum_closed_form_matches_monte_carlo():
    P = _survey()
    sig = pf3.survey_sigmas(NAMES)
    assert sig[0, 2] == pytest.approx(0.6) and sig[1, 2] == pytest.approx(0.3)      # AFT1 twice the others
    dc = pf3.datum_cov(P, sig)
    mc = pf3.datum_monte_carlo(P, sig, n=20000)
    assert np.allclose(mc.std(0), dc["sd"], rtol=0.05)
    assert 50 < dc["sd"][0] < 2000                    # a scale of some hundred ppm from 0.15-0.6 mm over about a meter


def test_a_pure_scale_of_the_survey_is_recovered():
    P = _survey()
    sig = pf3.survey_sigmas(NAMES)
    w = 1 / (sig ** 2 + pf3.SHAPE_SD_MM ** 2)
    c0 = (P * w).sum(0) / w.sum(0)
    A = pf3.similarity_design(P, c0)
    x_true = np.array([300.0, 0.1, -0.2, 0.05, 0.3, -0.1, 0.2])
    dP = A @ x_true
    W = np.diag(w.ravel())
    x = np.linalg.solve(A.T @ W @ A, A.T @ W @ dP)
    assert np.allclose(x, x_true, atol=1e-8)


def test_propagation_kinds():
    P = _survey()
    dc = pf3.datum_cov(P, pf3.survey_sigmas(NAMES))
    s_len = pf3.propagate("length", 423.53, dc)[0]
    assert s_len == pytest.approx(423.53e-6 * dc["sd"][0])
    pos = pf3.propagate("position", dc["c0_mm"], dc)                    # at the centroid: the translation alone
    assert np.allclose(pos, dc["sd"][4:7])
    far = pf3.propagate("position", np.array(dc["c0_mm"]) + [1000.0, 0, 0], dc)
    assert far[1] > pos[1] and far[2] > pos[2]                          # a lever arm adds the rotation
    assert pf3.propagate("free", [1.0], dc) is None
    assert pf3.thermal_scale_ppm(-20.0) == pytest.approx(-944.0)


def test_deck_params_of_the_16_nov_report():
    rep = json.loads((HERE / "data" / "eod_report_ALL_20261116.json").read_text())
    p = pf3.deck_params(rep)
    assert p["navcam.baseline_mm"]["value"][0] == pytest.approx(423.534, abs=1e-3)
    assert p["navcam.baseline_mm"]["sd"][0] == pytest.approx(0.013, abs=1e-3)
    assert p["fhaz.baseline_mm"]["value"][0] == pytest.approx(249.11, abs=1e-2)
    assert p["mast.angle_scale_el_ppm"]["value"][0] == pytest.approx(312.24, abs=0.01)
    assert len(p["mast.h_x_z_mm"]["value"]) == 2 and p["fhaz.C_FL_mm"]["kind"] == "position"


def test_compare_and_budget():
    rep = json.loads((HERE / "data" / "eod_report_ALL_20261116.json").read_text())
    a = pf3.deck_params(rep)
    b = json.loads(json.dumps(a))
    b["navcam.baseline_mm"]["value"][0] += 0.5 * a["navcam.baseline_mm"]["sd"][0]
    c = pf3.compare(b, a)
    assert not c["converged"] and c["worst_z"] == pytest.approx(0.5, abs=1e-6)
    assert pf3.compare(a, a)["converged"]
    dc = pf3.datum_cov(_survey(), pf3.survey_sigmas(NAMES))
    rows = {r["name"]: r for r in pf3.budget(a, dc, {"noAFT1": b}, previous=a)}
    r = rows["navcam.baseline_mm"]
    assert r["datum"][0] > 0 and r["variant"][0] == pytest.approx(0.5 * a["navcam.baseline_mm"]["sd"][0])
    assert r["total"][0] >= max(r["stat"][0], r["datum"][0]) and r["thermal_systematic"][0] < 0
    assert rows["mast.Q_L_mdeg"]["datum"] == [0.0, 0.0, 0.0]                       # a head-frame rotation: no datum part


def test_law_params_of_the_packaged_models():
    from rpp.paths import package_cmods_dir
    p = pf3.law_params(package_cmods_dir())
    assert "NL.fx" in p and "N_rig.baseline_mm" in p and p["NL.fx"]["sd"]


def test_terms_to_free():
    z = {"distortion": {"tests": [
        {"test": "k2, p1, p2 free (vs the fixed values)", "significant": True, "max_curve_change_px": 0.8},
        {"test": "k2 free (vs the fixed value)", "significant": True, "max_curve_change_px": 0.6},
        {"test": "p1, p2 free (vs the fixed values)", "significant": True, "max_curve_change_px": 0.05},
        {"test": "k1 free (vs the fixed value)", "significant": False, "max_curve_change_px": 0.3}]}}
    assert pf3.terms_to_free(z) == ["k2"]
    assert pf3.terms_to_free(z, edge_px=0.01) == ["k2", "p1", "p2"]
    assert pf3.terms_to_free({"distortion": {"tests": [{"test": "k2 = 0 (both eyes)", "significant": True}]}}) == []


def test_dry_run_builds_the_chain(tmp_path, capsys):
    from rpp.paths import package_cmods_dir
    rc = pf3.main(["--root", str(tmp_path / "root"), "--out", str(tmp_path / "pf3"), "--cmods-from", str(package_cmods_dir()),
                   "--deck-work", str(tmp_path / "eod"), "--dry-run", "--no-wait", "--max-loops", "1", "--zooms", "34"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "--nav-law" in out and "calib navcam" in out.replace('"', "") or "navcam" in out
    st = json.loads((tmp_path / "pf3" / "pf3_status.json").read_text())
    assert st["loops"]["1"]["deck"]["state"] == "done" and st["steps"]["zooms"]["state"] == "done"


def test_figures_take_the_newest_promotion_record_and_a_navcam_joint(tmp_path, monkeypatch):
    """1.1.0 (Christian, 1 Dec 2026: "do not see the ncam temp and tend laws plotted"): the older record named a
    hand-made Navcam package (no joint to plot); the newest record's Navcam joint is taken."""
    from rpp_studies.paper import calib_sources as C
    old, new = tmp_path / "scapes_cmods", tmp_path / "f3" / "cmods_freeze3"
    old.mkdir(); new.mkdir(parents=True)
    (old / "CHANGES.md").write_text("## 20261118-010035 - rig_T set\n"
                                    "  - `M2020_NL_fisheye_tangential.json` aa from `D:\\x\\freeze3_2026-11-15\\cmods_candidate_rigT\\M2020_NL_fisheye_tangential.json`\n")
    (new / "CHANGES.md").write_text("## 20261118-010035 - rig_T set\n"
                                    "  - `M2020_NL_fisheye_tangential.json` aa from `D:\\x\\freeze3_2026-11-15\\cmods_candidate_rigT\\M2020_NL_fisheye_tangential.json`\n"
                                    "## 20261118-210812 - the 18 Nov joint\n"
                                    "  - `M2020_NL_fisheye_tangential.json` bb from `D:\\r\\navcal_tied_20261118_rigT\\navcam_joint\\M2020_NL_fisheye_tangential.json`\n")
    monkeypatch.setenv("RPP_CMODS", str(old))
    monkeypatch.setenv("RPP_FREEZE_ROOT", str(tmp_path / "f3"))
    assert C.cmods_folder() == new
    assert C.promoted_sources(on_disk=False)["navcam"].endswith("navcal_tied_20261118_rigT")
    assert "navcam" not in C.promoted_sources(old, on_disk=False)


def test_a_missing_input_stops_the_real_run_at_preflight(tmp_path):
    """1.1.0 (1 Dec): the first run on data failed every deck step in a second and went on; now the preflight stops it."""
    from rpp.paths import package_cmods_dir
    rc = pf3.main(["--root", str(tmp_path / "root"), "--out", str(tmp_path / "pf3"), "--cmods-from", str(package_cmods_dir()),
                   "--deck-work", str(tmp_path / "eod"), "--no-wait", "--max-loops", "1", "--zooms", "34"])
    assert rc == 1
    st = json.loads((tmp_path / "pf3" / "pf3_status.json").read_text())
    assert st["steps"]["preflight"]["state"].startswith("failed") and "seed" not in st["steps"]
    assert "not there" in (tmp_path / "pf3" / "pf3_log.txt").read_text()


def test_a_failed_deck_joint_ends_the_chain(tmp_path, monkeypatch):
    """A failed loop step raises: no "final" models from an empty loop, no tests on them."""
    from rpp.paths import package_cmods_dir
    monkeypatch.setattr(pf3, "step_preflight", lambda r: None)
    monkeypatch.setitem(pf3.FUNCS, "preflight", lambda r: None)
    monkeypatch.setattr(pf3.Run, "deck_joint", lambda self, *a, **k: None)
    rc = pf3.main(["--root", str(tmp_path / "root"), "--out", str(tmp_path / "pf3"), "--cmods-from", str(package_cmods_dir()),
                   "--deck-work", str(tmp_path / "eod"), "--no-wait", "--max-loops", "2", "--zooms", "34", "--no-deck-start"])
    assert rc == 1
    st = json.loads((tmp_path / "pf3" / "pf3_status.json").read_text())
    assert st["steps"]["loop"]["state"].startswith("failed") and "errors" not in st["steps"] and "tests" not in st["steps"]
    assert st["loops"]["1"]["deck"]["state"] == "failed" and "2" not in st["loops"]


def test_deck_commands_go_through_a_batch_file(tmp_path, monkeypatch):
    """The Windows deck command: cmd /c <file>.cmd, whose lines hold the quoted paths (no quotes nested in one argument)."""
    import os as _os, types
    monkeypatch.setattr(pf3, "os", types.SimpleNamespace(name="nt", getpid=_os.getpid, environ=_os.environ))
    env_bat = tmp_path / "env dir" / "mppp_env.bat"
    env_bat.parent.mkdir()
    env_bat.write_text("@echo off\n")
    a = pf3.parser().parse_args(["--root", str(tmp_path), "--out", str(tmp_path / "pf3"), "--deck-work", str(tmp_path / "eod"),
                                 "--mppp-env", str(env_bat)])
    r = pf3.Run(a)
    cmd, env = r.deck_cmd(r"D:\pkg dir\joint_ba.py", ["--out", r"D:\x y\jr.json"], None)
    assert cmd[:2] == ["cmd", "/c"] and cmd[2].endswith(".cmd") and env == {} and len(cmd) == 3
    body = Path(cmd[2]).read_text(encoding="utf-8")
    assert f'call "{env_bat}"' in body and '\\"' not in body
    assert '"D:\\pkg dir\\joint_ba.py"' in body and "exit /b %errorlevel%" in body


def test_a_missing_deck_environment_falls_back(tmp_path, monkeypatch):
    """1 Dec 15:26: D:\\code\\MPPP is gone (renamed RPP); the deck tree's mppp_env.bat (or RPP's rpp_env.bat) is used."""
    import os as _os, types
    monkeypatch.setattr(pf3, "os", types.SimpleNamespace(name="nt", getpid=_os.getpid, environ=_os.environ))
    home = tmp_path / "MPPP_eod"
    (home / "scripts" / "windows").mkdir(parents=True)
    (home / "scripts" / "windows" / "mppp_env.bat").write_text("@echo off\n")
    a = pf3.parser().parse_args(["--root", str(tmp_path), "--out", str(tmp_path / "pf3"), "--mppp-home", str(home),
                                 "--mppp-env", str(tmp_path / "gone" / "mppp_env.bat")])
    pf3.Run(a)
    assert a.mppp_env == str(home / "scripts" / "windows" / "mppp_env.bat")


def test_a_new_final_loop_makes_the_later_steps_again(tmp_path, monkeypatch):
    """2 Dec 2026: pf3 restarted with --max-loops 6 after loop 3 was final - errors and the first tests were done on
    loop 3's models and would have been skipped (and a test reuses a refit whose folder has its record)."""
    import types
    from rpp_studies.calibration import pf3 as P
    monkeypatch.setattr(P, "run_loop", lambda r, k: k == 5)
    monkeypatch.setattr(P, "_copy_models", lambda src, dst: None)
    monkeypatch.setattr(P, "_need_models", lambda *a_, **k_: None)
    (tmp_path / "tests" / "T1").mkdir(parents=True)
    st = {"steps": {"loop": {"state": "running"}, "errors": {"state": "done"}, "tests": {"state": "running"}},
          "final_loop": 3, "tests": {"jk": {"state": "running"}, "test1": {"state": "done"}}, "loops": {}}
    logs = []
    r = types.SimpleNamespace(status=st, out=tmp_path, save=lambda: None, log=logs.append,
                              a=types.SimpleNamespace(max_loops=6, dry_run=False, cmods_from=str(tmp_path / "none")))
    P.step_loop(r)
    assert r.status["final_loop"] == 5 and "errors" not in r.status["steps"] and "tests" not in r.status
    assert (tmp_path / "tests_L3" / "T1").is_dir() and not (tmp_path / "tests").exists()
    assert any("final loop is now 5" in x for x in logs)
    P.step_loop(r)                                                   # the same final loop again: nothing reset
    assert (tmp_path / "tests_L3").is_dir() and not any(p.name.startswith("tests_L3_") for p in tmp_path.iterdir())


def test_a_restart_with_fewer_loops_keeps_the_final_loop(tmp_path, monkeypatch):
    """4 Dec 2026: pf3_finish restarted pf3 without --max-loops 6; loop 3 became final and the zooms began again."""
    import types
    from rpp_studies.calibration import pf3 as P
    seen = []
    monkeypatch.setattr(P, "run_loop", lambda r, k: seen.append(k) or False)
    monkeypatch.setattr(P, "_copy_models", lambda src, dst: None)
    monkeypatch.setattr(P, "_need_models", lambda *a_, **k_: None)
    (tmp_path / "tests").mkdir()
    st = {"steps": {"loop": {"state": "running"}, "zooms": {"state": "done"}}, "final_loop": 6,
          "zooms": {"34": {"state": "done"}}, "tests": {"jk": {"state": "done"}}, "loops": {}}
    logs = []
    r = types.SimpleNamespace(status=st, out=tmp_path, save=lambda: None, log=logs.append,
                              a=types.SimpleNamespace(max_loops=3, dry_run=False, cmods_from=str(tmp_path / "none")))
    P.step_loop(r)
    assert seen == [1, 2, 3, 4, 5, 6] and r.status["final_loop"] == 6
    assert r.status["steps"]["zooms"]["state"] == "done" and "34" in r.status["zooms"] and "jk" in r.status["tests"]
    assert (tmp_path / "tests").is_dir() and not (tmp_path / "tests_L6").exists()
    assert not any("final loop is now" in x for x in logs)


def test_the_scale_test_start_is_the_rig_scaled(tmp_path):
    import json
    from rpp_studies.calibration import pf3 as P
    f = tmp_path / "M2020_ZCAM063_focus_model.json"
    f.write_text(json.dumps({"rig": {"t_sensor_from_ref": [-0.24, 0.0, -0.01], "baseline_m": 0.24437}}), encoding="utf-8")
    assert P._zoom_baseline_mm(tmp_path, 63) == 244.37
    assert P._scale_zoom_rig(tmp_path, 63, 0.998) == round(244.37 * 0.998, 3)
    d = json.loads(f.read_text(encoding="utf-8"))
    assert abs(d["rig"]["t_sensor_from_ref"][0] + 0.24 * 0.998) < 1e-12 and P._zoom_baseline_mm(tmp_path, 34) is None


def test_the_zoom_joints_run_on_the_freeze_group(tmp_path, monkeypatch):
    """1.1.0 (2 Dec 2026): pf3's Mastcam-Z joints name the freeze's group (zcam34_joint plus zcam_consensus), not the
    calib default (zcam34_joint alone at 34 mm; no group at 26 and 100 mm)."""
    from rpp_studies.calibration import pf3, freeze
    assert pf3.ZOOM_GROUP == freeze.JOINT_GROUP
    import inspect
    src = inspect.getsource(pf3.step_zooms)
    assert src.count('"--group", ZOOM_GROUP') == 4          # 1.1.3: held, free, the scale test and the variants


def test_a_round_off_sd_is_not_judged():
    """4 Dec 2026: the jackknife sd of a held rig component (1.6e-14 mdeg) made the loop line's worst 1.8e14 sd."""
    from rpp_studies.calibration import pf3 as P
    new = {"rot": {"value": [-99.93, 43.5, -54.05]}, "f": {"value": [2956.3]}}
    old = {"rot": {"value": [-99.95, 43.4, -54.06]}, "f": {"value": [2956.2]}}
    c = P.compare(new, old, sd_of={"rot": [0.0, 0.0, 1.589e-14], "f": [0.17]})
    assert c["worst_z"] < 1.0 and c["judged"] == 1


def test_target_sigma_scale_option_keeps_pf3_and_takes_freeze_4s_aft1():
    """1.1.3 (Christian, 8 Dec 2026: "AFT1 should get a sigma of 1.5 mm"): x10 of the survey's 0.15 / 0.15 / 0.30 mm;
    without the option the deck joint's arguments and the datum's sigmas are pf3's (x2)."""
    assert pf3.deck_args() == pf3.DECK_ARGS and pf3.DECK_ARGS[pf3.DECK_ARGS.index("--target-sigma-scale") + 1] == "AFT1=2"
    assert pf3.parse_sigma_scale(None) is None and pf3.parse_sigma_scale(["AFT1=10", "TDF1=2"]) == {"AFT1": 10.0, "TDF1": 2.0}
    a = pf3.deck_args(pf3.FREEZE4_TARGET_SIGMA_SCALE)
    assert a[a.index("--target-sigma-scale") + 1] == "AFT1=10" and len(a) == len(pf3.DECK_ARGS)
    assert pf3.survey_sigmas(["AFT1", "TDF1"]).tolist() == [[0.3, 0.3, 0.6], [0.15, 0.15, 0.3]]
    assert pf3.survey_sigmas(["AFT1", "TDF1"], scale=pf3.FREEZE4_TARGET_SIGMA_SCALE).tolist() == [[1.5, 1.5, 3.0], [0.15, 0.15, 0.3]]
    with pytest.raises(SystemExit):
        pf3.parse_sigma_scale(["AFT1=0"])
