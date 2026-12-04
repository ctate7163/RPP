"""1.1.1 (Christian, 4 Dec 2026): the Navcam rig figure, block joint against deck joint."""
import json

import numpy as np

from rpp_studies.calibration import rig_compare as RC


def _inputs(tmp_path):
    rng = np.random.default_rng(1)
    drift = {"model": "linear+hinge", "sol0": 0.0, "knot_sol": 250.0, "knot_ref": 0.0, "pitch_mdeg_per_sol": 0.0054,
             "yaw_mdeg_per_sol": 0.0047, "roll_mdeg_per_sol": -0.0057, "pitch_early_mdeg_per_sol": 0.029,
             "yaw_early_mdeg_per_sol": -0.029, "hinge_angles": ["pitch", "yaw"]}
    rig = {"drift": drift, "thermal": {"yaw_mdeg_per_degC": -1.04, "sd_yaw_mdeg_per_degC": 0.006}}
    ep = [{"block": f"B{i}", "site": f"s{i % 5}", "sol_median": float(s), "T_median_degC": float(t),
           "pitch_mdeg": float(rng.normal(0, 1)), "yaw_mdeg": float(rng.normal(0, 2)), "roll_mdeg": float(rng.normal(0, 3))}
          for i, (s, t) in enumerate(zip(np.linspace(10, 2000, 20), rng.uniform(-35, -5, 20)))]
    rr = {"blocks": ep, "epochs": ep[::2], "epoch_min_frames": 30}
    sol = np.linspace(15, 2020, 40)
    T = rng.uniform(-35, -5, 40)
    rows = [{"tag": f"S{i:03d}", "sol": float(s), "T": float(t), "pitch_mdeg": 0.3 + 1e-3 * (26 * min(s, 250) + 6 * max(s - 250, 0)),
             "yaw_mdeg": 3 + 1e-3 * (-50 * min(s, 250) + 5 * max(s - 250, 0)) - 1.0 * (t + 20) + float(rng.normal(0, 3)),
             "roll_mdeg": 2 - 6e-3 * s} for i, (s, t) in enumerate(zip(sol, T))]
    kn = lambda a, rb, ra, k: {"knee_sol": 250.0, "a_mdeg": a, "rate_before": rb, "se_before": 1.0, "rate_after": ra,  # noqa: E731
                                "se_after": 0.2, "per_degC": k, "se_per_degC": 0.05}
    deck = {"rows": rows, "angles": {"pitch": {"left_out": []}, "yaw": {"left_out": ["S003"]}, "roll": {"left_out": []}},
            "law_candidate": {"pitch": kn(0.3, 26, 6, 0.05), "yaw": kn(3, -50, 5, -1.0),
                              "roll": {"a_mdeg": 2, "rate": -6, "se": 0.8, "per_degC": 0.1}}}
    n = tmp_path / "pf3" / "N6"
    (n / "navcam_joint").mkdir(parents=True)
    (tmp_path / "pf3" / "D6").mkdir()
    (n / "navcam_joint" / "M2020_N_rig.json").write_text(json.dumps(rig))
    (n / "rig_residuals.json").write_text(json.dumps(rr))
    (tmp_path / "pf3" / "D6" / "all_rig.json").write_text(json.dumps(deck))
    return n


def test_the_figure_finds_its_inputs_and_returns_the_caption_numbers(tmp_path):
    n = _inputs(tmp_path)
    assert RC.find_inputs(tmp_path) is None
    f = RC.find_inputs(n / "navcam_joint")
    assert f is not None and f["deck"].name == "all_rig.json"
    out = tmp_path / "fig.png"
    assert RC.main([str(n), "--out", str(out)]) == 0
    assert out.is_file() and out.stat().st_size > 10000
    st = json.loads(out.with_suffix(".json").read_text())
    assert st["counts"]["deck_stations"] == 40 and st["counts"]["block_epochs"] == 10
    assert abs(st["yaw_per_degC"]["deck_all_stations"] + 1.0) < 0.3          # the deck line fitted to every station
    assert st["pitch"]["deck_before"] == 26 and st["yaw"]["n_deck_out"] == 1
