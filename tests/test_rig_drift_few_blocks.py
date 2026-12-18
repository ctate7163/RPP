"""1.1.5.dev30 (18 Dec 2026): make_figures stopped with KeyError 'Q2' when the block root held one finished block."""
import math

from rpp_studies.calibration import fit as F


def _row(sol, T=-20.0):
    return {"block": f"b{sol}", "epoch": "N", "sol": float(sol), "T": T, "images": 50, "sols": None,
            "pitch_mdeg": 1.0, "yaw_mdeg": 2.0, "roll_mdeg": 3.0,
            "sd_pitch_mdeg": 1.0, "sd_yaw_mdeg": 1.0, "sd_roll_mdeg": 1.0}


def test_wls_tau_too_few_rows_has_the_fit_keys():
    import numpy as np
    r = F.wls_tau(np.array([1.0]), np.ones((1, 3)), np.array([1.0]))
    assert math.isnan(r["Q2"]) and r["dof"] == -2 and r["n_used"] == 1


def test_fit_rig_drift_one_block_gives_no_knot_and_no_error():
    d = F.fit_rig_drift([_row(100)], knot_sol="free")
    assert d["model"] == "linear" and "knot_sol" not in d and math.isnan(d["pitch_Q2"])
