"""z99: the pointing-split models recover a known RSM zero offset and a known mounting rotation (synthetic)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ps", Path(__file__).resolve().parents[1] / "scripts" / "dev" / "pf3" / "pointing_split.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

CHAIN = {"params": {"Q_L_rotvec_rad": [0.0, 0.0, 0.0], "Q_R_rotvec_rad": [0.0, 0.01, 0.0]}}


def _rows(n=200, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        eye = "LR"[i % 2]
        az, el = rng.uniform(0, 2 * np.pi), rng.uniform(np.radians(20), np.radians(80))
        R = ps.Rz(az) @ ps.Ry(el)                      # any rotation for the RNAV axes
        rows.append({"eye": eye, "az": az, "el": el, "T": -20.0, "sol": i // 4,
                     "ax": ps.axes_in_camera(CHAIN, eye, az, el, R)})
    return rows


def test_joint_zero_found_and_beats_a_constant():
    rows = _rows()
    y = np.concatenate([r["ax"]["az"] * 80.0 + np.array([30.0, -20.0, 5.0]) for r in rows])   # 80 mdeg azimuth zero + mount
    y += np.random.default_rng(2).normal(0, 3, len(y))
    p, names, _ = ps.fit(rows, y, "joints")
    assert abs(dict(zip(names, p))["az_zero"] - 80.0) < 3
    groups = np.array([r["sol"] for r in rows])
    cv_c = ps.robust_sd(ps.cross_validate(rows, y, "head+eye", groups))
    cv_j = ps.robust_sd(ps.cross_validate(rows, y, "joints", groups))
    assert cv_j < 0.3 * cv_c


def test_constant_mount_needs_no_joint_terms():
    rows = _rows()
    y = np.concatenate([np.array([40.0, 15.0, -40.0]) for _ in rows]) + np.random.default_rng(3).normal(0, 3, 3 * len(rows))
    groups = np.array([r["sol"] for r in rows])
    assert ps.robust_sd(ps.cross_validate(rows, y, "eye", groups)) < 4.0
