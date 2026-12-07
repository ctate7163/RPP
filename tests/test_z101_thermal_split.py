"""z101: the thermal split's rotation + principal-point fit separates the two on full-field points, and the fixed-effects
slope recovers a known within-group temperature slope."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ts", Path(__file__).resolve().parents[1] / "scripts" / "dev" / "pf3" / "thermal_split.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


class Pinhole:
    width, height = 5120, 3840

    def img_from_cam(self, X):
        X = np.asarray(X, float)
        return np.stack([2305 * X[:, 0] / X[:, 2] + 2560, 2305 * X[:, 1] / X[:, 2] + 1920], 1)


def test_rotation_and_shift_separate_over_the_full_field():
    rng = np.random.default_rng(0)
    cam = Pinhole()
    uv = np.stack([rng.uniform(0, 5120, 800), rng.uniform(0, 3840, 800)], 1)
    d = rng.uniform(3, 30, 800)
    Xc = np.c_[(uv - [2560, 1920]) / 2305, np.ones(800)] * d[:, None]
    R, C = np.eye(3), np.zeros(3)
    w_true, s_true = np.array([15.0, -25.0, 10.0]), np.array([0.8, -0.5])
    Rt = ts.Rv(w_true * ts.MDEG)
    obs = cam.img_from_cam(Xc @ Rt.T) + s_true + rng.normal(0, 0.2, (800, 2))
    w, s, rms, sd = ts.fit_rot_shift(cam, R, C, Xc, obs)
    assert np.allclose(w, w_true, atol=3.0) and np.allclose(s, s_true, atol=0.15), (w, s, sd)


def test_fixed_effects_slope():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 10)
    T = rng.uniform(-40, -5, len(g))
    y = 50.0 * rng.normal(size=30)[g] + 0.5 * T + rng.normal(0, 2, len(g))      # big group offsets, slope 0.5
    r = ts.fe_slope(y, T, g)
    assert abs(r["slope"] - 0.5) < 3 * r["se"] + 0.05
