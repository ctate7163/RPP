"""1.1.3: the deck targets' self-survey (scripts/dev/pf3/deck_self_survey.py) on a synthetic deck: a target whose survey
value is off is found when it is left free; the vicarious-fiducial filter drops a point the two eyes do not agree on."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("deck_self_survey", ROOT / "scripts" / "dev" / "pf3" / "deck_self_survey.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rot(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _camera(C, target, f_px=2950.0):
    """A pinhole looking from C (m) at ``target``: f(X m, w mdeg, shift mm) -> px, as the script's projectors."""
    z = (np.asarray(target, float) - C) / np.linalg.norm(np.asarray(target, float) - C)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    R0 = np.array([x, np.cross(z, x), z])

    def f(X, w, shift_mm=None):
        Rn = _rot(np.asarray(w, float) * np.radians(1e-3)) @ R0
        Cn = C if shift_mm is None else C + R0.T @ (np.asarray(shift_mm, float) * 1e-3)
        p = (np.asarray(X, float) - Cn) @ Rn.T
        return f_px * p[:, :2] / p[:, 2:3] + np.array([2560.0, 1920.0])
    return f


def _deck(m, rng, truth_mm, n_images=60, noise_px=0.1, eye_bias=None):
    images = []
    for i in range(n_images):
        az = rng.uniform(0, 2 * np.pi)
        C = np.array([0.4 * np.cos(az), 0.4 * np.sin(az), -1.9]) + rng.normal(0, 0.02, 3)       # the head, 1.9 m up (z down)
        f = _camera(C, truth_mm.mean(0) * 1e-3 + rng.normal(0, 0.05, 3))
        idx = np.sort(rng.choice(len(truth_mm), size=min(len(truth_mm), 5), replace=False))
        obs = f(truth_mm[idx] * 1e-3, np.zeros(3)) + rng.normal(0, noise_px, (len(idx), 2))
        eye = "L" if i % 2 == 0 else "R"
        if eye_bias is not None:
            for a, t in enumerate(idx):
                if t == eye_bias[0]:
                    obs[a] += np.array(eye_bias[1]) * (1 if eye == "L" else -1)
        f_off = _camera(C + rng.normal(0, 0.002, 3), truth_mm.mean(0) * 1e-3)                    # a start pose a little off
        im = m.Image(f"IMG{i:03d}", eye, 100 + i // 3, -20.0, f_off, idx, obs)
        images.append(im)
    return images


def test_a_target_left_free_shows_its_survey_error():
    m = _mod()
    rng = np.random.default_rng(7)
    truth = np.array([[600.0, -230.0, 0.0], [520.0, 0.0, 0.0], [380.0, -380.0, 0.0], [-320.0, 455.0, -80.0],
                      [-460.0, 505.0, -170.0], [-940.0, 500.0, -290.0]])
    survey = truth.copy()
    survey[5] += [1.6, -0.5, -0.7]                       # the last target's survey value is off: the truth is (-1.6, +0.5, +0.7) from it
    images = _deck(m, rng, truth)
    m.start_poses(images, survey)
    sig = np.tile([0.15, 0.15, 0.30], (6, 1))
    sig[5] *= 2
    names = [f"T{i}" for i in range(6)]
    prior = m.one_solution(images, names, survey, sig, survey, "prior", log=lambda s: None)
    free_sig = sig.copy()
    free_sig[5] = np.inf
    free = m.one_solution(images, names, survey, free_sig, prior["_X"], "free", log=lambda s: None)
    sh = np.array(free["targets"]["T5"]["shift_mm"])
    assert sh == pytest.approx([-1.6, 0.5, 0.7], abs=0.25)
    assert max(free["targets"]["T5"]["sd_mm"]) < 0.3
    # at its prior the target moves only part of the way, and by several of its sigmas
    shp = np.array(prior["targets"]["T5"]["shift_mm"])
    assert 0.1 < abs(shp[0]) < abs(sh[0]) and np.sign(shp[0]) == np.sign(sh[0])
    # the others, free one at a time, stay near their survey values
    s2 = sig.copy()
    s2[0] = np.inf
    f0 = m.one_solution(images, names, survey, s2, prior["_X"], "free T0", log=lambda s: None)
    assert np.abs(f0["targets"]["T0"]["shift_mm"]).max() < 0.5


def test_similarity_fit_takes_out_scale_rotation_and_shift():
    m = _mod()
    rng = np.random.default_rng(1)
    A = rng.normal(0, 300, (6, 3))
    B = 1.0005 * (A @ _rot([0.001, -0.002, 0.0015]).T) + [1.0, -2.0, 0.5]
    d, ppm = m.similarity_fit(A, B)
    assert ppm == pytest.approx(-499.75, abs=0.5) and np.abs(d).max() < 1e-6
    B[2] += [0.4, 0.0, -0.3]                             # one point's shape error stays in its residual
    d, _ = m.similarity_fit(A, B)
    r = np.sqrt((d ** 2).sum(1))
    assert int(np.argmax(r)) == 2 and 0.25 < r[2] < 0.55


def test_vf_filter_drops_a_point_the_eyes_do_not_agree_on():
    m = _mod()
    good = {"sd_mm": [0.2, 0.3, 0.6], "residuals": {"n": 30, "sols": 20, "median_px": 0.5, "eye_difference_px": [0.1, -0.2],
                                                   "se_L_px": [0.1, 0.1], "se_R_px": [0.1, 0.1]}}
    assert m.vf_verdict(good) == []
    eyes = {"sd_mm": [0.2, 0.3, 0.6], "residuals": dict(good["residuals"], eye_difference_px=[0.8, 0.1])}
    assert any("NL - NR +0.80" in w for w in m.vf_verdict(eyes))
    hard = {"sd_mm": [0.2, 0.3, 0.6], "residuals": dict(good["residuals"], eye_difference_px=[0.1, -1.3], se_L_px=[0.5, 0.5], se_R_px=[0.5, 0.5])}
    assert m.vf_verdict(hard)                                                  # over 1 px whatever its se
    assert any("detections" in w for w in m.vf_verdict({"sd_mm": [0.1] * 3, "residuals": dict(good["residuals"], n=4, sols=3)}))
    assert any("median residual" in w for w in m.vf_verdict({"sd_mm": [0.1] * 3, "residuals": dict(good["residuals"], median_px=1.9)}))
    assert any(w.startswith("sd ") for w in m.vf_verdict({"sd_mm": [0.2, 0.3, 1.4], "residuals": good["residuals"]}))
