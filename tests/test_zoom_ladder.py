"""1.1.0: the Seitah ladder from the block's latest alignment - each frame's focal fitted on held points - and its
ratios for the next 48, 79 and 100 mm joints."""
import json

import numpy as np

from rpp_studies.calibration import zoom_ladder as Z


def test_fit_frame_recovers_a_focal_scale_and_a_small_rotation():
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-30, 30, 200), rng.uniform(-10, 10, 200), rng.uniform(80, 300, 200)]
    f0, c = 10000.0, np.array([824.0, 600.0])

    def project(Xc, s):
        return (f0 * (1 + s)) * Xc[:, :2] / Xc[:, 2:3] + c
    s_true, w_true = 0.006, np.array([0.0004, -0.0002, 0.0003])
    uv = project(X @ Z._rot(w_true).T, s_true) + rng.normal(0, 0.2, (200, 2))
    r = Z.fit_frame(X, uv, np.eye(3), np.zeros(3), project)
    assert abs(r["s"] - s_true) < 2e-4 and r["rms_px"] < 0.4 and np.isfinite(r["sd_s"])


def test_ladder_ratios_and_the_newest_file(tmp_path, monkeypatch):
    gaps = {"ZL048": {"high": 1.010, "low": 1.0020}, "ZR079": {"high": 1.006, "low": 1.0}, "ZL034": {"high": 1.01, "low": 1.0},
            "ZL100": {"high": 1.0, "low": 1.0}}
    r = Z.ladder_ratios(gaps)
    assert set(r) == {"ZL048", "ZR079"} and abs(r["ZR079"] - 1.006) < 1e-9          # 34 mm not a ladder zoom; no gap: out
    d = tmp_path / "camera_analysis" / "zoom_ladder_seitah_20261201"
    d.mkdir(parents=True)
    (d / "ladder.json").write_text(json.dumps({"ratios": r}))
    monkeypatch.delenv("RPP_ZCAM_LADDER", raising=False)
    assert Z.newest_ladder(tmp_path) == d / "ladder.json"
    monkeypatch.setenv("RPP_ZCAM_LADDER", "none")
    assert Z.newest_ladder(tmp_path) is None


def test_the_joint_holds_the_ladders_ratio(tmp_path, monkeypatch):
    from rpp_studies.calibration import ztied
    f = tmp_path / "ladder.json"
    f.write_text(json.dumps({"ratios": {"ZL048": 1.0071, "ZR048": 1.0068}}))
    monkeypatch.setenv("RPP_ZCAM_LADDER", str(f))
    sg = {"eyes": {"ZL048": {}, "ZR048": {}}, "low_images": {"ZL048": 0, "ZR048": 40}}
    out = ztied.set_ratio_holds(sg, 48, verbose=False)
    assert out == {"ZL048": 1.0071, "ZR048": 1.0068}
    assert "ladder" in sg["eyes"]["ZL048"]["ratio_hold_source"]
