"""1.1.4 (12 Dec 2026): the deck target discs on their surveyed positions; the high-gain antenna at its label's pose."""
import json

import numpy as np
import pytest

from rover_photogrammetry.ibr import rover_model as RM

pytestmark = pytest.mark.skipif(not RM.available(), reason="no rover model file")


def _targets():
    pts = json.loads(RM.FILE.with_name("rover_vf_points.json").read_text(encoding="utf-8"))["points"]
    return {k: np.asarray(v["rnav_m"], float) - np.asarray(RM.RNAV_OF_RMECH_M) for k, v in pts.items() if "target" in v["kind"]}


def test_target_discs_sit_on_the_surveyed_positions():
    RM._cache.clear()
    V, F, P, meta = RM.load_with_parts(None)
    rec = meta["fiducial_discs"]
    assert set(rec) == {"AFT1", "RPFA1", "RPFA2", "TDF1", "TDF2", "TDF3", "TDF4"}
    assert np.allclose(rec["RPFA2"]["moved_mm"][1], 13.7, atol=0.2) and rec["RPFA2"]["moved_mm"][0] < -11.0   # the two that were off
    assert np.allclose(rec["RPFA1"]["moved_mm"], [0.0, 3.6, 7.5], atol=0.2)
    assert 8.0 < rec["AFT1"]["moved_mm"][0] < 12.0               # Christian: "~4 mm toward the front", then "another 5mm"
    X = V[np.unique(F[P == meta["parts"].index("body")])]
    eye = np.asarray(RM.FIDUCIAL_EYE_M)
    for name, t in _targets().items():                           # from the mast the disc's center lies on its target
        if name in RM.FIDUCIAL_BY_EYE_M:                         # set by eye on the frames
            continue
        d = np.linalg.norm(X - t, axis=1)
        rim = X[(d > 0.018) & (d < 0.030)]
        assert len(rim) >= 16, name
        c = rim.mean(axis=0)
        a, b = c - eye, t - eye
        ang = np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        assert ang < 1.0e-3, (name, ang)                         # 1 mrad: 3 Navcam pixels at full size


def test_discs_can_be_left_as_nasa_has_them(monkeypatch):
    monkeypatch.setattr(RM, "FIDUCIAL_DISCS", False)
    RM._cache.clear()
    try:
        assert "fiducial_discs" not in RM.load_with_parts(None)[3]
    finally:
        RM._cache.clear()


def test_antenna_at_the_parked_label_is_the_model_and_turns_with_another():
    assert RM.HGA_FILE.is_file()
    RM._cache.clear()
    V, F, P, meta = RM.load_with_parts(None)
    ai = meta["parts"].index("antenna")
    vi = np.unique(F[P == ai])
    assert not RM.hga_label_differs(RM.HGA_PARKED_LABEL_DEG) and not RM.hga_label_differs(None)
    assert not RM.hga_label_differs((65.2, -45.1)) and RM.hga_label_differs((95.0, -45.0))
    same = RM.apply_moves(V, F, P, meta, {RM.HGA_GROUP: list(RM.HGA_PARKED_LABEL_DEG)})
    assert np.abs(same - V).max() < 1e-6
    turned = RM.apply_moves(V, F, P, meta, {RM.HGA_GROUP: [95.0, -45.0]})
    other = np.setdiff1d(np.arange(len(V)), vi)
    assert np.abs(turned[other] - V[other]).max() == 0.0          # nothing but the antenna
    mv = np.linalg.norm(turned[vi] - V[vi], axis=1)
    assert (mv < 1e-6).sum() > 200 and mv.max() > 0.05           # the base stays, the dish goes round
    # about the gimbal's vertical axis: heights kept, distances from the axis kept
    m = mv > 1e-6
    ax = np.asarray(RM.HGA_AXIS_XY_M)
    assert np.abs(turned[vi][m][:, 2] - V[vi][m][:, 2]).max() < 1e-6
    assert np.abs(np.linalg.norm(turned[vi][m][:, :2] - ax, axis=1) - np.linalg.norm(V[vi][m][:, :2] - ax, axis=1)).max() < 1e-6


def test_frame_state_reads_the_antenna():
    from rover_photogrammetry.ibr.frame_state import state_from_label
    lab = {"HGA_ARTICULATION_STATE": {"ARTICULATION_DEVICE_ANGLE_NAME": ["AZIMUTH", "ELEVATION"],
                                      "ARTICULATION_DEVICE_ANGLE": [1.13444, -0.784997]}}
    st = state_from_label(lab)
    assert np.allclose(st["hga_deg"], [65.0, -45.0], atol=0.05)
