"""z118: repeat-frame image scale for the Mastcam-Z backlash states."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
spec = importlib.util.spec_from_file_location("zrs", Path(__file__).resolve().parents[1] / "scripts" / "dev" / "pf3" / "zcam_repeat_scale.py")
zrs = importlib.util.module_from_spec(spec)
sys.modules["zrs"] = zrs
spec.loader.exec_module(zrs)


def _texture(h=900, w=1200, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((h // 8, w // 8)).astype(np.float32)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    img += 0.3 * rng.random((h, w)).astype(np.float32)
    return np.clip(255 * (img - img.min()) / np.ptp(img), 0, 255).astype(np.uint8)


def test_image_scale_recovers_a_half_percent_zoom(tmp_path):
    a = _texture()
    s = 1.0052                                   # the 63 mm high/low step
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.02, s)
    M[:, 2] += (3.0, -2.0)                       # a small pointing difference
    b = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(str(tmp_path / "a.png"), a)
    cv2.imwrite(str(tmp_path / "b.png"), b)
    r = zrs.image_scale(str(tmp_path / "a.png"), str(tmp_path / "b.png"))
    assert r is not None
    assert 1e6 * (r["scale"] - 1) == pytest.approx(5200, abs=150)


def test_candidate_pairs_same_spot_and_pointing():
    R = np.eye(3)
    def row(seq, sol, C=(0, 0, 0), v=(0, 0, 1)):
        return {"block": "b", "eye": "L", "zoom": 63, "sequence": seq, "sol": sol, "C": np.array(C, float),
                "v": np.array(v, float), "image": "", "label_f": 8580.0, "focus": 2052}
    rows = [row("ZCAM1", 1), row("ZCAM2", 2), row("ZCAM3", 3, C=(1, 0, 0)), row("ZCAM4", 4, v=(0, 0.1, 1))]
    p = zrs.candidate_pairs(rows, 0.05, 0.3, 3)
    assert {(a["sequence"], b["sequence"]) for a, b, _ in p} == {("ZCAM1", "ZCAM2")}


def test_law_hold_compare_flags_a_sequence(tmp_path):
    spec2 = importlib.util.spec_from_file_location("zlh", Path(__file__).resolve().parents[1] / "scripts" / "dev" / "pf3" / "zcam_law_hold_compare.py")
    zlh = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(zlh)
    def run(d, med_rock):
        d.mkdir()
        seqs = [{"block": "rockytop", "sequence": "ZCAM08530", "sol": 507, "eye": "ZL063", "state": "regular", "observations": 9000,
                 "median_px": med_rock, "rms_px": 2 * med_rock, "p95_px": 4 * med_rock},
                {"block": "hippo", "sequence": "ZCAM09993", "sol": 1949, "eye": "ZL063", "state": "backlash", "observations": 30000,
                 "median_px": 0.21, "rms_px": 0.4, "p95_px": 0.8}]
        (d / "zcam_joint.json").write_text(json.dumps({"zcam": {"sequences": seqs, "zcam_median_px": 0.22, "zcam_rms_px": 0.4,
                                                                  "zcam_p95_px": 0.8}, "final_cost": 1.0, "residuals": {},
                                                         "sequence_offsets": [{"block": "rockytop", "sequence": "ZCAM08530", "sol": 507,
                                                                               "eye": "ZL063", "ppm": 5300.0}]}), encoding="utf-8")
        return d
    rec = zlh.compare(run(tmp_path / "f", 0.20), run(tmp_path / "h", 0.60), tmp_path / "o")
    assert [r["sequence"] for r in rec["flagged"]] == ["ZCAM08530"]
    assert rec["flagged"][0]["free_offset_ppm"] == 5300.0
