"""Mask run 4, "sharp" (1.1.1): the arms' plans and commands, and the summary from per-frame audits (no torch)."""
import csv
import json
from pathlib import Path

import pytest

from rpp_studies.mask_training import sharp as S


def test_the_arms_start_where_they_should(tmp_path):
    a0 = S.arm_plan("A0", {})
    a1 = S.arm_plan("A1", {})
    assert a0["init"] is None and a0["quad"] == 0 and a0["lovasz"] == 0.0
    assert a1["lovasz"] == S.LOVASZ_W and a1["quad"] == 0
    with pytest.raises(RuntimeError):
        S.arm_plan("B0", {})
    b1 = S.arm_plan("B1", {"A0": "a0.pt", "A1": "a1.pt"})
    assert b1["init"] == "a1.pt" and b1["quad"] == S.QUAD_LIMIT and b1["lr"] == S.QUAD_LR and b1["epochs"] == S.QUAD_EPOCHS
    cmd = S.train_command(b1, tmp_path / "data", tmp_path, tmp_path / "geometry.csv", "t.txt", tmp_path / "x.txt", 4, 2, 6)
    s = " ".join(cmd)
    assert "--init-from a1.pt" in s and f"--quad-split-above {S.QUAD_LIMIT}" in s and "--lovasz" in s
    assert "--sun-geometry" in s and "--accum-steps 2" in s and "--edge-ignore-px 1" in s
    cmd0 = S.train_command(a0, tmp_path / "data", tmp_path, None, None, None)
    assert str(tmp_path / S.BASE_CKPT) in cmd0 and "--lovasz" not in cmd0 and "--quad-split-above" in cmd0


def _audit(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "name", "split", "error_pct", "interior_error_pct", "missed_pct", "false_pct", "width", "height"])
        for i, (n, e, ie, mi, fa, wd) in enumerate(rows):
            w.writerow([i + 1, n, "val", e, ie, mi, fa, wd, int(wd * 0.75)])


def test_the_summary_pairs_arms_by_frame_and_groups_them(tmp_path):
    names = [f"F{i:03d}.png" for i in range(12)]
    ref = [(n, 1.0, 0.5, 0.3, 0.7, 2560 if i % 2 else 1648) for i, n in enumerate(names)]
    arm = [(n, 0.8, 0.5, 0.3, 0.5, 2560 if i % 2 else 1648) for i, n in enumerate(names)]
    _audit(tmp_path / "ref.csv", ref)
    _audit(tmp_path / "arm.csv", arm)
    geo = tmp_path / "geometry.csv"
    with open(geo, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "phase_deg"])
        for i, n in enumerate(names):
            w.writerow([n, 20.0 if i < 4 else 70.0])
    res = S.compare(tmp_path / "arm.csv", tmp_path / "ref.csv", S.read_phase(geo))
    assert res["shared_frames"] == 12
    b = res["groups"]["split"]["boundary"]["paired"]
    assert b["mean"] == pytest.approx(-0.2) and b["better"] == 6
    lines = S.summary_lines({"arm against ref": res})
    assert any("split" in ln and "boundary" in ln for ln in lines)
    assert any(ln.startswith("| phase") for ln in lines)
