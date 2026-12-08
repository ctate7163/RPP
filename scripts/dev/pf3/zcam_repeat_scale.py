"""Mastcam-Z backlash states from repeat frames: the image scale between two frames taken from the same spot with the
same pointing and zoom (z118).

Christian, 8 Dec 2026: "how can we judge ZCAM08530/08538 and really know if it is better on the high or low state? can
we comb through all the aligned blocks to find other instances?"

Two frames of one eye at one zoom, taken from the same rover position (prior camera centers within --max-shift-m)
with the same pointing (view directions within --max-angle-deg), see the same scene with no parallax.  The frame-to-
frame mapping is then a similarity about the image center, and its scale is the ratio of the two focal lengths,
measured from the pixels alone - no block, no law, no gauge, no block scale.  The low backlash state is shorter than
the high state by the zoom's step (pf3: about -0.81 % at 34 mm, -0.71 % at 48, -0.52 % at 63, -0.55 % at 79), so a
pair in the same state shows a scale of about 0 and a pair in different states shows about the step.  The focus
difference between the frames is taken out with the label models' focal ratio (state-independent).

For each block (<root>/<block>/colmap/project.json and processed/images_png8) every such pair of frames from two
different sequences or sols is measured (SIFT, ratio test, RANSAC similarity), up to --per-pair frame pairs per pair
of sequences.  The pairs are compared with the states the low-backlash lists give, per eye:
  agree        data and labels both say same state, or both say different states with the right sign
  DISAGREE     the data put the pair one step apart where the labels say same, or the reverse, or the wrong sign
  unclear      the scale is between (more than --tol of a step from both)
Writes repeat_pairs.csv (every frame pair), sequence_pairs.csv (one row per pair of sequences and eye), report.md.

    python scripts/dev/pf3/zcam_repeat_scale.py --root D:\\rover_blocks_f3 ^
        --found D:\\rover_blocks_f3\\zcam_low_backlash_found.csv --pf3 D:\\rover_blocks_f3\\camera_analysis\\pf3 ^
        --out D:\\rover_blocks_f3\\camera_analysis\\zcam_repeat_scale_20261208
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

STEP_DEFAULT_PPM = {26: -8000.0, 34: -8232.0, 48: -7136.0, 63: -5319.0, 79: -5475.0, 100: -5500.0}   # low vs high
SINGLE_STATE = (110,)


def steps_from_pf3(pf3: Optional[Path]) -> Dict[Tuple[str, int], float]:
    """{(eye "L"/"R", zoom): step ppm} from the pf3 zoom joints' opposite_states (low relative to high)."""
    out: Dict[Tuple[str, int], float] = {}
    if not pf3:
        return out
    for f in sorted(Path(pf3).glob("Z*_held/zcam_joint.json")):
        try:
            st = (json.loads(f.read_text(encoding="utf-8")).get("opposite_states") or {}).get("steps_ppm") or {}
        except (OSError, ValueError):
            continue
        for g, v in st.items():
            if v is not None:
                out[(g[1], int(g[2:5]))] = float(v)
    return out


def view_dir(R) -> np.ndarray:
    return np.asarray(R, float)[2]


def frame_rows(block: Path) -> List[Dict[str, Any]]:
    pj = block / "colmap" / "project.json"
    if not pj.is_file():
        return []
    rows = []
    for im in json.loads(pj.read_text(encoding="utf-8")).get("images", []):
        g = str(im.get("camera_group") or "")
        if not g.startswith("Z") or im.get("prior_C") is None or im.get("prior_R_w2c") is None:
            continue
        try:
            zoom = int(g[2:5])
        except ValueError:
            continue
        lf = im.get("label_f_px")
        lf = lf[0] if isinstance(lf, (list, tuple)) else lf
        rows.append({"block": block.name, "eye": g[1], "zoom": zoom, "group": g, "name": im.get("name"),
                     "stem": im.get("stem"), "sequence": im.get("sequence"), "sol": im.get("sol"),
                     "camera_group": g, "focus": im.get("focus_count"), "label_f": lf,
                     "C": np.asarray(im["prior_C"], float), "v": view_dir(im["prior_R_w2c"]),
                     "image": str(block / "processed" / "images_png8" / str(im.get("name")))})
    return rows


def candidate_pairs(rows, max_shift_m: float, max_angle_deg: float, per_pair: int):
    """Pairs of frames (same eye, zoom; different sequence or sol; same spot and pointing), the best aligned
    ``per_pair`` for each pair of sequences."""
    cos_max = math.cos(math.radians(max_angle_deg))
    by = defaultdict(list)
    for r in rows:
        if r["zoom"] not in SINGLE_STATE:
            by[(r["block"], r["eye"], r["zoom"])].append(r)
    out = []
    for key, rs in by.items():
        best = defaultdict(list)
        for a, b in itertools.combinations(rs, 2):
            if (a["sequence"], a["sol"]) == (b["sequence"], b["sol"]):
                continue
            if np.linalg.norm(a["C"] - b["C"]) > max_shift_m:
                continue
            c = float(np.dot(a["v"], b["v"]) / (np.linalg.norm(a["v"]) * np.linalg.norm(b["v"])))
            if c < cos_max:
                continue
            if (a["sol"], a["sequence"]) > (b["sol"], b["sequence"]):
                a, b = b, a
            best[(a["sequence"], a["sol"], b["sequence"], b["sol"])].append((c, a, b))
        for k, lst in best.items():
            lst.sort(key=lambda t: -t[0])
            out += [(a, b, math.degrees(math.acos(min(1.0, c)))) for c, a, b in lst[:per_pair]]
    return out


def image_scale(path_a: str, path_b: str, n_features: int = 6000) -> Optional[Dict[str, float]]:
    """Scale, rotation and shift of the similarity mapping frame A onto frame B (SIFT, ratio 0.75, RANSAC 1.5 px):
    scale = f_B / f_A for frames from one spot.  None when too few matches."""
    import cv2
    a = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return None
    sift = cv2.SIFT_create(nfeatures=n_features)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 30:
        return None
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    ca = np.array([a.shape[1] / 2.0, a.shape[0] / 2.0], np.float32)
    cb = np.array([b.shape[1] / 2.0, b.shape[0] / 2.0], np.float32)
    M, inl = cv2.estimateAffinePartial2D(pa - ca, pb - cb, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                         maxIters=5000, confidence=0.999)
    if M is None or inl is None or int(inl.sum()) < 25:
        return None
    k = inl.ravel().astype(bool)
    # refine on the inliers by least squares (closed form for a similarity)
    A, B = (pa - ca)[k].astype(float), (pb - cb)[k].astype(float)
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    sxx = (A0 ** 2).sum()
    a_ = ((A0 * B0).sum()) / sxx                                    # s cos
    b_ = ((A0[:, 0] * B0[:, 1] - A0[:, 1] * B0[:, 0]).sum()) / sxx    # s sin
    s = math.hypot(a_, b_)
    pred = np.column_stack([a_ * A0[:, 0] - b_ * A0[:, 1], b_ * A0[:, 0] + a_ * A0[:, 1]]) + mb
    res = np.linalg.norm(pred - B, axis=1)
    r_max = float(np.sqrt((A ** 2).sum(1)).max())
    sd_s = float(res.std() / math.sqrt(max(sxx, 1e-9)))              # the scale's sd from the residuals
    return {"scale": s, "rot_deg": math.degrees(math.atan2(b_, a_)), "inliers": int(k.sum()), "matches": len(good),
            "rms_px": float(np.sqrt((res ** 2).mean())), "sd_ppm": 1e6 * sd_s, "radius_px": r_max}


def _measure(job):
    a, b, ang = job
    r = image_scale(a["image"], b["image"])
    return a, b, ang, r


def run(root: Path, found: Optional[Path], pf3: Optional[Path], out: Path, max_shift_m: float = 0.05,
        max_angle_deg: float = 0.3, per_pair: int = 3, tol: float = 0.35, workers: int = 6, blocks: Sequence[str] = ()) -> Dict[str, Any]:
    from rpp.sfm.backlash import is_low_backlash, load_low_backlash
    out.mkdir(parents=True, exist_ok=True)
    lst = load_low_backlash(None, found)
    steps = steps_from_pf3(pf3)
    rows: List[Dict[str, Any]] = []
    for b in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("mars2020_")):
        if blocks and not any(x in b.name for x in blocks):
            continue
        rows += frame_rows(b)
    for r in rows:
        r["state"] = "low" if is_low_backlash(r, lst) else "high"
    jobs = candidate_pairs(rows, max_shift_m, max_angle_deg, per_pair)
    print(f"repeat scale: {len(rows)} Mastcam-Z frames, {len(jobs)} frame pairs to measure", flush=True)
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a, b, ang, r in ex.map(_measure, jobs, chunksize=4):
            if not r:
                continue
            raw = 1e6 * (r["scale"] - 1.0)
            lab = 1e6 * (float(b["label_f"]) / float(a["label_f"]) - 1.0) if a.get("label_f") and b.get("label_f") else 0.0
            step = steps.get((a["eye"], a["zoom"]), STEP_DEFAULT_PPM.get(a["zoom"]))
            res.append({"block": a["block"], "eye": a["eye"], "zoom": a["zoom"], "seq_a": a["sequence"], "sol_a": a["sol"],
                        "state_a": a["state"], "focus_a": a["focus"], "seq_b": b["sequence"], "sol_b": b["sol"],
                        "state_b": b["state"], "focus_b": b["focus"], "angle_deg": round(ang, 3),
                        "shift_m": round(float(np.linalg.norm(a["C"] - b["C"])), 3), "scale_ppm": raw,
                        "focus_ppm": lab, "ppm": raw - lab, "sd_ppm": r["sd_ppm"], "inliers": r["inliers"],
                        "rms_px": r["rms_px"], "rot_deg": r["rot_deg"], "step_ppm": step,
                        "name_a": a["name"], "name_b": b["name"]})
    cols = list(res[0].keys()) if res else ["block"]
    with open(out / "repeat_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(res)
    # one row per pair of sequences and eye: the median over its frame pairs
    grp = defaultdict(list)
    for r in res:
        grp[(r["block"], r["eye"], r["zoom"], r["seq_a"], r["sol_a"], r["state_a"], r["seq_b"], r["sol_b"], r["state_b"])].append(r)
    seq_rows = []
    for k, rs in sorted(grp.items()):
        ppm = float(np.median([r["ppm"] for r in rs]))
        step = rs[0]["step_ppm"]
        expect = {"same": 0.0, "b_low": step, "b_high": -step}       # f_B / f_A - 1 for each relation
        lab = "same" if k[5] == k[8] else ("b_low" if k[8] == "low" else "b_high")
        data = min(expect, key=lambda e: abs(ppm - expect[e]))
        near = abs(ppm - expect[data]) <= tol * abs(step)
        verdict = "agree" if (near and data == lab) else ("DISAGREE" if near else "unclear")
        seq_rows.append({"block": k[0], "eye": k[1], "zoom": k[2], "seq_a": k[3], "sol_a": k[4], "state_a": k[5],
                         "seq_b": k[6], "sol_b": k[7], "state_b": k[8], "frame_pairs": len(rs), "ppm": round(ppm),
                         "spread_ppm": round(float(np.ptp([r["ppm"] for r in rs]))) if len(rs) > 1 else None,
                         "step_ppm": round(step), "labels_say": lab, "data_say": data if near else "between",
                         "verdict": verdict})
    if seq_rows:
        with open(out / "sequence_pairs.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(seq_rows[0].keys()))
            w.writeheader()
            w.writerows(seq_rows)
    n = defaultdict(int)
    for r in seq_rows:
        n[r["verdict"]] += 1
    same = [r["ppm"] for r in seq_rows if r["verdict"] == "agree" and r["labels_say"] == "same"]
    lines = ["# Mastcam-Z backlash states from repeat frames", "",
             f"{len(rows)} frames; {len(res)} frame pairs measured; {len(seq_rows)} pairs of sequences (per eye): "
             + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + ".", "",
             "ppm = f_B / f_A - 1 from the image scale, the label models' focus ratio taken out.  Same state: about 0; "
             "B in the low state and A high: about the step (negative); the reverse: minus the step.", ""]
    if same:
        lines += [f"Same-state pairs that agree: median |ppm| {np.median(np.abs(same)):.0f}, 90 % within {np.percentile(np.abs(same), 90):.0f} "
                  "(the measurement's own scatter, focus and temperature included).", ""]
    for v in ("DISAGREE", "unclear"):
        rs = [r for r in seq_rows if r["verdict"] == v]
        if not rs:
            continue
        lines += [f"## {v} ({len(rs)})", "", "| block | eye | zoom | A (sol, state) | B (sol, state) | frame pairs | ppm | step | labels | data |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['block']} | {r['eye']} | {r['zoom']} | {r['seq_a']} ({r['sol_a']}, {r['state_a']}) | {r['seq_b']} ({r['sol_b']}, "
                  f"{r['state_b']}) | {r['frame_pairs']} | {r['ppm']:+d} | {r['step_ppm']:+d} | {r['labels_say']} | {r['data_say']} |" for r in rs]
        lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"frames": len(rows), "frame_pairs": len(res), "sequence_pairs": len(seq_rows), "verdicts": dict(n)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--found", type=Path, default=None, help="the found list (default: the package list alone)")
    ap.add_argument("--pf3", type=Path, default=None, help="the pf3 folder: the state steps of its zoom joints")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-shift-m", type=float, default=0.05)
    ap.add_argument("--max-angle-deg", type=float, default=0.3)
    ap.add_argument("--per-pair", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.35, help="a verdict needs the scale within this share of a step")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--blocks", nargs="*", default=[], help="only blocks whose folder name holds one of these")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.root, a.found, a.pf3, a.out, a.max_shift_m, a.max_angle_deg, a.per_pair, a.tol, a.workers, a.blocks)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
