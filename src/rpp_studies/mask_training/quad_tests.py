"""
The quadrant tests of the mask experiment's run 2 (1.1.0; Christian, 2 Dec 2026: "Prepare a new set of tests that measures
how much Quadrant masking helps").  Pure arithmetic on the audits' per-frame rows (frame_audit.csv): each arm against
its reference on the same held-out frames, by the group the quadrant rule puts a frame in.

Groups for a limit L (the long side, px): "split" - frames over L, run as four quadrants (5120 px Navcam and Hazcam
frames at L = 4000; the 2560 px ones too at L = 2000); "not split" - the control (Mastcam-Z, small products), which the
rule leaves as they were: a trained arm should not get worse there.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

METRICS = ("boundary", "interior", "error", "missed", "false")


def arm_rows(csv_path) -> Dict[str, Dict[str, float]]:
    """{frame: {"boundary", "interior", "error", "missed", "false" (% of pixels), "long" (px)}} of an audit's held-out
    rows (every row when the file has no split column value "val")."""
    p = Path(csv_path)
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    val = [r for r in rows if r.get("split") == "val"] or rows
    out: Dict[str, Dict[str, float]] = {}
    for r in val:
        try:
            e, i = float(r["error_pct"]), float(r["interior_error_pct"])
            out[r["name"]] = {"error": e, "interior": i, "boundary": e - i, "missed": float(r.get("missed_pct") or "nan"),
                              "false": float(r.get("false_pct") or "nan"),
                              "long": float(max(int(float(r.get("width") or 0)), int(float(r.get("height") or 0))))}
        except (KeyError, TypeError, ValueError):
            continue
    return out


def paired(d: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Mean of the per-frame differences with a 95 % bootstrap interval, and the counts better / worse."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return {"frames": int(len(d))}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"frames": int(len(d)), "mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "better": int((d < 0).sum()), "worse": int((d > 0).sum())}


def compare_arms(arm: Dict[str, Dict[str, float]], ref: Dict[str, Dict[str, float]], limit: int) -> Dict[str, Any]:
    """An arm against its reference on their shared frames, for the frames the limit splits and those it does not:
    per metric the reference's mean, the arm's mean, the relative change and the paired difference (negative: better)."""
    names = sorted(set(arm) & set(ref))
    out: Dict[str, Any] = {"limit": int(limit), "shared_frames": len(names), "groups": {}}
    for g, keep in (("split", lambda n: ref[n]["long"] > limit), ("not split", lambda n: ref[n]["long"] <= limit)):
        ns = [n for n in names if keep(n)]
        rec: Dict[str, Any] = {"frames": len(ns)}
        for m in METRICS:
            a = np.array([arm[n][m] for n in ns], float)
            r = np.array([ref[n][m] for n in ns], float)
            if len(ns) >= 3:
                rm = float(np.nanmean(r))
                rec[m] = {"reference": rm, "arm": float(np.nanmean(a)), "relative_pct": (100.0 * (float(np.nanmean(a)) / rm - 1.0)) if rm else None,
                          "paired": paired(a - r)}
        out["groups"][g] = rec
    return out


def summary_lines(arms: Dict[str, Any]) -> List[str]:
    L = ["# Mask v6 experiment, run 2: quadrants", "",
         "Each arm against its reference on the same held-out frames. Boundary error: wrong pixels within the audit's band of a "
         "label edge (% of the frame); negative differences are better. \"split\" frames are those the arm runs as four "
         "quadrants; \"not split\" frames are the control.", "",
         "| arm | group | frames | boundary error %: reference -> arm | change | paired diff (pp), 95 % interval | better / worse | interior error %: reference -> arm |",
         "|---|---|---|---|---|---|---|---|"]
    for lab, c in arms.items():
        for g, rec in c["groups"].items():
            b, i = rec.get("boundary"), rec.get("interior")
            if not b:
                L.append(f"| {lab} | {g} | {rec['frames']} | - | - | - | - | - |")
                continue
            p = b["paired"]
            L.append(f"| {lab} | {g} | {rec['frames']} | {b['reference']:.3f} -> {b['arm']:.3f} | "
                     + (f"{b['relative_pct']:+.0f} %" if b.get("relative_pct") is not None else "-")
                     + f" | {p['mean']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | {p['better']} / {p['worse']} | "
                     + (f"{i['reference']:.3f} -> {i['arm']:.3f}" if i else "-") + " |")
    L += ["", "Reading it: quadrants at inference only show what the resolution alone gives a model that never saw quadrants; "
          "the trained arms show what learning at that scale adds. A quadrant arm is worth its four-fold inference time on the "
          "split frames when its interval on the split group is below zero and the control group does not get worse."]
    return L
