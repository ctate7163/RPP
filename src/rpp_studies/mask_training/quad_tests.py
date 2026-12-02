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


def worst_labels(quality_csv, audit_csv, n: int = 50, per_sequence: int = 2) -> List[Dict[str, Any]]:
    """The labels most worth a look: the product of the percentile ranks of the label defect score and of the model's
    confident disagreement with the label (frame_audit's confident_error_pct), at most ``per_sequence`` of one
    sequence.  Labels without an edge have no defect components and are left out."""
    import re
    q = {}
    with open(quality_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                if r.get("stair_frac") not in (None, "", "nan"):
                    q[Path(r["name"]).stem] = float(r["defect"])
            except (TypeError, ValueError):
                continue
    a = {}
    with open(audit_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                a[Path(r["name"]).stem] = (float(r["confident_error_pct"]), float(r["error_pct"]), r.get("split", ""))
            except (KeyError, TypeError, ValueError):
                continue
    names = sorted(set(q) & set(a))
    if not names:
        return []
    rank = lambda v: (np.argsort(np.argsort(v)) + 1.0) / len(v)                 # noqa: E731
    rd, re_ = rank(np.array([q[k] for k in names])), rank(np.array([a[k][0] for k in names]))
    order = np.argsort(-(rd * re_))
    out, seen = [], {}
    for i in order:
        k = names[i]
        m = re.search(r"([A-Z]{4}\d{5})", k)
        sq = m.group(1) if m else k
        if seen.get(sq, 0) >= per_sequence:
            continue
        seen[sq] = seen.get(sq, 0) + 1
        out.append({"name": k, "split": a[k][2], "defect": round(q[k], 3), "confident_error_pct": round(a[k][0], 3),
                    "error_pct": round(a[k][1], 3), "score": round(float(rd[i] * re_[i]), 4)})
        if len(out) >= n:
            break
    return out


def time_models(checkpoints: Dict[str, Any], data, per_group: int = 12, log=print) -> Dict[str, Any]:
    """Seconds per frame of each checkpoint's inference (rpp.mask.infer.predict_probability, the device rpp picks) on
    the same frames: ``per_group`` full-resolution Navcam frames and as many Mastcam-Z frames of ``data``/images; the
    first frame of each model is a warm-up and not counted.  {label: {"navcam_s", "zcam_s"}, "ratio": {...}}."""
    import time

    import cv2

    from rpp.mask.infer import get_model, predict_probability
    imgs = sorted((Path(data) / "images").glob("*.png"))
    pick = {"navcam": [p for p in imgs if p.name[:2] in ("NL", "NR") and "_" in p.name][:: max(1, len(imgs) // 400)][:per_group],
            "zcam": [p for p in imgs if p.name[:1] == "Z"][:: max(1, len(imgs) // 400)][:per_group]}
    out: Dict[str, Any] = {}
    for lab, ck in checkpoints.items():
        model, card = get_model(ck, "auto")
        rec = {}
        for g, files in pick.items():
            ts = []
            for k, f in enumerate(files):
                im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                predict_probability(model, card, rgb)
                if k:
                    ts.append(time.perf_counter() - t0)
            rec[f"{g}_s"] = float(np.median(ts)) if ts else None
            rec[f"{g}_frames"] = len(ts)
        out[lab] = rec
        log(f"timing: {lab}: " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items() if k.endswith("_s") and v))
    labs = list(checkpoints)
    if len(labs) == 2:
        out["ratio"] = {g: (out[labs[1]][f"{g}_s"] / out[labs[0]][f"{g}_s"]) if out[labs[0]].get(f"{g}_s") and out[labs[1]].get(f"{g}_s") else None
                        for g in ("navcam", "zcam")}
    return out


def decoder_lines(cmp_: Dict[str, Any], timing: Dict[str, Any]) -> List[str]:
    """The finer decoder's report: its change of the border error on the held-out frames beside its extra time."""
    L = ["# Mask v6 experiment: the stride-2 decoder", "",
         "The stride-2 model against the 1 px model (stride 4), both from v5.2, the same training, the same held-out frames.", "",
         "| frames | n | boundary error %: stride 4 -> stride 2 | change | paired diff (pp), 95 % interval | better / worse | interior error % |",
         "|---|---|---|---|---|---|---|"]
    names = {"split": f"long side over {cmp_['limit']} px (full-resolution Navcam, Hazcam)", "not split": "the others (Mastcam-Z, reduced frames)"}
    for g, rec in cmp_["groups"].items():
        b, i = rec.get("boundary"), rec.get("interior")
        if not b:
            L.append(f"| {names[g]} | {rec['frames']} | - | - | - | - | - |")
            continue
        p = b["paired"]
        L.append(f"| {names[g]} | {rec['frames']} | {b['reference']:.3f} -> {b['arm']:.3f} | "
                 + (f"{b['relative_pct']:+.0f} %" if b.get("relative_pct") is not None else "-")
                 + f" | {p['mean']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | {p['better']} / {p['worse']} | "
                 + (f"{i['reference']:.3f} -> {i['arm']:.3f}" if i else "-") + " |")
    L += ["", "| model | Navcam s / frame | Mastcam-Z s / frame |", "|---|---|---|"]
    for lab, rec in timing.items():
        if lab != "ratio":
            f = lambda v: "-" if v is None else f"{v:.3f}"                # noqa: E731
            L.append(f"| {lab} | {f(rec.get('navcam_s'))} | {f(rec.get('zcam_s'))} |")
    r = timing.get("ratio") or {}
    if r.get("navcam") and r.get("zcam"):
        L += ["", f"Extra inference time of stride 2: {100 * (r['navcam'] - 1):+.0f} % on Navcam frames, {100 * (r['zcam'] - 1):+.0f} % on Mastcam-Z frames."]
    L += ["", "Worth it when the paired interval is below zero in a group and the relative change of the border error is "
          "larger than the relative extra time; quadrants cost about four times the time on the frames they split (quad_summary.md)."]
    return L


PHASE_GROUPS = (("phase under 30 deg (the rover's shadow can be in view)", 0.0, 30.0), ("phase 30 to 60 deg", 30.0, 60.0),
                ("phase over 60 deg (a shadow here is not the rover's)", 60.0, 181.0))


def compare_groups(arm: Dict[str, Dict[str, float]], ref: Dict[str, Dict[str, float]], phase: Dict[str, float]) -> Dict[str, Any]:
    """The Sun-input model against its reference on their shared held-out frames, by the boresight phase angle of the
    frame (``phase``: {frame stem: deg}; frames without geometry are a group of their own).  Per group and metric the
    means and the paired difference; "interior" (wrong regions away from any label edge) and "false" / "missed" are
    where a shadow taken for the rover's, or a rover shadow not found, shows."""
    names = sorted(set(arm) & set(ref))
    ph = {n: phase.get(Path(n).stem) for n in names}
    groups = [(lab, [n for n in names if ph[n] is not None and lo <= ph[n] < hi]) for lab, lo, hi in PHASE_GROUPS]
    groups.append(("no geometry in the label", [n for n in names if ph[n] is None]))
    groups.insert(0, ("all held-out frames", names))
    out: Dict[str, Any] = {"shared_frames": len(names), "groups": {}}
    for lab, ns in groups:
        rec: Dict[str, Any] = {"frames": len(ns)}
        if len(ns) >= 3:
            for m in METRICS:
                a = np.array([arm[n][m] for n in ns], float)
                r = np.array([ref[n][m] for n in ns], float)
                rec[m] = {"reference": float(np.nanmean(r)), "arm": float(np.nanmean(a)), "paired": paired(a - r)}
        out["groups"][lab] = rec
    return out


def sun_lines(res: Dict[str, Any]) -> List[str]:
    L = ["# Mask v6 experiment: the Sun's geometry as an input", "",
         "The model with the Sun vector against the 1 px model, both from v5.2, the same training and held-out frames. "
         "Error in % of the frame; paired differences in percentage points with a 95 % interval (negative: better).", "",
         "| frames | n | interior error: reference -> Sun input | paired diff | false (terrain called hardware / shadow) | paired diff | missed | paired diff | boundary paired diff |",
         "|---|---|---|---|---|---|---|---|---|"]
    def pd_(m):
        p = (m or {}).get("paired") or {}
        return f"{p['mean']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}]" if "mean" in p else "-"
    def ra(m):
        return f"{m['reference']:.3f} -> {m['arm']:.3f}" if m else "-"
    for lab, rec in res["groups"].items():
        L.append(f"| {lab} | {rec['frames']} | {ra(rec.get('interior'))} | {pd_(rec.get('interior'))} | {ra(rec.get('false'))} | "
                 f"{pd_(rec.get('false'))} | {ra(rec.get('missed'))} | {pd_(rec.get('missed'))} | {pd_(rec.get('boundary'))} |")
    L += ["", "Reading it: the input helps when the interior error falls where shadows are in doubt - false calls at large "
          "phase (rock shadows taken for the rover's), misses at small phase (the rover's shadow not found) - and nothing gets "
          "worse in the group without geometry (MSL, WATSON), which the model sees as it did before."]
    return L
