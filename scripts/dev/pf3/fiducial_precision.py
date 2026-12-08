"""
z106 (Christian, 7 Dec 2026 09:44: "for the fiducial precision table, redo the analysis from only frames with 4 or
more fiducials in the frame.  The seventh deck fiducial that was not surveyed but is none the less well constrained
can be included in this set").

Paper 2 Tables A and B again, from pf3 test 6, on one image set: Navcam deck images with at least ``--min-targets``
rigid targets, the six surveyed ones plus TDF4 at its fitted position (``UNSURVEYED_NAV_MM``).  The pointing split
(z100) took stages 1-2 over images with 3+ targets and stage 3 over 4+, and its floor (test 6's resect_rms) over every
image, where a 3-target 6-parameter resection has no redundancy and returns about zero: the stages were not on one set
and the floor was pulled down.

Per image, through each camera (PDS label CAHVOR(E) with its label pose; RPP law at (T, sol) with the deck-joint
chain's pose at the label's resolver angles):

  1. as predicted   nothing fitted                       p = 0
  2. rotation       3 angles                             p = 3
  3. pose           3 angles + 3 camera-position terms    p = 6

Each stage is reported as the median of the per-image rms (as before) and as a pooled, degrees-of-freedom corrected
rms per target, sqrt(2 * sum(SSR) / sum(2n - p)), which does not shrink with few targets.  The floor is stage 3 with
the RPP camera: detection, the target survey and whatever of the RPP camera model a 6-parameter pose cannot absorb.

The RSM precision (Table B) is the part of the RPP-camera rotation shared by NL and NR in simultaneous pairs (both
eyes with min-targets), temperature trend removed, 4-sigma clip, bootstrap by sol.

Usage:  python scripts/dev/pf3/fiducial_precision.py --pf3 D:\\rover_blocks_f3\\camera_analysis\\pf3
                                                      --root D:\\rover_blocks_f3 [--min-targets 4] [--no-tdf4]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
_spec = importlib.util.spec_from_file_location("pointing_split", HERE.parent / "pointing_split.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

F_PX = 2952.0                     # Navcam focal length, full-resolution px (the law)
URAD_PER_PX = 1e6 / F_PX          # 338.8 µrad at the image centre
URAD_PER_MDEG = 17.4533


def _ssr(f, X, obs, q: Optional[np.ndarray]) -> np.ndarray:
    if q is None:
        r = f(X, np.zeros(3)) - obs
    elif len(q) == 3:
        r = f(X, q) - obs
    else:
        r = f(X, q[:3], q[3:]) - obs
    return r


def fit_six(f, X, obs) -> np.ndarray:
    from scipy.optimize import least_squares
    s = least_squares(lambda q: (f(X, q[:3], q[3:]) - obs).ravel(), np.zeros(6), x_scale=[50, 50, 50, 1, 1, 1],
                      loss="soft_l1", f_scale=2.0)
    return s.x


def pooled(rows: List[Dict[str, Any]], key: str, p: int) -> float:
    """sqrt(2 * sum SSR / sum (2n - p)): rms per target (2-D), degrees of freedom removed."""
    ssr = sum(r[key] for r in rows if np.isfinite(r[key]))
    dof = sum(2 * r["n"] - p for r in rows if np.isfinite(r[key]))
    return float(np.sqrt(2 * ssr / dof)) if dof > 0 else float("nan")


def run(pf3: Path, root: Path, out: Path, min_targets: int = 4, tdf4: bool = True, tdf4_mm: Optional[Sequence[float]] = None,
        label_states: Optional[Path] = None, log=print, t6: Optional[Path] = None) -> Dict[str, Any]:
    from rpp_studies.calibration.fiducials import RIGID, UNSURVEYED_NAV_MM, survey_nav_m
    out.mkdir(parents=True, exist_ok=True)
    t6 = Path(t6) if t6 else pf3 / "tests" / "T6"          # z116: --t6 reads another test 6 folder (T6_lsq)
    dets = list(csv.DictReader(open(t6 / "deck_detections.csv", encoding="utf-8")))
    scan = ps.load_scan(root)
    chain, chain_file = ps.find_chain(pf3, None)
    cache: Dict[str, Any] = {}
    for f in [label_states, pf3 / "tests" / "T6" / "pointing_split_z100" / "label_states.json"]:
        if f and Path(f).is_file():
            cache.update({k.upper(): v for k, v in json.loads(Path(f).read_text(encoding="utf-8")).items()})
            break
    rfl = root / "camera_analysis" / "rover_frame_labels.json"
    if rfl.is_file():
        for k, v in json.loads(rfl.read_text(encoding="utf-8")).items():
            if isinstance(v, dict) and v.get("rsm") and k.upper() not in cache:
                cache[k.upper()] = {"rsm": v["rsm"]}
    P = dict(survey_nav_m(list(RIGID)))
    if tdf4:
        P["TDF4"] = np.asarray(tdf4_mm if tdf4_mm is not None else UNSURVEYED_NAV_MM["TDF4"], float) * 1e-3
    by: Dict[str, List[Dict[str, Any]]] = {}
    for d in dets:
        if d["target"] in P:
            by.setdefault(d["image"].upper(), []).append(d)
    rows, skipped = [], {}
    tgt_res: Dict[str, List[np.ndarray]] = {}
    for stem, ds in sorted(by.items()):
        fr = scan.get(stem)
        rsm = (cache.get(stem) or {}).get("rsm") or {}
        why = ("not in the label scan" if fr is None else f"fewer than {min_targets} targets" if len(ds) < min_targets
               else "no RSM angles" if rsm.get("az_resolver") is None else None)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        eye, T = fr["eye"], float(fr["T"])
        X = np.array([P[d["target"]] for d in ds])
        obs = np.array([[float(d["x_full"]), float(d["y_full"])] for d in ds])
        n = len(ds)
        row: Dict[str, Any] = {"stem": stem, "eye": eye, "sol": int(fr["sol"]), "T": T, "n": n,
                               "has_tdf4": any(d["target"] == "TDF4" for d in ds),
                               "az": float(rsm["az_resolver"]), "el": float(rsm["el_resolver"])}
        fl = ps.label_projector(fr["cm"], fr["scale"])
        fm, _ = ps.model_projector(chain, eye, row["az"], row["el"], T, fr["sol"], None)
        for tag, f in (("label", fl), ("model", fm)):
            w, _, _ = ps.fit_rotation(f, X, obs)
            q = fit_six(f, X, obs)
            for stage, qq in (("raw", None), ("rot", w), ("six", q)):
                r = _ssr(f, X, obs, qq)
                row[f"ssr_{tag}_{stage}"] = float(np.nansum(r ** 2))
                row[f"px_{tag}_{stage}"] = float(np.sqrt(np.nanmean((r ** 2).sum(1))))
            row[f"w_{tag}"] = w
            row[f"shift_{tag}_mm"] = q[3:]
            if tag == "model":
                r6 = _ssr(f, X, obs, q)
                for d, rr in zip(ds, r6):
                    tgt_res.setdefault(d["target"], []).append(rr)
        rows.append(row)
    log(f"fiducial precision: {len(rows)} images with >= {min_targets} targets"
        f"{' (TDF4 included)' if tdf4 else ''}; skipped {skipped}; chain {chain_file}")

    res: Dict[str, Any] = {"min_targets": min_targets, "tdf4": tdf4, "tdf4_nav_mm": (P["TDF4"] * 1e3).tolist() if tdf4 else None,
                           "images": len(rows), "images_L": sum(r["eye"] == "L" for r in rows),
                           "images_R": sum(r["eye"] == "R" for r in rows),
                           "sols": len({r["sol"] for r in rows}), "with_tdf4": sum(r["has_tdf4"] for r in rows),
                           "n_targets": {str(k): sum(r["n"] == k for r in rows) for k in range(min_targets, 8)},
                           "skipped": skipped, "chain": chain_file, "stages": {}}
    for tag in ("label", "model"):
        for stage, p in (("raw", 0), ("rot", 3), ("six", 6)):
            med = float(np.nanmedian([r[f"px_{tag}_{stage}"] for r in rows]))
            pl = pooled(rows, f"ssr_{tag}_{stage}", p)
            res["stages"][f"{tag}_{stage}"] = {"median_px": med, "pooled_px": pl, "median_urad": med * URAD_PER_PX,
                                               "pooled_urad": pl * URAD_PER_PX}
    for tag in ("label", "model"):
        sh = np.array([r[f"shift_{tag}_mm"] for r in rows])
        res[f"shift_{tag}_mm_median"] = np.median(sh, 0).tolist()
    # per-target residual of the RPP 6-parameter fit (how TDF4 fits beside the surveyed targets)
    res["per_target"] = {}
    for k, v in sorted(tgt_res.items()):
        a = np.array(v)
        res["per_target"][k] = {"n": len(a), "mean_px": a.mean(0).tolist(), "rms_px": float(np.sqrt((a ** 2).sum(1).mean())),
                                "se_mean_px": (a.std(0, ddof=1) / np.sqrt(len(a))).tolist()}
    # Table B: the RSM's precision from the part of the rotation shared by NL and NR
    key = lambda s: s.split("_")[2]                                       # noqa: E731 - the sclk field
    pairs: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        pairs.setdefault((r["sol"], key(r["stem"])), {})[r["eye"]] = r
    pp = [(v["L"], v["R"]) for v in pairs.values() if "L" in v and "R" in v]
    res["rsm"] = rsm_shared(pp)
    _write(rows, res, out)
    return res


def rsm_shared(pp, boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    if len(pp) < 10:
        return {"pairs": len(pp)}
    WL = np.array([a["w_model"] for a, _ in pp])
    WR = np.array([b["w_model"] for _, b in pp])
    T = np.array([(a["T"] + b["T"]) / 2 for a, b in pp])
    sol = np.array([a["sol"] for a, _ in pp])
    A = np.c_[np.ones(len(T)), T]
    out = {"pairs": len(pp), "sols": int(len(set(sol.tolist())))}
    rng = np.random.default_rng(seed)
    usol = np.unique(sol)
    for k, nm in enumerate(("pitch", "yaw", "roll")):
        a = WL[:, k] - A @ np.linalg.lstsq(A, WL[:, k], rcond=None)[0]
        b = WR[:, k] - A @ np.linalg.lstsq(A, WR[:, k], rcond=None)[0]
        m = np.ones(len(a), bool)
        for c in (a, b):
            d = np.abs(c - np.median(c))
            m &= d < 4 * 1.4826 * np.median(d)
        a, b, s = a[m], b[m], sol[m]
        cov = float(np.cov(a, b)[0, 1])
        bs = []
        for _ in range(boot):                                             # bootstrap by sol
            pick = rng.choice(usol, len(usol))
            i = np.concatenate([np.flatnonzero(s == u) for u in pick])
            if len(i) > 3:
                bs.append(np.sqrt(max(np.cov(a[i], b[i])[0, 1], 0.0)))
        sh = np.sqrt(max(cov, 0.0))
        out[nm] = {"shared_mdeg": sh, "se_mdeg": float(np.std(bs)), "shared_urad": sh * URAD_PER_MDEG,
                   "se_urad": float(np.std(bs)) * URAD_PER_MDEG, "corr": float(np.corrcoef(a, b)[0, 1]),
                   "sd_L_mdeg": float(a.std()), "sd_R_mdeg": float(b.std()),
                   "eye_L_mdeg": float(np.sqrt(max(a.var() - cov, 0))), "eye_R_mdeg": float(np.sqrt(max(b.var() - cov, 0))),
                   "n": int(m.sum())}
    return out


def _write(rows, res, out: Path) -> None:
    cols = ["stem", "eye", "sol", "T", "n", "has_tdf4", "az", "el"] + [f"px_{t}_{s}" for t in ("label", "model") for s in ("raw", "rot", "six")]
    with open(out / "fiducial_precision_per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["w_model_x", "w_model_y", "w_model_z"])
        for r in rows:
            w.writerow([r[c] for c in cols] + list(np.round(r["w_model"], 4)))
    (out / "fiducial_precision.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pf3", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-targets", type=int, default=4)
    ap.add_argument("--no-tdf4", action="store_true")
    ap.add_argument("--t6", type=Path, default=None, help="the test 6 folder with deck_detections.csv (default pf3/tests/T6)")
    a = ap.parse_args(argv)
    out = a.out or a.pf3 / "tests" / "T6" / "fiducial_precision_z106"
    res = run(a.pf3, a.root, out, a.min_targets, not a.no_tdf4, t6=a.t6)
    print(json.dumps({k: res[k] for k in ("images", "stages", "rsm")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
