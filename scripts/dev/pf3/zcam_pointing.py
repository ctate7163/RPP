"""z104 (6 Dec 2026; Christian, 18:14: "Run a test using the z34 deck pans and judge if it agrees with ncam").

The Navcam deck test (pointing_split z100, 722 simultaneous L/R pairs) put the RSM's pointing precision - the part of
each frame's fitted rotation that both eyes share - at 13.8 +- 0.7 mdeg in pitch and 9.4 +- 0.5 mdeg in yaw (1 sigma).
Mastcam-Z rides the same head, with finer pixels (Z34 about 12 mdeg/px against Navcam 19), so its deck pans measure
the same thing independently.

Per Mastcam-Z 34 mm deck frame (the 19 Nov target detections, and the sol 965 Airey Hill deck pan with the rigid VFs of
24 Nov): the frame's points predicted through the deck_joint chain at its RSM resolver angles, the Z34 focus law at its
focus count and lens temperature, and the Mastcam-Z mounts of the sol 965 refit (``--mount-fit``); then a rotation
fitted to that frame alone (3 parameters, no prior): the frame's pointing error, camera axes, with its formal sd.

  A  within a pan       the pointing's scatter about the pan's mean (same sol, rover still, minutes apart), the fit
                        noise taken out in quadrature: the RSM's repeatability, as the Navcam's shared part measures it
  B  ZL / ZR pairs      frames of the two eyes at the same RSM state: the shared part of their rotations (covariance)
  C  across sols        each pan's mean pointing: how the chain + Mastcam-Z mounts hold from sol to sol
  D  with azimuth       the pointing against RSM azimuth within the pan (a once-around term in azimuth)

Judged against the Navcam numbers: agree when Z34's RSM part is within 2 sd (or 30 %) of the Navcam's in pitch and yaw.

    python scripts/dev/pf3/zcam_pointing.py [--obs <csv> ...] [--vf <vf_points.json>] [--refit <zcam34_z965_refit.json>]
        [--mount-fit "+ new rigid VFs | law"] [--cache <zcam_fiducial_scan_cache_z34.json>] [--pds D:\\data\\m2020\\zcam]
        [--arm] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MDEG = np.radians(1e-3)
NAVCAM = {"pitch": (13.8, 0.7), "yaw": (9.4, 0.5), "roll": (19.4, 1.3)}     # z100 shared L/R part, mdeg (1 sigma)
CA = r"D:\rover_blocks\camera_analysis"


def robust_sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 2 else float("nan")


def load_points(vf_file: Path, arm: bool) -> Dict[str, np.ndarray]:
    from rpp_studies.calibration import fiducials as FD
    P = {k: np.asarray(v, float) for k, v in FD.survey_nav_m(list(FD.RIGID)).items()}
    d = json.loads(vf_file.read_text(encoding="utf-8"))
    if d.get("TDF4_mm"):
        P["TDF4"] = np.asarray(d["TDF4_mm"], float) / 1e3
    for k, v in (d.get("points") or {}).items():
        if (k.startswith("VA") and not arm) or not isinstance(v, dict) or "rnav_mm" not in v:
            continue
        P[k] = np.asarray(v["rnav_mm"], float) / 1e3
    return P


def load_obs(files: Sequence[Path]) -> List[Dict[str, Any]]:
    out = []
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            out.append({"stem": r["stem"], "target": r["target"], "x": float(r["x"]), "y": float(r["y"])})
    seen, uniq = set(), []
    for o in out:                                            # the same target in the same frame once
        k = (o["stem"], o["target"])
        if k not in seen:
            seen.add(k)
            uniq.append(o)
    return uniq


def frames_for(stems, cache_file: Optional[Path], pds: Path, log=print) -> Dict[str, Dict[str, Any]]:
    from rpp_studies.calibration.zcam_fiducials import z_frame
    fr, paths = {}, {}
    if cache_file and cache_file.is_file():
        c = json.loads(cache_file.read_text(encoding="utf-8"))
        for k, v in c.items():
            st = Path(k.replace("\\", "/")).stem
            paths[st] = k
            if isinstance(v, dict) and v.get("frame"):
                fr[v["frame"]["stem"]] = v["frame"]
    for s in stems:
        if s in fr:
            continue
        p = paths.get(s) or str(pds / f"{int(s.split('_')[1]):05d}" / f"{s}.IMG")
        f = z_frame(p, 34, min_targets=0) if Path(p).is_file() else None
        if f:
            fr[s] = f
        else:
            log(f"zcam pointing: {s}: no label read ({p})")
    return fr


def fit_frame(chain, mount, fr, zm, X, obs):
    """(d mdeg, sd mdeg, rms before, rms after) of one frame's rotation."""
    from scipy.optimize import least_squares
    from rpp.calib.constrain import zcam_camera_at
    from rpp_studies.calibration.zcam_fiducials import opencv_project, pose
    _, pv, _ = zcam_camera_at(zm, fr["group"], fr["focus"], T_lens=fr.get("T_lens"))
    pv = np.asarray(pv, float)
    c, q = mount

    def uv(d):
        R, C = pose(chain, c, q, fr["az"], fr["el"], np.asarray(d) * MDEG)
        return opencv_project(pv, (X - C) @ R.T)
    r0 = uv(np.zeros(3)) - obs
    sol = least_squares(lambda d: (uv(d) - obs).ravel(), np.zeros(3), x_scale=20.0, loss="soft_l1", f_scale=1.5)
    r1 = uv(sol.x) - obs
    rms = lambda r: float(np.sqrt(np.nanmean((r ** 2).sum(1))))                # noqa: E731
    dof = max(2 * len(X) - 3, 1)
    s2 = float(np.nansum(r1 ** 2) / dof) if 2 * len(X) > 3 else 0.25
    try:
        sd = np.sqrt(np.diag(np.linalg.inv(sol.jac.T @ sol.jac)) * max(s2, 0.04))
    except np.linalg.LinAlgError:
        sd = np.full(3, np.nan)
    return sol.x, sd, rms(r0), rms(r1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--obs", nargs="*", default=[CA + r"\vf_z965_20261124\zcam34_z965_deckpan_obs.csv",
                                                 CA + r"\zcam34_fiducials_20261119\zcam34_fiducial_obs.csv"])
    ap.add_argument("--vf", default=CA + r"\vf_z965_20261124\vf_points_20261124.json")
    ap.add_argument("--refit", default=CA + r"\vf_z965_20261124\zcam34_z965_refit.json")
    ap.add_argument("--mount-fit", default="+ new rigid VFs | law")
    ap.add_argument("--cache", default=CA + r"\zcam_fiducial_scan_cache_z34.json")
    ap.add_argument("--pds", default=r"D:\data\m2020\zcam")
    ap.add_argument("--chain", default=None, help="default: the chain the refit used (zcam_fiducials.CHAIN_FILE, DJ32)")
    ap.add_argument("--cmods", default=None)
    ap.add_argument("--arm", action="store_true", help="also the stowed-arm VFs (VA*)")
    ap.add_argument("--min-points", type=int, default=2)
    ap.add_argument("--out", default=r"D:\rover_blocks_f3\camera_analysis\pf3\tests\zcam_pointing")
    a = ap.parse_args(argv)
    from rpp.sfm.project import zcam_focus_model_path
    from rpp_studies.calibration.zcam_fiducials import load_chain
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chain = load_chain(a.chain)
    zm = json.loads(zcam_focus_model_path(a.cmods, zoom=34).read_text(encoding="utf-8"))
    refit = json.loads(Path(a.refit).read_text(encoding="utf-8"))[a.mount_fit]
    mounts = {e[1]: (np.asarray(v["c_m"], float), np.asarray(v["q_rotvec"], float)) for e, v in refit["eyes"].items()}
    P = load_points(Path(a.vf), a.arm)
    obs = [o for o in load_obs([Path(f) for f in a.obs if Path(f).is_file()]) if o["target"] in P]
    stems = sorted({o["stem"] for o in obs})
    frames = frames_for(stems, Path(a.cache) if a.cache else None, Path(a.pds))
    rows = []
    for s in stems:
        fr = frames.get(s)
        mine = [o for o in obs if o["stem"] == s]
        if fr is None or fr.get("focus") is None or len(mine) < a.min_points or fr["eye"] not in mounts:
            continue
        X = np.array([P[o["target"]] for o in mine])
        uv0 = np.array([[o["x"], o["y"]] for o in mine])
        d, sd, r0, r1 = fit_frame(chain, mounts[fr["eye"]], fr, zm, X, uv0)
        rows.append({"stem": s, "eye": fr["eye"], "sol": int(fr["sol"]), "seq": fr.get("sequence"), "sclk": fr.get("sclk_key"),
                     "az_deg": float(np.degrees(fr["az"])), "el_deg": float(np.degrees(fr["el"])), "focus": fr["focus"],
                     "T_lens": fr.get("T_lens"), "n": len(mine), "px_before": r0, "px_after": r1,
                     **{f"d_{c}": float(v) for c, v in zip("xyz", d)}, **{f"sd_{c}": float(v) for c, v in zip("xyz", sd)}})
    if not rows:
        print("zcam pointing: no frame could be fitted")
        return 1
    with open(out / "zcam_pointing_frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = analyse(rows)
    res.update(mount_fit=a.mount_fit, chain=chain.get("name") or str(a.chain), points=len(P), frames=len(rows))
    (out / "zcam_pointing.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "zcam_pointing.md").write_text(report(res), encoding="utf-8")
    print(res["verdict"])
    return 0


def analyse(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    axes = (("pitch", "x"), ("yaw", "y"), ("roll", "z"))
    res: Dict[str, Any] = {"px_median_before": float(np.median([r["px_before"] for r in rows])),
                           "px_median_after": float(np.median([r["px_after"] for r in rows])),
                           "points_per_frame_median": float(np.median([r["n"] for r in rows]))}
    pans: Dict[Any, List[Dict[str, Any]]] = {}
    for r in rows:
        pans.setdefault((r["sol"], r["seq"]), []).append(r)
    # A: within a pan, about the pan's (per eye) mean, fit noise out
    A = {}
    for nm, c in axes:
        dev, var = [], []
        for k, rr in pans.items():
            for eye in ("L", "R"):
                e = [r for r in rr if r["eye"] == eye and np.isfinite(r[f"sd_{c}"])]
                if len(e) < 3:
                    continue
                m = np.median([r[f"d_{c}"] for r in e])
                dev += [r[f"d_{c}"] - m for r in e]
                var += [r[f"sd_{c}"] ** 2 for r in e]
        tot = robust_sd(dev)
        noise = float(np.sqrt(np.median(var))) if var else float("nan")
        A[nm] = {"scatter": round(tot, 2), "fit_noise": round(noise, 2), "n": len(dev),
                 "rsm": round(float(np.sqrt(max(tot ** 2 - noise ** 2, 0.0))), 2) if np.isfinite(tot) else None}
    res["A_within_pan"] = A
    # B: ZL / ZR at the same RSM state
    B = {}
    pairs = []
    for k, rr in pans.items():
        L = [r for r in rr if r["eye"] == "L"]
        R = [r for r in rr if r["eye"] == "R"]
        for l in L:
            best = min(R, key=lambda r: abs(r["az_deg"] - l["az_deg"]) + abs(r["el_deg"] - l["el_deg"]), default=None)
            if best and abs(best["az_deg"] - l["az_deg"]) < 0.03 and abs(best["el_deg"] - l["el_deg"]) < 0.03:
                pairs.append((l, best))
    res["B_pairs"] = len(pairs)
    if len(pairs) >= 8:
        for nm, c in axes:
            a_ = np.array([l[f"d_{c}"] for l, _ in pairs]); b_ = np.array([r[f"d_{c}"] for _, r in pairs])
            a_, b_ = a_ - np.median(a_), b_ - np.median(b_)
            m = (np.abs(a_) < 4 * max(robust_sd(a_), 1)) & (np.abs(b_) < 4 * max(robust_sd(b_), 1))
            cov = float(np.cov(a_[m], b_[m])[0, 1])
            B[nm] = {"corr": round(float(np.corrcoef(a_[m], b_[m])[0, 1]), 2), "shared": round(float(np.sqrt(max(cov, 0.0))), 2), "n": int(m.sum())}
    res["B_shared"] = B
    # C: each pan's mean pointing
    res["C_pans"] = [{"sol": k[0], "seq": k[1], "frames": len(rr),
                      **{f"{nm}_mean": round(float(np.median([r[f"d_{c}"] for r in rr])), 1) for nm, c in axes}}
                     for k, rr in sorted(pans.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))]
    # D: once-around in azimuth within pans with 8+ frames
    D = {}
    for nm, c in axes:
        az, y = [], []
        for k, rr in pans.items():
            if len(rr) >= 8:
                m = np.median([r[f"d_{c}"] for r in rr])
                az += [np.radians(r["az_deg"]) for r in rr]
                y += [r[f"d_{c}"] - m for r in rr]
        if len(y) >= 8:
            az, y = np.array(az), np.array(y)
            M = np.c_[np.cos(az), np.sin(az)]
            co, *_ = np.linalg.lstsq(M, y, rcond=None)
            D[nm] = {"amplitude": round(float(np.hypot(*co)), 2), "az_span_deg": round(float(np.degrees(np.ptp(az))), 1)}
    res["D_azimuth"] = D
    # verdict against Navcam
    v = []
    for nm in ("pitch", "yaw"):
        z = A[nm].get("rsm")
        zb = (B.get(nm) or {}).get("shared")
        nv, ns = NAVCAM[nm]
        for lab, val in (("within-pan", z), ("ZL/ZR shared", zb)):
            if val is None or not np.isfinite(val):
                continue
            ok = abs(val - nv) <= max(0.3 * nv, 2 * ns)
            v.append(f"{nm} {lab}: Z34 {val:.1f} vs Navcam {nv:.1f} mdeg - {'agrees' if ok else ('smaller' if val < nv else 'larger')}")
    res["verdict"] = "; ".join(v) if v else "too few frames to judge"
    return res


def report(res: Dict[str, Any]) -> str:
    L = ["# Mastcam-Z 34 mm deck pans: RSM pointing against the Navcam's", "",
         f"{res['frames']} Z34 frames, {res['points_per_frame_median']:.0f} points per frame (median); mounts: refit '{res['mount_fit']}'; "
         f"chain {res['chain']}. Target/VF residual {res['px_median_before']:.2f} px as predicted, {res['px_median_after']:.2f} px with each frame's rotation fitted.", "",
         "| axis | Z34 within-pan scatter | its fit noise | Z34 RSM (within pan) | Z34 ZL/ZR shared | Navcam L/R shared (z100) |", "|---|---|---|---|---|---|"]
    for nm in ("pitch", "yaw", "roll"):
        a = res["A_within_pan"][nm]; b = res["B_shared"].get(nm) or {}
        nv = NAVCAM[nm]
        L.append(f"| {nm} | {a['scatter']} | {a['fit_noise']} | {a['rsm']} | {b.get('shared', '')} (corr {b.get('corr', '')}, n {b.get('n', '')}) | {nv[0]} +- {nv[1]} |")
    L += ["", f"ZL/ZR pairs at the same RSM state: {res['B_pairs']}.", "",
          "Pan means (mdeg, camera axes): " + json.dumps(res["C_pans"]), "",
          "Once-around in RSM azimuth within the pans (amplitude, mdeg): " + json.dumps(res["D_azimuth"]), "",
          f"**Verdict.** {res['verdict']}", "",
          "Notes: all values mdeg, 1 sigma. On the deck the mast looks down 45-80 deg, so an azimuth error shows in both camera yaw and roll; "
          "Navcam and Z34 deck frames sit at similar elevations, so the axes compare. The VF positions are provisional (Navcam-only, 24 Nov), "
          "so their errors add to the fit noise, not to the RSM part, as long as the per-frame noise estimate holds."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
