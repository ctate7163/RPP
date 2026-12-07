"""z101 (6 Dec 2026; Christian, 16:58: "Interesting about the new temp dependence.  Prepare a test to measure those from
both the deck and block joints").

The deck pointing split (z100, 1,610 images) found the RPP model's per-image rotation drifting with camera temperature:
NL yaw -0.33 +- 0.10, NR pitch +0.39 +- 0.11 mdeg/degC (others under 2 sigma).  On the deck a principal-point shift and a
camera rotation look the same (the targets sit low in the frame), so the deck cannot say which it is.  This test
measures the same thing three ways and puts them side by side, per eye, in the same units:

A  deck, absolute     the z100 per-image rotation (RPP model vs the deck targets) against T, pooled; and within each
                      sol (sol fixed effects); and the two eyes of a pair split into common (head) and differential
                      (rig) parts
B  blocks, rotation   every Navcam frame of every finished block: its adjusted pose against the chain's pose at its RSM
                      resolver angles and temperature, the block frame taken out per station (a rotation and a
                      similarity fitted to the station's Navcam frames, as zcam_mast_head.block_rows does); the
                      leftover rotation against T with station fixed effects (only stations whose frames span a
                      temperature range count: multi-sol stops, morning and afternoon passes)
C  blocks, image      the gauge breaker: each frame's own tie-point residuals (the block's cameras, its points held)
                      fitted with a rotation AND a principal-point shift together.  A rotation moves a point more
                      toward the frame edges (about 1 + x^2), a principal-point shift moves every point alike, so with
                      tie points over the whole field the two separate.  The fitted shift (px) against T, block fixed
                      effects, per eye: a thermal principal-point error the law misses shows here, a mounting rotation
                      does not

Reading: if B's rotation slope matches A's and C's shift slope is ~0, it is a thermal mounting / mast term (the chain's
qT); if C's shift slope (converted to mdeg with f) matches A and B's rotation is ~0, it is the law's principal-point
thermal term.  Nothing is changed or promoted; proposals go to thermal_corrections.json.

    python scripts/dev/pf3/thermal_split.py D:\\rover_blocks_f3 [--pf3 <root>\\camera_analysis\\pf3]
        [--deck <pf3>\\tests\\T6\\pointing_split_z100\\pointing_per_image.csv] [--chain <eod_report.json>]
        [--blocks folder ...] [--max-blocks N] [--out <pf3>\\tests\\thermal_split]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MDEG = np.radians(1e-3)
F_PX = 2952.0                       # z103: the promoted Navcam law's full-res focal length (THIN_PRISM_FISHEYE fx: NL 2956,
                                    # NR 2949 px); 2305 (a 96 deg pinhole) was wrong by 28 %.  1 px = 19.4 mdeg


def rv(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def Rv(w):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def robust_sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def fe_slope(y, T, groups, min_spread=2.0) -> Dict[str, Any]:
    """Slope of y on T with a fixed effect per group (within-group regression), robust (4 sd clip, twice).
    Groups whose T spread is under ``min_spread`` degC carry no information and are left out."""
    y, T, g = np.asarray(y, float), np.asarray(T, float), np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(T)
    y, T, g = y[ok], T[ok], g[ok]
    keep_g = [k for k in np.unique(g) if np.ptp(T[g == k]) >= min_spread and (g == k).sum() >= 3]
    m = np.isin(g, keep_g)
    if m.sum() < 10:
        return {"slope": None, "se": None, "n": int(m.sum()), "groups": len(keep_g)}
    y, T, g = y[m], T[m], g[m]
    yd, Td = y.copy(), T.copy()
    for k in keep_g:
        s = g == k
        yd[s] -= y[s].mean()
        Td[s] -= T[s].mean()
    use = np.ones(len(y), bool)
    for _ in range(2):
        b = float((Td[use] * yd[use]).sum() / max((Td[use] ** 2).sum(), 1e-12))
        r = yd - b * Td
        use = np.abs(r) < 4 * max(robust_sd(r[use]), 1e-9)
    r = yd[use] - b * Td[use]
    dof = max(int(use.sum()) - len(keep_g) - 1, 1)
    se = float(np.sqrt((r ** 2).sum() / dof / max((Td[use] ** 2).sum(), 1e-12)))
    return {"slope": round(b, 4), "se": round(se, 4), "n": int(use.sum()), "groups": len(keep_g),
            "T_spread_within_median": round(float(np.median([np.ptp(T[g == k]) for k in keep_g])), 1)}


def pooled_slope(y, T) -> Dict[str, Any]:
    return fe_slope(y, T, np.zeros(len(np.asarray(y))), min_spread=0.0)


def slope_with_sol(y, T, sol, knee=250.0) -> Dict[str, Any]:
    """Slope on T with the sol trend held (sol and sol after the knee as covariates): temperature follows the season,
    and the rig law has sol terms, so a pooled T slope can be a sol trend."""
    y, T, sol = (np.asarray(v, float) for v in (y, T, sol))
    ok = np.isfinite(y) & np.isfinite(T) & np.isfinite(sol)
    y, T, sol = y[ok], T[ok], sol[ok]
    if len(y) < 20:
        return {"slope": None, "se": None, "n": int(len(y))}
    A = np.c_[np.ones(len(y)), T - T.mean(), (sol - 1000) / 1000, np.maximum(sol - knee, 0) / 1000]
    use = np.ones(len(y), bool)
    for _ in range(2):
        c, *_ = np.linalg.lstsq(A[use], y[use], rcond=None)
        r = y - A @ c
        use = np.abs(r) < 4 * max(robust_sd(r[use]), 1e-9)
    c, *_ = np.linalg.lstsq(A[use], y[use], rcond=None)
    r = y[use] - A[use] @ c
    cov = np.linalg.inv(A[use].T @ A[use]) * (r ** 2).sum() / max(use.sum() - 4, 1)
    return {"slope": round(float(c[1]), 4), "se": round(float(np.sqrt(cov[1, 1])), 4), "n": int(use.sum()),
            "per_1000_sols": round(float(c[2]), 2), "corr_T_sol": round(float(np.corrcoef(T, sol)[0, 1]), 2)}


# ------------------------------------------------------------------------------------------------ A: deck
def deck_part(csv_path: Path) -> Dict[str, Any]:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    out: Dict[str, Any] = {"file": str(csv_path), "images": len(rows)}
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else np.nan       # noqa: E731
    for eye in ("L", "R"):
        rr = [r for r in rows if r["eye"] == eye]
        T = np.array([f(r, "T") for r in rr])
        sol = np.array([int(r["sol"]) for r in rr])
        for c in "xyz":
            y = np.array([f(r, f"w_model_{c}") for r in rr])
            out[f"N{eye}_{c}"] = {"pooled": pooled_slope(y, T), "with_sol_trend": slope_with_sol(y, T, sol), "within_sol": fe_slope(y, T, sol)}
    # common / differential: the two eyes of one pointing (same sol, nearest stem time)
    by = {}
    for r in rows:
        by.setdefault((r["sol"], r["stem"][2:].split("_")[1] if "_" in r["stem"] else r["stem"]), {})[r["eye"]] = r
    pairs = [(v["L"], v["R"]) for v in by.values() if "L" in v and "R" in v]
    out["pairs"] = len(pairs)
    if len(pairs) >= 20:
        T = np.array([(f(a, "T") + f(b, "T")) / 2 for a, b in pairs])
        for c in "xyz":
            wl = np.array([f(a, f"w_model_{c}") for a, _ in pairs]); wr = np.array([f(b, f"w_model_{c}") for _, b in pairs])
            out[f"common_{c}"] = pooled_slope((wl + wr) / 2, T)
            out[f"differential_{c}"] = pooled_slope((wl - wr) / 2, T)
    return out


# ------------------------------------------------------------------------------------------------ B, C: blocks
def find_blocks(root: Path) -> List[Path]:
    out = []
    for f in sorted(glob.glob(str(root / "mars2020_sol_*"))):
        p = Path(f)
        if (p / "colmap" / "run_done.json").is_file() and (p / "colmap" / "sparse" / "cahv_ba" / "images.bin").is_file():
            out.append(p)
    return out


def _project(cam, Xc: np.ndarray) -> np.ndarray:
    ok = Xc[:, 2] > 1e-6
    uv = np.full((len(Xc), 2), np.nan)
    if ok.any():
        try:
            uv[ok] = np.asarray(cam.img_from_cam(Xc[ok]), float)
        except TypeError:
            uv[ok] = np.asarray(cam.img_from_cam(Xc[ok, :2] / Xc[ok, 2:3]), float)
    return uv


def fit_rot_shift(cam, R, C, X, obs, huber=2.0) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Rotation (mdeg, camera axes) and principal-point shift (px) that best fit ``obs`` (the frame's tie points ``X``
    held): (w, d, rms px, sd of [w, d] from the normal equations).  Linearized (Gauss-Newton, 3 passes, Huber)."""
    p = np.zeros(5)
    for _ in range(3):
        Rn = Rv(p[:3] * MDEG) @ R
        Xc = (X - C) @ Rn.T
        uv = _project(cam, Xc) + p[3:]
        r = (obs - uv).ravel()
        J = np.zeros((len(r), 5))
        for k in range(3):
            e = np.zeros(3); e[k] = 1.0                       # 1 mdeg
            uvk = _project(cam, (X - C) @ (Rv(e * MDEG) @ Rn).T) + p[3:]
            J[:, k] = (uvk - uv).ravel()
        J[0::2, 3] = 1.0
        J[1::2, 4] = 1.0
        ok = np.isfinite(r) & np.all(np.isfinite(J), 1)
        a = np.abs(r[ok])
        s = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9))
        Jw, rw = J[ok] * np.sqrt(s)[:, None], r[ok] * np.sqrt(s)
        N = Jw.T @ Jw
        try:
            dp = np.linalg.solve(N, Jw.T @ rw)
        except np.linalg.LinAlgError:
            return np.full(3, np.nan), np.full(2, np.nan), float("nan"), np.full(5, np.nan)
        p = p + dp
    Rn = Rv(p[:3] * MDEG) @ R
    res = obs - (_project(cam, (X - C) @ Rn.T) + p[3:])
    rms = float(np.sqrt(np.nanmean((res ** 2).sum(1))))
    sig2 = np.nanmean(res ** 2)
    try:
        sd = np.sqrt(np.diag(np.linalg.inv(N)) * sig2)
    except np.linalg.LinAlgError:
        sd = np.full(5, np.nan)
    return p[:3], p[3:], rms, sd


def block_frames(folder: Path, labels: Dict[str, Any], chain: Dict[str, Any], min_nav=6, min_obs=60) -> List[Dict[str, Any]]:
    """Per Navcam frame of a block: B's leftover rotation (station frame out) and C's rotation + shift fit."""
    from scipy.spatial.transform import Rotation as Rot
    from rpp_studies.calibration.zcam_mast_head import chain_pose, read_block
    proj = json.loads((folder / "colmap" / "project.json").read_text(encoding="utf-8"))
    info = {i["stem"]: i for i in proj["images"]}
    rec = read_block(folder)
    frames = []
    for iid, im in rec.images.items():
        st = im.name[:-4] if im.name.endswith(".png") else im.name
        if st[:2] not in ("NL", "NR") or not im.has_pose:
            continue
        e, i = labels.get(st) or labels.get(st.upper()), info.get(st)
        if i is None:
            continue
        cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = np.asarray(cw.rotation.matrix(), float); C = -R.T @ np.asarray(cw.translation, float)
        T = i.get("camera_temperature_degC")
        fr = dict(blk=folder.name, stem=st, eye=st[1], st=i.get("station"), sol=i.get("sol"), T=float(T) if T is not None else np.nan,
                  R=R, C=C, az=None, el=None)
        if e and e.get("rsm") and e["rsm"].get("az_resolver") is not None:
            fr["az"], fr["el"] = e["rsm"]["az_resolver"], e["rsm"]["el_resolver"]
        # C: the frame's tie points
        cam = rec.cameras[im.camera_id]
        X, obs = [], []
        for p2 in im.points2D:
            if p2.has_point3D():
                X.append(rec.points3D[p2.point3D_id].xyz); obs.append(p2.xy)
        if len(X) >= min_obs:
            w, d, rms, sd = fit_rot_shift(cam, R, C, np.asarray(X, float), np.asarray(obs, float))
            scale = 5120.0 / float(cam.width)                 # full-resolution px
            fr.update(c_w=w, c_shift_px=d * scale, c_rms=rms * scale, c_sd=sd, c_n=len(X), width=int(cam.width))
        frames.append(fr)
    # B: per station, the block frame out (rotation mean + similarity on the centers), then the leftover rotation
    by: Dict[Any, List[Dict[str, Any]]] = {}
    for f in frames:
        if f["az"] is not None and np.isfinite(f["T"]):
            by.setdefault(f["st"], []).append(f)
    for st, F in by.items():
        if len(F) < min_nav:
            continue
        Rc = [chain_pose(chain, f["eye"], f["az"], f["el"], f["T"])[0] for f in F]
        Ms = np.array([f["R"].T @ r for f, r in zip(F, Rc)])        # block <- chain frame, one per frame
        Mr = Rot.from_matrix(Ms).mean().as_matrix()
        for f, r in zip(F, Rc):
            f["b_w"] = rv((f["R"] @ Mr) @ r.T) / MDEG                # camera axes: block pose (in chain frame) vs chain
    return frames


def blocks_part(folders: Sequence[Path], labels: Dict[str, Any], chain: Dict[str, Any], log=print) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    allf: List[Dict[str, Any]] = []
    for fo in folders:
        try:
            fr = block_frames(fo, labels, chain)
            allf += fr
            log(f"thermal split: {fo.name}: {len(fr)} Navcam frames, {sum('b_w' in f for f in fr)} with the chain, "
                f"{sum('c_w' in f for f in fr)} with tie points")
        except Exception as e:                               # noqa: BLE001
            log(f"thermal split: {fo.name}: skipped ({type(e).__name__}: {e})")
    out: Dict[str, Any] = {"blocks": len(folders), "frames": len(allf)}
    for eye in ("L", "R"):
        E = [f for f in allf if f["eye"] == eye]
        b = [f for f in E if "b_w" in f]
        c = [f for f in E if "c_w" in f and np.all(np.isfinite(f["c_shift_px"]))]
        stn = np.array([f"{f['blk']}|{f['st']}" for f in b])
        blk = np.array([f["blk"] for f in c])
        for k, ax in enumerate("xyz"):
            out[f"B_N{eye}_{ax}"] = fe_slope([f["b_w"][k] for f in b], [f["T"] for f in b], stn)
            out[f"C_rot_N{eye}_{ax}"] = fe_slope([f["c_w"][k] for f in c], [f["T"] for f in c], blk)
        for k, ax in enumerate(("cx", "cy")):
            out[f"C_shift_N{eye}_{ax}"] = fe_slope([f["c_shift_px"][k] for f in c], [f["T"] for f in c], blk)
        if c:
            out[f"C_N{eye}_shift_sd_px_median"] = np.round(np.nanmedian([f["c_sd"][3:] * 5120.0 / f["width"] for f in c], 0), 3).tolist()
            out[f"C_N{eye}_frames"] = len(c)
            out[f"C_N{eye}_T_range"] = [float(np.nanmin([f["T"] for f in c])), float(np.nanmax([f["T"] for f in c]))]
    return out, allf


# ------------------------------------------------------------------------------------------------ the comparison
def compare(deck: Dict[str, Any], blocks: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per eye and axis, every estimate in mdeg/degC (a shift d px about the image's y axis looks like a rotation about
    y of -d/f... sign by the camera axes: +x pitch moves points in +v, +y yaw moves them in -u - stated per line)."""
    rows = []
    for eye in ("L", "R"):
        for ax, sh, sgn in (("x", "cy", +1.0), ("y", "cx", -1.0), ("z", None, 0.0)):
            d = (deck.get(f"N{eye}_{ax}") or {}).get("pooled", {})
            dw = (deck.get(f"N{eye}_{ax}") or {}).get("within_sol", {})
            ds_ = (deck.get(f"N{eye}_{ax}") or {}).get("with_sol_trend", {})
            b = blocks.get(f"B_N{eye}_{ax}") or {}
            cr = blocks.get(f"C_rot_N{eye}_{ax}") or {}
            cs = blocks.get(f"C_shift_N{eye}_{sh}") or {} if sh else {}
            conv = (lambda v: None if v is None else round(sgn * v / (F_PX * MDEG), 3)) if sh else (lambda v: None)
            rows.append({"camera": f"N{eye}", "axis": ax, "deck_pooled": d.get("slope"), "deck_pooled_se": d.get("se"),
                         "deck_with_sol_trend": ds_.get("slope"), "deck_with_sol_trend_se": ds_.get("se"),
                         "deck_within_sol": dw.get("slope"), "deck_within_sol_se": dw.get("se"),
                         "blocks_rotation": b.get("slope"), "blocks_rotation_se": b.get("se"), "blocks_rotation_groups": b.get("groups"),
                         "blocks_image_rotation": cr.get("slope"), "blocks_image_rotation_se": cr.get("se"),
                         "blocks_pp_shift_px_per_C": cs.get("slope"), "blocks_pp_shift_se": cs.get("se"),
                         "blocks_pp_shift_as_mdeg_per_C": conv(cs.get("slope")), "pp_axis": sh})
    return rows


def report(res: Dict[str, Any], out: Path) -> None:
    L = ["# Thermal split: is the temperature drift of the Navcam pointing a mounting rotation or a principal-point shift?", "",
         f"Deck: {res['deck'].get('images')} images ({res['deck'].get('pairs')} L/R pairs). Blocks: {res['blocks'].get('blocks')} blocks, "
         f"{res['blocks'].get('frames')} Navcam frames. Chain `{res['chain']}`. f = {F_PX:.0f} px for px <-> mdeg.", "",
         "Slopes in mdeg/degC (pp shift in px/degC, and as mdeg/degC: +x pitch ~ +cy, +y yaw ~ -cx).", "",
         "| camera | axis | deck pooled | deck, sol trend held | deck within sol | blocks: rotation vs chain (station FE) | blocks: image rotation (block FE) | blocks: pp shift px/C | pp shift as mdeg/C |",
         "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, s: "" if v is None else (f"{v:+.3f} +- {s:.3f}" if s is not None else f"{v:+.3f}")   # noqa: E731
    for r in res["comparison"]:
        L.append(f"| {r['camera']} | {r['axis']} | {f(r['deck_pooled'], r['deck_pooled_se'])} | {f(r['deck_with_sol_trend'], r['deck_with_sol_trend_se'])} | {f(r['deck_within_sol'], r['deck_within_sol_se'])} | "
                 f"{f(r['blocks_rotation'], r['blocks_rotation_se'])} ({r['blocks_rotation_groups'] or 0} stations) | "
                 f"{f(r['blocks_image_rotation'], r['blocks_image_rotation_se'])} | {f(r['blocks_pp_shift_px_per_C'], r['blocks_pp_shift_se'])} | "
                 f"{'' if r['blocks_pp_shift_as_mdeg_per_C'] is None else r['blocks_pp_shift_as_mdeg_per_C']} |")
    L += ["", "Deck common (head) and differential (rig) parts, mdeg/C: " + json.dumps({k: res["deck"][k] for k in res["deck"] if k.startswith(("common", "differential"))}),
          "", "Per-frame principal-point shift precision (median sd, px): " + json.dumps({k: v for k, v in res["blocks"].items() if k.endswith("shift_sd_px_median")}),
          "", "**Reading.** " + res["reading"]]
    (out / "thermal_split.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def reading(rows) -> str:
    s = []
    for r in rows:
        if r["axis"] == "z":
            continue
        d, b, c = r["deck_with_sol_trend"], r["blocks_rotation"], r["blocks_pp_shift_as_mdeg_per_C"]
        ds, bs, cs = r["deck_with_sol_trend_se"] or 1, r["blocks_rotation_se"] or 1, (r["blocks_pp_shift_se"] or 1) / (F_PX * MDEG)
        sig = lambda v, e: v is not None and abs(v) > 3 * e                 # noqa: E731
        if not sig(d, ds):
            continue
        part = f"{r['camera']} {r['axis']}: deck {d:+.2f} mdeg/C (sol trend held)"
        if b is None and c is None:
            s.append(part + " - blocks not measured")
            continue
        if sig(c, cs) and not sig(b, bs):
            part += f" matches a principal-point shift ({r['pp_axis']} {r['blocks_pp_shift_px_per_C']:+.3f} px/C) - the law's thermal term"
        elif sig(b, bs) and not sig(c, cs):
            part += f" matches a rotation in the blocks ({b:+.2f} mdeg/C) - a thermal mounting / mast term"
        elif sig(b, bs) and sig(c, cs):
            part += " shows in both the blocks' rotation and principal point - mixed"
        else:
            part += " is not seen in the blocks"
        s.append(part)
    return "; ".join(s) + "." if s else "No deck slope is above 3 sigma once the sol trend is held."


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the blocks root (D:\\rover_blocks_f3)")
    ap.add_argument("--pf3", default=None)
    ap.add_argument("--deck", default=None)
    ap.add_argument("--chain", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    pf3 = Path(a.pf3) if a.pf3 else root / "camera_analysis" / "pf3"
    out = Path(a.out) if a.out else pf3 / "tests" / "thermal_split"
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pointing_split import find_chain
    chain, chain_file = find_chain(pf3, a.chain)
    deck_csv = Path(a.deck) if a.deck else pf3 / "tests" / "T6" / "pointing_split_z100" / "pointing_per_image.csv"
    deck = deck_part(deck_csv) if deck_csv.is_file() else {"missing": str(deck_csv)}
    labels_f = Path(a.labels) if a.labels else root / "camera_analysis" / "rover_frame_labels.json"
    labels = json.loads(labels_f.read_text(encoding="utf-8")) if labels_f.is_file() else {}
    folders = [Path(b) for b in a.blocks] if a.blocks else find_blocks(root)
    if a.max_blocks:
        folders = folders[:a.max_blocks]
    blocks, frames = blocks_part(folders, labels, chain)
    comp = compare(deck, blocks)
    res = {"chain": chain_file, "deck": deck, "blocks": blocks, "comparison": comp, "f_px": F_PX}
    res["reading"] = reading(comp)
    (out / "thermal_split.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with open(out / "thermal_split_frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "stem", "eye", "station", "sol", "T", "b_wx", "b_wy", "b_wz", "c_wx", "c_wy", "c_wz", "c_cx_px", "c_cy_px", "c_rms_px", "c_n"])
        for f in frames:
            bw = f.get("b_w", [np.nan] * 3); cw = f.get("c_w", [np.nan] * 3); cs = f.get("c_shift_px", [np.nan] * 2)
            w.writerow([f["blk"], f["stem"], f["eye"], f["st"], f["sol"], f["T"], *np.round(bw, 2), *np.round(cw, 2), *np.round(cs, 3),
                        round(f.get("c_rms", np.nan), 3), f.get("c_n", 0)])
    report(res, out)
    print(res["reading"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
