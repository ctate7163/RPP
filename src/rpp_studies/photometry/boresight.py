"""Sun geometry at the boresight of every frame, and the first look at the opposition surge (1.1.0, 1 Dec 2026).

Christian, 16:01: "low phase angles and low incidence angles mean shadows are less likely. It also means that
opposition surge is more likely to brighten the image. That opposition surge would be a good thing to measure. the
phase angle should be for the boresight pixel. That might change over the FOV, but that is a second order effect."

At the boresight pixel, on level ground:
* phase g - the angle at the surface between the Sun and the camera: acos(s . -b), s the Sun's direction (ENU, from
  the label's SOLAR_AZIMUTH / ELEVATION), b the boresight (the camera model's A, in the site frame)
* incidence i = 90 deg - the Sun's elevation; emission e = acos(-b_up) (NaN when the boresight looks above the horizon)

``frame_geometry`` gives these from a PDS label (the mask training set: frames by product name); ``block_geometry``
from a block's manifest (its records hold sun_enu and the boresight azimuth / elevation).

``opposition`` (blocks of a root): for each Navcam frame (a sample per block, spread over phase) the terrain of the
central quarter of the frame, its radiance from the 8-bit product (the encoding undone: gamma, offset, scale, white
balance, the tau / zenith scale, the Sun's distance), a Lommel-Seeliger normalization for i and e, and the share of
that terrain in shadow (darker than half its median).  The reflectance is then referred to each block's own level at
30-60 deg phase (one block, one terrain), so the curve against g is the phase function at the boresight: a rise below
~10 deg is the opposition surge; the shadow share against g and i shows where shadows hide.

    python -m rpp_studies.photometry.boresight D:\\rover_blocks_f3 --out OUT [--per-block 60]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

GEOMETRY_VERSION = 1
CENTRE_FRACTION = 0.25          # the central part of the frame (each side) taken as "the boresight"
TERRAIN_PROB = 200              # mask probability (0-255 P(terrain)) above which a pixel is terrain
SHADOW_REL = 0.5                # a terrain pixel darker than this share of the window's median is shadow
REFER_PHASE = (30.0, 60.0)      # each block's reflectance is referred to its median in this phase range


def enu_from_az_el(az_deg: float, el_deg: float) -> np.ndarray:
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def angles(sun_enu, bore_enu) -> Dict[str, float]:
    """phase, incidence, emission (deg) at the boresight on level ground."""
    s = np.asarray(sun_enu, float); s = s / np.linalg.norm(s)
    b = np.asarray(bore_enu, float); b = b / np.linalg.norm(b)
    g = math.degrees(math.acos(float(np.clip(np.dot(s, -b), -1, 1))))
    i = 90.0 - math.degrees(math.asin(float(np.clip(s[2], -1, 1))))
    e = math.degrees(math.acos(float(np.clip(-b[2], -1, 1)))) if b[2] < 0 else float("nan")
    return {"phase_deg": g, "incidence_deg": i, "emission_deg": e, "sun_elevation_deg": 90.0 - i}


def frame_geometry(img_path) -> Dict[str, Any]:
    """From a PDS product's label: the Sun and the boresight in the site frame, and the angles at the boresight; also
    the Sun's direction in the camera frame (x right, y down, z forward) for a network prior."""
    from rpp.camera import P_NED_ENU, quat_wxyz_to_rotation
    from rpp.labels import label_float, label_get, read_pds
    L, _ = read_pds(Path(img_path), load_image=False)
    az = label_float(L, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_AZIMUTH")
    el = label_float(L, "SITE_DERIVED_GEOMETRY_PARMS.SOLAR_ELEVATION")
    gcm = label_get(L, "GEOMETRIC_CAMERA_MODEL")
    rcs = label_get(L, "ROVER_COORDINATE_SYSTEM")
    if az is None or el is None or gcm is None or rcs is None:
        raise ValueError("no solar angles, camera model or rover frame in the label")
    A = np.asarray(gcm["MODEL_COMPONENT_2"], float)
    H = np.asarray(gcm["MODEL_COMPONENT_3"], float)
    R = quat_wxyz_to_rotation(rcs["ORIGIN_ROTATION_QUATERNION"]).as_matrix()     # rover nav -> site (NED)
    b = P_NED_ENU @ (R @ A)
    s = enu_from_az_el(az, el)
    out = {"solar_azimuth_deg": az, "solar_elevation_deg": el, "boresight_enu": b.tolist(), "sun_enu": s.tolist(),
           "lmst": str(label_get(L, "LOCAL_MEAN_SOLAR_TIME", default="")), **angles(s, b)}
    # camera axes in ENU: z = A; x = H' direction (CAHV: H = hc A + hs H'), y = z x x
    hp = H - np.dot(H, A) * A
    x = P_NED_ENU @ (R @ (hp / np.linalg.norm(hp)))
    z = b / np.linalg.norm(b)
    y = np.cross(z, x)
    out["sun_cam"] = [float(np.dot(s, x)), float(np.dot(s, y)), float(np.dot(s, z))]
    return out


def block_records(block: Path) -> List[Dict[str, Any]]:
    m = json.loads((block / "processed" / "mppp_manifest_v1p0.json").read_text(encoding="utf-8"))
    return [r for r in m.get("images", []) if isinstance(r, dict)]


def record_angles(r: Dict[str, Any]) -> Optional[Dict[str, float]]:
    p = r.get("pose") or {}
    if r.get("sun_enu") is None or p.get("boresight_azimuth_deg") is None:
        return None
    return angles(r["sun_enu"], enu_from_az_el(p["boresight_azimuth_deg"], p["boresight_elevation_deg"]))


def to_radiance(img8: np.ndarray, color: Dict[str, Any], rec: Dict[str, Any]) -> np.ndarray:
    """The 8-bit product back to radiance (rpp.radiometry.quantize undone; the white balance, brightness and the
    tau / zenith scale of image.py undone), BGR order."""
    a = img8.astype(np.float64)
    if color.get("apply_gamma"):
        g = float(color["gamma"])
        a = (np.clip(a, 0, None) / 256.0 ** (1.0 - 1.0 / g)) ** g
    lin16 = (a - float(color["offset_int8_to_int16"])) * float(color["scale_int8_to_int16"])
    rad = lin16 / float(color["scale_rad_to_int16"])
    wb = np.asarray(rec.get("white_balance") or [1, 1, 1], float)[::-1]            # RGB -> the BGR of OpenCV
    rad = rad / (wb.reshape(1, 1, 3) * float(rec.get("brightness") or 1.0))
    if rec.get("scale_zenith"):
        rad = rad * float(rec["scale_zenith"])
    return rad


def opposition(root: Path, out: Path, per_block: int = 60, log=print) -> Dict[str, Any]:
    import cv2
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    blocks = sorted(d for d in root.glob("mars2020_sol_*") if (d / "processed" / "mppp_manifest_v1p0.json").is_file())
    for blk in blocks:
        try:
            cfg = json.loads((blk / "processed" / "mppp_config_v1p0.json").read_text(encoding="utf-8"))
            color = (cfg.get("config") or {}).get("color") or cfg.get("color") or {}   # the saved config nests it (1 Dec: KeyError)
            recs = []
            for r in block_records(blk):
                fn = r.get("filename") or {}
                if fn.get("family") != "N" or fn.get("thumbnail"):
                    continue
                a = record_angles(r)
                if a is None or not math.isfinite(a["emission_deg"]) or a["emission_deg"] > 85 or a["incidence_deg"] > 85:
                    continue
                recs.append((r, a))
        except Exception as e:                                   # noqa: BLE001
            log(f"opposition: {blk.name} skipped ({type(e).__name__}: {e})")
            continue
        if not recs:
            continue
        recs.sort(key=lambda ra: ra[1]["phase_deg"])            # a sample spread over phase
        pick = recs if len(recs) <= per_block else [recs[int(k)] for k in np.linspace(0, len(recs) - 1, per_block)]
        for r, a in pick:
            png = blk / "processed" / ((r.get("outputs") or {}).get("PNG8") or "")
            mp = blk / "processed" / ((r.get("outputs") or {}).get("mask_prob") or "")
            im = cv2.imread(str(png), cv2.IMREAD_COLOR) if png.is_file() else None
            if im is None:
                continue
            pr = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.is_file() else None
            h, w = im.shape[:2]
            y0, y1 = int(h * (0.5 - CENTRE_FRACTION / 2)), int(h * (0.5 + CENTRE_FRACTION / 2))
            x0, x1 = int(w * (0.5 - CENTRE_FRACTION / 2)), int(w * (0.5 + CENTRE_FRACTION / 2))
            win = im[y0:y1, x0:x1]
            ok = win.min(axis=2) > 0
            if pr is not None and pr.shape == im.shape[:2]:
                ok &= pr[y0:y1, x0:x1] >= TERRAIN_PROB
            if ok.sum() < 500:
                continue
            L = to_radiance(win, color, r).mean(axis=2)[ok]
            d = float(r.get("d_mars_au") or 1.524)
            med = float(np.median(L))
            mu0, mu = math.cos(math.radians(a["incidence_deg"])), math.cos(math.radians(a["emission_deg"]))
            refl = med * d * d                                   # radiance x d^2: per unit of sunlight
            rows.append({"block": blk.name, "name": (r.get("filename") or {}).get("stem"), "sol": r.get("sol"),
                         "lmst_h": r.get("lmst_h"), **{k: round(v, 3) for k, v in a.items()},
                         "radiance_median": med, "reflectance": refl, "refl_ls": refl * (mu0 + mu) / max(mu0, 1e-3),
                         "refl_lambert": refl / max(mu0, 1e-3),
                         "shadow_frac": float((L < SHADOW_REL * med).mean()), "terrain_px": int(ok.sum()),
                         "exposure_ms": r.get("exposure_duration_ms"), "tau": r.get("tau_estimated")})
        log(f"opposition: {blk.name} - {sum(1 for x in rows if x['block'] == blk.name)} frames")
    # each block referred to its own level at REFER_PHASE (one block, one terrain)
    for b in {r["block"] for r in rows}:
        rb = [r for r in rows if r["block"] == b]
        ref = [r["refl_ls"] for r in rb if REFER_PHASE[0] <= r["phase_deg"] <= REFER_PHASE[1]]
        lvl = float(np.median(ref)) if len(ref) >= 3 else float("nan")
        for r in rb:
            r["refl_rel"] = r["refl_ls"] / lvl if math.isfinite(lvl) and lvl > 0 else float("nan")
    keys = ["block", "name", "sol", "lmst_h", "phase_deg", "incidence_deg", "emission_deg", "sun_elevation_deg",
            "radiance_median", "reflectance", "refl_ls", "refl_lambert", "refl_rel", "shadow_frac", "terrain_px",
            "exposure_ms", "tau"]
    with open(out / "opposition_boresight.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    summ = summarize(rows)
    (out / "opposition_boresight.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    try:
        plot(rows, out / "opposition_boresight.png")
    except Exception as e:                                       # noqa: BLE001
        log(f"opposition: no figure ({type(e).__name__}: {e})")
    log(f"opposition: {len(rows)} frames in {len({r['block'] for r in rows})} blocks; {summ.get('note', '')}")
    return summ


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    g = np.array([r["phase_deg"] for r in rows], float)
    rr = np.array([r.get("refl_rel", np.nan) for r in rows], float)
    sh = np.array([r["shadow_frac"] for r in rows], float)
    edges = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (g >= lo) & (g < hi) & np.isfinite(rr)
        if k.sum():
            bins.append({"phase": [lo, hi], "n": int(k.sum()), "refl_rel_median": float(np.median(rr[k])),
                         "shadow_frac_median": float(np.median(sh[(g >= lo) & (g < hi)]))})
    low = [b for b in bins if b["phase"][1] <= 10]
    note = (f"below 10 deg phase: {sum(b['n'] for b in low)} frames, reflectance x{np.median([b['refl_rel_median'] for b in low]):.3f} "
            f"of the 30-60 deg level" if low else "no frame below 10 deg phase at the boresight")
    return {"version": GEOMETRY_VERSION, "frames": len(rows), "bins": bins, "note": note}


def plot(rows: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = np.array([r["phase_deg"] for r in rows], float)
    rr = np.array([r.get("refl_rel", np.nan) for r in rows], float)
    sh = np.array([r["shadow_frac"] for r in rows], float)
    inc = np.array([r["incidence_deg"] for r in rows], float)
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
    sc = a.scatter(g, rr, c=inc, s=8, cmap="viridis", vmin=0, vmax=85, alpha=0.7)
    for lo, hi in zip(range(0, 180, 5), range(5, 185, 5)):
        k = (g >= lo) & (g < hi) & np.isfinite(rr)
        if k.sum() >= 5:
            a.plot([(lo + hi) / 2], [np.median(rr[k])], "s", color="k", ms=5)
    a.axhline(1.0, color="0.5", lw=0.8, ls="--")
    a.set_ylabel("reflectance at the boresight, Lommel-Seeliger,\nrelative to the block's 30-60 deg phase level")
    a.set_title("A. Navcam terrain at the boresight against phase angle (squares: 5 deg bin medians)", loc="left", fontsize=10)
    a.set_ylim(0.4, 2.0)
    b.scatter(g, sh, c=inc, s=8, cmap="viridis", vmin=0, vmax=85, alpha=0.7)
    b.set_ylabel("share of the terrain in shadow\n(darker than half the window's median)")
    b.set_xlabel("phase angle at the boresight [deg]")
    b.set_title("B. Shadow share against phase angle", loc="left", fontsize=10)
    fig.colorbar(sc, ax=[a, b], label="incidence angle [deg]", shrink=0.8)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.photometry.boresight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-block", type=int, default=60)
    a = ap.parse_args(argv)
    opposition(Path(a.root), Path(a.out), a.per_block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
