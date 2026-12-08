"""Does the Navcam rig have a thermal roll?  What drives the stereo roll of the simultaneous pairs (z116).

Christian, 8 Dec 2026: "we want to know for sure if ncam has a thermal roll component".

Input: pf3 test stereo_roll (z108) - per simultaneous pair, the rig rotation correction (pitch, yaw, roll, mdeg) that
the pair's epipolar fit puts on top of the law rig at the pair's temperature (the law has roll +0.03 mdeg/degC).  So a
temperature slope here is a slope the law misses.  Each pair is joined with its block's colmap/project.json for the
left image's pointing (prior_R_w2c, world z up) and the sun (sun_enu, solar elevation).

The models (weighted least squares, weights 1 / max(sd, 0.3 mdeg)^2; the sds by a bootstrap over stations):
  A  roll ~ T + sol                        (what a temperature fit sees)
  B  roll ~ T + sol + local time           (time of day and temperature rise together: corr 0.45, 0.67 in a station)
  C  within station: roll ~ T + local time + sun side + sun ahead   (each station's mean taken out)
  D  within a 20-minute window at a station: roll ~ sun side + sun ahead + pointing elevation (+ the match layout)
     - the temperature is the same there (sd 0.4 degC), only the head's pointing against the sun changes
  E  the front Hazcams (fixed to the body, under the deck) through the same models: the control
sun side = the sun's direction in the left camera's frame along +x (toward the right camera); sun ahead = along +z.

Writes navcam_roll_drivers.md / .json and navcam_roll_drivers.png.  Reads only; changes nothing.

    python scripts/dev/pf3/navcam_roll_drivers.py --pf3 D:\\rover_blocks_f3\\camera_analysis\\pf3 --root D:\\rover_blocks_f3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MDEG_TO_URAD = np.pi / 180.0 * 1e-3 * 1e6        # 17.45 µrad per mdeg
EDGE_PX = 2560.0                                 # full-resolution px from the image center to the left or right edge


def load_pairs(csv_path: Path, root: Path, prefix: str):
    import pandas as pd
    d = pd.read_csv(csv_path).drop_duplicates(["block", "pair"])
    hm = d["lmst"].astype(str).str.extract(r"M(\d+):(\d+)").astype(float)
    d["hour"] = hm[0] + hm[1] / 60.0
    d["sol_k"] = d["sol"] / 1000.0
    d["key"] = d["block"].astype(str) + "|" + d["station"].astype(str)
    rows = []
    for blk in sorted(d["block"].unique()):
        f = root / blk / "colmap" / "project.json"
        if not f.is_file():
            continue
        for im in json.loads(f.read_text(encoding="utf-8")).get("images", []):
            if not str(im.get("stem", "")).startswith(prefix) or im.get("prior_R_w2c") is None or im.get("sun_enu") is None:
                continue
            R, s = np.asarray(im["prior_R_w2c"], float), np.asarray(im["sun_enu"], float)
            c = R @ s
            rows.append({"block": blk, "pair": str(im.get("sclk_key")), "sun_x": c[0], "sun_z": c[2],
                         "elev": float(np.degrees(np.arcsin(np.clip(R[2, 2], -1, 1)))),
                         "sun_elev": im.get("solar_elevation_deg")})
    g = pd.DataFrame(rows).drop_duplicates(["block", "pair"])
    d["pair"] = d["pair"].astype(str)
    m = d.merge(g, on=["block", "pair"], how="inner")
    med = m["roll_mdeg"].median()
    mad = 1.4826 * np.median(np.abs(m["roll_mdeg"] - med))
    m = m[np.abs(m["roll_mdeg"] - med) < 5 * mad].copy()
    m["logn"] = np.log(m["n"].clip(lower=1))
    m["slot"] = m["key"] + "|" + (m["hour"] * 3).round().astype(int).astype(str)
    return d, m


def _wls(df, cols, y, sdcol):
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols])
    w = np.sqrt(1.0 / np.maximum(df[sdcol].values, 0.3) ** 2)
    return np.linalg.lstsq(X * w[:, None], df[y].values * w, rcond=None)[0]


def fit(df, cols, y="roll_mdeg", sdcol="roll_sd", group="key", nb=300, seed=1) -> Dict[str, Any]:
    b0 = _wls(df, cols, y, sdcol)
    groups = df[group].values
    idx = {s: np.where(groups == s)[0] for s in np.unique(groups)}
    keys = list(idx)
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(nb):
        pick = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        B.append(_wls(df.iloc[pick], cols, y, sdcol))
    sd = np.std(B, 0)
    return {"n": int(len(df)), "groups": len(keys),
            "terms": {c: {"value": float(b), "sd": float(s), "z": float(b / s) if s > 0 else None}
                      for c, b, s in zip(cols, b0[1:], sd[1:])}}


def demean(df, cols, by):
    o = df.copy()
    for c in cols:
        o[c] = df[c] - df.groupby(by)[c].transform("mean")
    return o


def models(m, y="roll_mdeg", sdcol="roll_sd") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["A_T_sol"] = fit(m, ["T", "sol_k"], y, sdcol)
    out["B_T_sol_hour"] = fit(m, ["T", "sol_k", "hour"], y, sdcol)
    cols = ["T", "hour", "sun_x", "sun_z", "elev"]
    out["C_within_station"] = fit(demean(m, [y] + cols, "key"), cols, y, sdcol)
    out["C0_within_station_T_only"] = fit(demean(m, [y, "T"], "key"), ["T"], y, sdcol)
    ns = m.groupby("slot").size()
    ms = m[m["slot"].isin(ns[ns >= 4].index)]
    if len(ms) > 50:
        c2 = ["sun_x", "sun_z", "elev", "row_mean_px", "col_sd_px", "logn", "rms_urad"]
        c2 = [c for c in c2 if c in ms.columns]
        w = demean(ms, [y, "T"] + c2, "slot")
        out["D_within_20min"] = fit(w, c2, y, sdcol)
        out["D_within_20min"]["T_sd_inside_degC"] = float(w["T"].std())
        out["D_within_20min"]["sun_x_sd_inside"] = float(w["sun_x"].std())
    hb = m.groupby(np.floor(m["hour"]).clip(8, 17))[y].agg(["median", "size"])
    out["by_hour"] = {int(k): {"median_mdeg": float(v["median"]), "n": int(v["size"])} for k, v in hb.iterrows()}
    return out


def verdict(res: Dict[str, Any]) -> List[str]:
    N = res.get("N", {})
    lines = []
    A, B, C = N.get("A_T_sol", {}).get("terms", {}), N.get("B_T_sol_hour", {}).get("terms", {}), N.get("C_within_station", {}).get("terms", {})
    if A and B and C:
        lines.append(f"Temperature alone: roll {A['T']['value']:+.3f} ± {A['T']['sd']:.3f} mdeg/degC beyond the law.  With local "
                     f"time: {B['T']['value']:+.3f} ± {B['T']['sd']:.3f}; within a station with time and sun: "
                     f"{C['T']['value']:+.3f} ± {C['T']['sd']:.3f} mdeg/degC.")
        lines.append(f"Local time: {C['hour']['value']:+.2f} ± {C['hour']['sd']:.2f} mdeg per hour within a station "
                     f"({C['hour']['value'] * MDEG_TO_URAD:+.0f} µrad, {C['hour']['value'] * MDEG_TO_URAD * 1e-6 * EDGE_PX:+.3f} px at the image edge).")
    D = N.get("D_within_20min", {}).get("terms", {})
    if D:
        lines.append(f"Inside 20 minutes at one station (temperature sd {N['D_within_20min']['T_sd_inside_degC']:.2f} degC): sun side "
                     f"{D['sun_x']['value']:+.2f} ± {D['sun_x']['sd']:.2f}, sun ahead {D['sun_z']['value']:+.2f} ± {D['sun_z']['sd']:.2f} "
                     "mdeg per unit, with the match layout and quality in the fit.")
    F = res.get("F", {}).get("C_within_station", {}).get("terms", {})
    if F:
        lines.append(f"Front Hazcams (body-fixed control), within station: T {F['T']['value']:+.3f} ± {F['T']['sd']:.3f} mdeg/degC, hour "
                     f"{F['hour']['value']:+.2f} ± {F['hour']['sd']:.2f}, sun side {F['sun_x']['value']:+.2f} ± {F['sun_x']['sd']:.2f}.")
    tz = abs(C.get("T", {}).get("z") or 0) if C else 0
    if C and D:
        sun = max(abs(D["sun_x"]["z"] or 0), abs(D["sun_z"]["z"] or 0))
        if sun > 4 and (C["T"]["value"] <= 0 or tz < 2):
            lines.append("Reading: no roll that follows the camera temperature beyond the law's; the roll follows the time of day and "
                         "the sun's side of the head instead, at a fixed temperature - uneven solar heating of the camera bar (or a "
                         "lighting-dependent measurement effect), which the camera temperature does not see.")
    return lines


def figure(mN, mF, out: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                        # noqa: BLE001
        return None
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for m, lab, col in ((mN, "Navcam (RSM head)", "#1f77b4"), (mF, "front Hazcam (body)", "#d62728")):
        if m is None or not len(m):
            continue
        h = np.floor(m["hour"]).clip(8, 17)
        g = m.groupby(h)["roll_mdeg"]
        md, n = g.median(), g.size()
        q = g.quantile(0.75) - g.quantile(0.25)
        se = 1.2533 * q / 1.349 / np.sqrt(n)
        ok = n >= 15
        ax[0].errorbar(md.index[ok] + 0.5, md[ok], yerr=se[ok], marker="o", ms=3, lw=1, capsize=2, color=col, label=lab)
    ax[0].axhline(0, color="0.6", lw=0.6, ls="--")
    ax[0].set_xlabel("local mean solar time (h)")
    ax[0].set_ylabel("stereo roll beyond the law (mdeg)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("roll by time of day (median ± se)", loc="left", fontsize=8)
    ns = mN.groupby("slot").size()
    ms = mN[mN["slot"].isin(ns[ns >= 4].index)]
    if len(ms) > 50:
        w = demean(ms, ["roll_mdeg", "sun_x"], "slot")
        bins = np.quantile(w["sun_x"], np.linspace(0, 1, 9))
        c = 0.5 * (bins[1:] + bins[:-1])
        b = np.digitize(w["sun_x"], bins[1:-1])
        md = [np.median(w["roll_mdeg"][b == i]) for i in range(len(c))]
        se = [1.2533 * np.std(w["roll_mdeg"][b == i]) / np.sqrt(max((b == i).sum(), 1)) for i in range(len(c))]
        ax[1].errorbar(c, md, yerr=se, marker="o", ms=3, lw=1, capsize=2, color="#1f77b4")
        ax[1].axhline(0, color="0.6", lw=0.6, ls="--")
        ax[1].set_xlabel("sun toward the right camera\n(20-min window, mean removed)")
        ax[1].set_ylabel("Navcam roll, mean removed (mdeg)")
        ax[1].set_title(f"same temperature, different pointing ({len(ms)} pairs)", loc="left", fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = out / "navcam_roll_drivers.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def run(pf3: Path, root: Path, out: Path) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}
    mN = mF = None
    for inst, prefix in (("N", "NL"), ("F", "FL")):
        f = pf3 / "tests" / f"stereo_roll_{inst}" / "stereo_roll_pairs.csv"
        if not f.is_file():
            res[inst] = {"missing": str(f)}
            continue
        d, m = load_pairs(f, root, prefix)
        res[inst] = models(m)
        res[inst]["pairs"] = {"in_table": int(len(d)), "joined_and_kept": int(len(m)), "stations": int(m["key"].nunique())}
        if inst == "N":
            mN = m
            for ang, sdc in (("pitch_mdeg", "pitch_sd"), ("yaw_mdeg", "yaw_sd")):
                ns = m.groupby("slot").size()
                ms = m[m["slot"].isin(ns[ns >= 4].index)]
                res["N"][f"D_within_20min_{ang}"] = fit(demean(ms, [ang, "sun_x", "sun_z"], "slot"), ["sun_x", "sun_z"], ang, sdc)
        else:
            mF = m
    res["verdict"] = verdict(res)
    fig = figure(mN, mF, out) if mN is not None else None
    (out / "navcam_roll_drivers.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = ["# Navcam stereo roll: temperature, time of day or sun?", "", *[f"- {x}" for x in res["verdict"]], "",
          "Units: mdeg (1 mdeg = 17.45 µrad; at the image edge, 2560 full-resolution px from the center, 0.045 px of "
          "vertical disparity per mdeg of roll).  sds: bootstrap over stations.", ""]
    for inst in ("N", "F"):
        r = res.get(inst, {})
        md += [f"## {'Navcam' if inst == 'N' else 'Front Hazcam'}", "", f"pairs: {r.get('pairs')}", "",
               "| model | term | value | sd | z |", "|---|---|---|---|---|"]
        for k, v in r.items():
            if isinstance(v, dict) and "terms" in v:
                for t, x in v["terms"].items():
                    md.append(f"| {k} | {t} | {x['value']:+.3f} | {x['sd']:.3f} | {x['z']:+.1f} |" if x["z"] is not None else
                              f"| {k} | {t} | {x['value']:+.3f} | {x['sd']:.3f} | |")
        if r.get("by_hour"):
            md += ["", "median roll by hour: " + ", ".join(f"{h} h {v['median_mdeg']:+.1f} (n {v['n']})" for h, v in r["by_hour"].items())]
        md.append("")
    if fig:
        md += [f"![roll drivers]({fig.name})", ""]
    (out / "navcam_roll_drivers.md").write_text("\n".join(md), encoding="utf-8")
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pf3", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="the blocks' root (each block's colmap/project.json)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = run(a.pf3, a.root, a.out or a.pf3 / "tests" / "navcam_roll_drivers")
    print("\n".join(res["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
