"""Navcam rig: the block joint against the deck joint (1.1.1, Christian, 4 Dec 2026: "make a figure that compare the
block joint and deck joint results for ncam").

Two independent measurements of the Navcam stereo rig over the mission:
  block joint  the tied Navcam joint of the blocks (pf3's final loop, ``N<k>``): the drift law (rates with the early
               hinge at sol 250) and the rig of every block epoch (``rig_residuals.json``: the rig rotation free with
               the cameras held, the epochs of >= ``epoch_min_frames`` frames; the temperature-bin rigs too, small)
  deck joint   the rover-deck joint (``D<k>/all_rig.json``): one rig per end-of-drive station from the deck targets,
               the fiducials and the mast chain, with its own knee-250 fit
The panels carry generic titles and legends; the run's numbers (rates, sd, counts) are returned and written beside the
figure as JSON for the caption (Christian, 4 Dec 2026).  Every panel spans -30 to +30 mdeg.  Each angle is drawn
relative to its method's own rig at sol 0 (the block law's 0, the deck fit's intercept), with its
method's temperature term removed to T0, so the two sets are on one axis.  Panel D: the yaw against temperature
(the rig's stereo pointing law), both methods; the deck line fitted there to every station.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from rpp.calib.constrain import FIG_DPI, IFOV_MDEG, NAVCAM_T0_DEGC, _plt, drift_offset_rel, panel_letters

PathLike = Union[str, Path]
ANGLES = ("pitch", "yaw", "roll")
YLIM = (-30.0, 30.0)                       # every panel (Christian, 4 Dec 2026)


def find_inputs(study: PathLike) -> Optional[Dict[str, Path]]:
    """For a pf3 Navcam loop folder ``.../pf3/N<k>`` (or its ``navcam_joint``): the block joint's rig file and rig
    residuals and the same loop's deck rigs ``.../pf3/D<k>/all_rig.json``; None when one is missing."""
    s = Path(study)
    if s.name == "navcam_joint":
        s = s.parent
    if not (s.name[:1] == "N" and s.name[1:].isdigit()):
        return None
    k = s.name[1:]
    out = {"rig": s / "navcam_joint" / "M2020_N_rig.json", "residuals": s / "rig_residuals.json",
           "deck": s.parent / f"D{k}" / "all_rig.json"}
    if not out["residuals"].is_file():
        out["residuals"] = s / "navcam_joint" / "rig_residuals.json"
    return out if all(p.is_file() for p in out.values()) else None


def _deck_fit(deck: Dict[str, Any], ang: str) -> Dict[str, float]:
    return (deck.get("law_candidate") or {}).get(ang) or (deck["angles"][ang].get("knee250") or {})


def _deck_line(f: Dict[str, Any], s: np.ndarray, ang: str) -> np.ndarray:
    """The deck fit without its intercept: rate_before min(sol, knee) + rate_after max(sol - knee, 0) (roll: linear)."""
    if "rate_before" in f:
        kn = float(f.get("knee_sol", 250.0))
        return 1e-3 * (f["rate_before"] * np.minimum(s, kn) + f["rate_after"] * np.maximum(s - kn, 0.0))
    return 1e-3 * float(f.get("rate", 0.0)) * s


def figure(rig: Dict[str, Any], rr: Dict[str, Any], deck: Dict[str, Any], path: PathLike, label: str = "",
           dpi: int = FIG_DPI, T0: float = NAVCAM_T0_DEGC) -> Dict[str, Any]:
    """Draw the comparison (2 x 2: pitch, yaw, roll against sol; yaw against temperature); returns the rates."""
    plt = _plt()
    drift = rig["drift"]
    th = rig.get("thermal") or {}
    EP = rr.get("epochs") or rr["blocks"]
    U = rr["blocks"]
    rows = [r for r in deck["rows"] if all(r.get(f"{a}_mdeg") is not None for a in ANGLES)]
    left = {a: set((deck["angles"].get(a) or {}).get("left_out") or []) for a in ANGLES}
    ds = np.array([r["sol"] for r in rows], float)
    dT = np.array([r["T"] for r in rows], float)
    es = np.array([b["sol_median"] for b in EP], float)
    eT = np.array([b["T_median_degC"] for b in EP], float)
    us = np.array([b["sol_median"] for b in U], float)
    ss = np.linspace(0, 2050, 400)
    knot = float(drift.get("knot_sol") or 250.0)
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6))
    panels = {"pitch": axs[0][0], "roll": axs[0][1], "yaw": axs[1][0]}
    stats: Dict[str, Any] = {}
    for ang, ax in panels.items():
        f = _deck_fit(deck, ang)
        a0 = float(f.get("a_mdeg", 0.0))
        kT = float(f.get("per_degC", 0.0))
        dy = np.array([r[f"{ang}_mdeg"] for r in rows], float) - a0 - kT * (dT - T0)
        out = np.array([r["tag"] in left[ang] for r in rows])
        ey = np.array([b[f"{ang}_mdeg"] for b in EP], float) + drift_offset_rel(drift, ang, es)
        uy = np.array([b[f"{ang}_mdeg"] for b in U], float) + drift_offset_rel(drift, ang, us)
        ax.plot(ds[~out], dy[~out], "o", ms=3.2, color="0.25", alpha=0.75, label="deck joint, per station")
        if out.any():
            ax.plot(ds[out], dy[out], "o", ms=3.2, mfc="none", color="0.25", label="deck joint, outside its fit")
        ax.plot(us, uy, ".", ms=3, color="C0", alpha=0.35, label="block joint, per temperature bin")
        ax.plot(es, ey, "o", ms=5, color="C0", mec="white", mew=0.5,
                label="block joint, per epoch")
        ax.plot(ss, _deck_line(f, ss, ang), "-", color="0.25", lw=1.6, label="deck joint fit")
        ax.plot(ss, drift_offset_rel(drift, ang, ss), "-", color="C3", lw=1.6, label="block joint law")
        # rates and their difference
        b_late = 1e3 * float(drift.get(f"{ang}_mdeg_per_sol") or 0.0)
        b_early = drift.get(f"{ang}_early_mdeg_per_sol")
        d_late = float(f.get("rate_after", f.get("rate", 0.0)))
        d_late_se = float(f.get("se_after", f.get("se", 0.0)) or 0.0)
        txt = f"{ang}: block {b_late:+.2f}, deck {d_late:+.2f} ± {d_late_se:.2f} mdeg/1000 sol after sol {knot:.0f}"
        st = {"block_after": b_late, "deck_after": d_late, "deck_after_se": d_late_se}
        if b_early is not None and "rate_before" in f:
            de, dse = float(f["rate_before"]), float(f.get("se_before") or 0.0)
            txt += f"\nbefore: block {1e3 * b_early:+.1f}, deck {de:+.1f} ± {dse:.1f} (z {(1e3 * b_early - de) / dse:+.1f})" if dse else ""
            st.update(block_before=1e3 * b_early, deck_before=de, deck_before_se=dse)
        r_b = ey - drift_offset_rel(drift, ang, es)
        r_d = dy[~out] - _deck_line(f, ds[~out], ang)
        st.update(sd_block_epochs=float(r_b.std(ddof=1)), sd_deck_stations=float(r_d.std(ddof=1)), n_deck=int((~out).sum()),
                  n_deck_out=int(out.sum()))
        stats[ang] = st
        txt = {"pitch": "Pitch", "roll": "Roll", "yaw": f"Yaw (at {T0:.0f} °C)"}[ang]
        ax.set_title(txt, fontsize=10)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(knot, color="0.4", ls="--", lw=0.8)
        ax.set_xlim(0, 2050)
        ax.set_ylim(*YLIM)
        ax.set_xlabel("sol", fontsize=8)
        ax.set_ylabel("relative to the rig at sol 0 (mdeg)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc={"pitch": "lower right", "roll": "lower left"}.get(ang, "upper left"),
                  ncol=2 if ang == "yaw" else 1)
        ax.secondary_yaxis("right", functions=(lambda m: m / IFOV_MDEG, lambda p: p * IFOV_MDEG)).set_ylabel(
            "Navcam IFOV equivalent (px)", fontsize=8)
    # D: yaw against temperature, each method's drift removed; the deck line fitted here to every station
    ax = axs[1][1]
    f = _deck_fit(deck, "yaw")
    dyT = np.array([r["yaw_mdeg"] for r in rows], float) - float(f.get("a_mdeg", 0.0)) - _deck_line(f, ds, "yaw")
    X = np.column_stack([np.ones_like(dT), dT - T0])
    cf, *_ = np.linalg.lstsq(X, dyT, rcond=None)
    res = dyT - X @ cf
    cov = np.linalg.inv(X.T @ X) * (res @ res) / max(len(dyT) - 2, 1)
    kd, kd_se = float(cf[1]), float(np.sqrt(cov[1, 1]))
    kb = float(th.get("yaw_mdeg_per_degC") or 0.0)
    kb_se = float(th.get("sd_yaw_mdeg_per_degC") or 0.0)
    eyT = np.array([b["yaw_mdeg"] for b in EP], float) + kb * (eT - T0)      # residual + the law's temperature term
    tt = np.linspace(min(dT.min(), eT.min()) - 2, max(dT.max(), eT.max()) + 2, 2)
    ax.plot(dT, dyT, "o", ms=3.2, color="0.25", alpha=0.75, label="deck joint, per station")
    ax.plot(eT, eyT, "o", ms=5, color="C0", mec="white", mew=0.5, label="block joint, per epoch")
    ax.plot(tt, cf[0] + kd * (tt - T0), "-", color="0.25", lw=1.6, label="deck joint fit")
    ax.plot(tt, kb * (tt - T0), "-", color="C3", lw=1.6, label="block joint law")
    z = (kb - kd) / np.hypot(kb_se, kd_se) if (kb_se or kd_se) else float("nan")
    stats["yaw_per_degC"] = {"block": kb, "block_sd": kb_se, "deck_all_stations": kd, "deck_se": kd_se, "z": float(z),
                             "deck_fit_in_all_rig": float(f.get("per_degC", 0.0)), "n_deck": len(rows), "n_block_epochs": len(EP)}
    ax.set_title("Yaw against temperature", fontsize=10)
    ax.axvline(T0, color="0.4", ls="--", lw=0.8)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Navcam temperature (°C)", fontsize=8)
    ax.set_ylabel(f"relative to the rig at {T0:.0f} °C (mdeg)", fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    ax.secondary_yaxis("right", functions=(lambda m: m / IFOV_MDEG, lambda p: p * IFOV_MDEG)).set_ylabel(
        "Navcam IFOV equivalent (px)", fontsize=8)
    panel_letters(axs)
    stats["counts"] = {"blocks": len({b.get("site") or b["block"] for b in EP}), "block_epochs": len(EP), "temperature_bins": len(U),
                       "epoch_min_frames": rr.get("epoch_min_frames"), "deck_stations": len(rows),
                       "deck_sols": [float(ds.min()), float(ds.max())], "knot_sol": knot, "T0_degC": T0}
    fig.suptitle("Navcam stereo rig: block joint and deck joint" + (f" - {label}" if label else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return stats


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("study", help="pf3's Navcam loop folder N<k> (its D<k> beside it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--dpi", type=int, default=FIG_DPI)
    a = ap.parse_args(argv)
    f = find_inputs(a.study)
    if f is None:
        print(f"{a.study}: not a pf3 Navcam loop folder with its rig residuals and the deck's all_rig.json")
        return 1
    st = figure(json.loads(f["rig"].read_text(encoding="utf-8")), json.loads(f["residuals"].read_text(encoding="utf-8")),
                json.loads(f["deck"].read_text(encoding="utf-8")), a.out, a.label, a.dpi)
    Path(a.out).with_suffix(".json").write_text(json.dumps(st, indent=1), encoding="utf-8")     # the numbers for the caption
    print(json.dumps(st, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
