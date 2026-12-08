"""Can the adjustment absorb the law?  A zoom joint with every frame held at its state's law against the same joint
with the per-sequence focal offsets free (z119).

Christian, 8 Dec 2026: "can we run a test where we hold the z63 images at the law values and see if the bundle
adjustment can absorb it without significantly increasing error?"

Reads two (or three) ``calib zcam`` folders made on the same blocks: --free (offsets free, as pf3), --held
(``--zcam-law-hold``: the start law held, offsets 0) and optionally --weighted (``--zcam-seq-gauge weighted``).
Per block, sequence, sol and eye: the Mastcam-Z residuals (full-frame px) in each, the change when held, and the
free run's focal offset (ppm).  A sequence is flagged when holding it raises its median residual by more than
--min-px and --min-share (default 0.05 px and 25 %) - the law does not fit it and the poses could not take it up.

    python scripts/dev/pf3/zcam_law_hold_compare.py --free F --held H [--weighted W] --out O
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np


def _load(d: Optional[Path]) -> Optional[Dict[str, Any]]:
    if not d:
        return None
    f = Path(d) / "zcam_joint.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _seq_table(res: Dict[str, Any]) -> Dict[tuple, Dict[str, Any]]:
    return {(r["block"], r["sequence"], r["sol"], r["eye"]): r for r in ((res.get("zcam") or {}).get("sequences") or [])}


def _offsets(res: Dict[str, Any]) -> Dict[tuple, float]:
    out = {}
    for r in res.get("sequence_offsets") or []:
        if r.get("ppm") is not None:
            out[(r["block"], r["sequence"], r["sol"], r["eye"][:5])] = float(r["ppm"])
    return out


def compare(free_d: Path, held_d: Path, out: Path, weighted_d: Optional[Path] = None, min_px: float = 0.05,
            min_share: float = 0.25) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    F, H, W = _load(free_d), _load(held_d), _load(weighted_d)
    if not F or not H:
        raise SystemExit("both --free and --held need a zcam_joint.json")
    tf, th = _seq_table(F), _seq_table(H)
    tw = _seq_table(W) if W else {}
    off = _offsets(F)
    rows = []
    for k in sorted(set(tf) & set(th), key=lambda x: tuple(str(v) for v in x)):
        a, b = tf[k], th[k]
        d_med = b["median_px"] - a["median_px"]
        share = d_med / a["median_px"] if a["median_px"] else None
        r = {"block": k[0], "sequence": k[1], "sol": k[2], "eye": k[3], "state": a.get("state"),
             "observations": a["observations"], "free_median_px": a["median_px"], "held_median_px": b["median_px"],
             "free_rms_px": a["rms_px"], "held_rms_px": b["rms_px"], "d_median_px": d_med,
             "d_rms_px": b["rms_px"] - a["rms_px"], "share": share, "free_offset_ppm": off.get(k),
             "flag": bool(d_med > min_px and (share or 0) > min_share)}
        if k in tw:
            r["weighted_median_px"] = tw[k]["median_px"]
        rows.append(r)
    with open(out / "law_hold_sequences.csv", "w", newline="", encoding="utf-8") as fh:
        cols = list(dict.fromkeys(c for r in rows for c in r)) or ["block"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    zs = {lab: (R.get("zcam") or {}) for lab, R in (("free", F), ("held", H), ("weighted", W)) if R}
    summary = {lab: {k: z.get(k) for k in ("zcam_observations", "zcam_median_px", "zcam_rms_px", "zcam_p95_px", "images_over_1px")}
               for lab, z in zs.items()}
    for lab, R in (("free", F), ("held", H), ("weighted", W)):
        if R:
            summary[lab]["final_cost"] = R.get("final_cost")
            summary[lab]["all_median_px"] = (R.get("residuals") or {}).get("median_px")
    flagged = [r for r in rows if r["flag"]]
    by_block: Dict[str, list] = {}
    for r in rows:
        by_block.setdefault(r["block"], []).append(r)
    blk = []
    for b, rs in sorted(by_block.items()):
        w_ = np.array([r["observations"] for r in rs], float)
        blk.append({"block": b, "sequences": len(rs), "observations": int(w_.sum()),
                    "free_median_px": float(np.average([r["free_median_px"] for r in rs], weights=w_)),
                    "held_median_px": float(np.average([r["held_median_px"] for r in rs], weights=w_)),
                    "flagged": sum(r["flag"] for r in rs)})
    rec = {"summary": summary, "flagged": flagged, "blocks": blk, "sequences": len(rows),
           "thresholds": {"min_px": min_px, "min_share": min_share}}
    (out / "law_hold_compare.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    L = ["# Mastcam-Z frames held at the law: can the adjustment absorb it?", "",
         f"free: {free_d}", f"held: {held_d}" + (f"  \nweighted gauge: {weighted_d}" if W else ""), "",
         "| run | Mastcam-Z median px | rms px | p95 px | frames over 1 px | final cost |", "|---|---|---|---|---|---|"]
    for lab, s in summary.items():
        L.append(f"| {lab} | {s.get('zcam_median_px') or float('nan'):.4f} | {s.get('zcam_rms_px') or float('nan'):.4f} | "
                 f"{s.get('zcam_p95_px') or float('nan'):.4f} | {s.get('images_over_1px')} | {s.get('final_cost') or float('nan'):.0f} |")
    L += ["", "## By block (observation-weighted median of the sequences' medians)", "",
          "| block | sequences | free px | held px | flagged |", "|---|---|---|---|---|"]
    L += [f"| {b['block']} | {b['sequences']} | {b['free_median_px']:.3f} | {b['held_median_px']:.3f} | {b['flagged']} |" for b in blk]
    L += ["", f"## Sequences the law does not fit ({len(flagged)}: median up by more than {min_px} px and {100 * min_share:.0f} %)", ""]
    if flagged:
        L += ["| block | sequence | sol | eye | state | free px | held px | free offset ppm |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(flagged, key=lambda r: -r["d_median_px"]):
            o = r["free_offset_ppm"]
            L.append(f"| {r['block']} | {r['sequence']} | {r['sol']} | {r['eye']} | {r['state']} | {r['free_median_px']:.3f} | "
                     f"{r['held_median_px']:.3f} | {'' if o is None else f'{o:+.0f}'} |")
    else:
        L.append("None: the poses and points take up the law everywhere at this threshold.")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--free", type=Path, required=True)
    ap.add_argument("--held", type=Path, required=True)
    ap.add_argument("--weighted", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-px", type=float, default=0.05)
    ap.add_argument("--min-share", type=float, default=0.25)
    a = ap.parse_args(argv)
    rec = compare(a.free, a.held, a.out, a.weighted, a.min_px, a.min_share)
    print(json.dumps({"summary": rec["summary"], "flagged": len(rec["flagged"])}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
