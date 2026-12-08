"""Held-out Navcam law check from the leave-one-block-out laws (z116).

Christian, 8 Dec 2026: "put these tests together into a command" - the Navcam leave-one-out held-out lawcheck.

camera_analysis/loo_navcam_20261129 holds the Navcam law fitted on all 12 blocks (full/navcam_joint) and 12 times with
one block left out (without_<block>/navcam_joint).  The law check (``rpp calib lawcheck``) holds each law on the blocks
and frees the units; here each without_<b> law is read on the block it never saw, b, beside the full law on b:
  - the law-held reprojection residual on b (median, rms, corner median; full-resolution px), held-out vs in-sample;
  - the free units of b against the law (fx, fy ppm; k1; rig pitch, yaw, roll mdeg) and their z.
A law that only fits its own blocks shows a held-out residual well above the in-sample one, or z well above 1.

These laws are the 29 Nov form (rig_T, before pf3): the test checks how well that procedure predicts a new block.

    python scripts/dev/pf3/loo_lawcheck.py --loo D:\\rover_blocks_f3\\camera_analysis\\loo_navcam_20261129 ^
        --out D:\\rover_blocks_f3\\camera_analysis\\loo_navcam_20261129\\lawcheck_heldout
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def law_args(loo: Path) -> Dict[str, str]:
    plan = json.loads((loo / "loo_plan.json").read_text(encoding="utf-8"))
    laws = {"full": str(loo / "full" / "navcam_joint")}
    for b in plan["left_out"]:
        d = loo / f"without_{b}" / "navcam_joint"
        if (d / "M2020_N_rig.json").is_file():
            laws[f"without_{b}"] = str(d)
    return laws


def run_check(loo: Path, out: Path, points: int, python: str = sys.executable) -> int:
    plan = json.loads((loo / "loo_plan.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    bf = out / "blocks.txt"
    bf.write_text("".join(f"{n}={w}\n" for n, w in sorted(plan["blocks"].items())), encoding="utf-8")
    laws = law_args(loo)
    cmd = [python, "-m", "rpp", "--log", str(out / "lawcheck_log.txt"), "calib", "lawcheck", "--blocks-file", str(bf),
           "--root", str(plan.get("root") or loo.parents[1]), "--out", str(out), "--points", str(points)]
    for k, v in laws.items():
        cmd += ["--law", f"{k}={v}"]
    print(f"loo lawcheck: {len(laws)} laws on {len(plan['blocks'])} blocks -> {out}", flush=True)
    return subprocess.run(cmd).returncode


def run_per_block(loo: Path, out: Path, points: int, python: str = sys.executable, run=subprocess.run) -> int:
    """1.1.3: each left-out block alone, with two laws - the one fitted without it and the full one - in its own folder
    ``<out>/<block>``, then merged into ``<out>/law_validation.json``.  The held-out test reads each without_<b> law
    on b only; :func:`run_check` holds all 13 laws on all 12 blocks, about an hour a law on the PC (8 Dec 2026: 13 h
    for what 12 single-block checks give).  A block whose folder has its result is not run again.  A block whose
    check fails is reported and left out; the return code is then 3."""
    plan = json.loads((loo / "loo_plan.json").read_text(encoding="utf-8"))
    laws = law_args(loo)
    out.mkdir(parents=True, exist_ok=True)
    failed: List[str] = []
    todo = [b for b in plan["left_out"] if f"without_{b}" in laws and b in plan["blocks"]]
    missing = [b for b in plan["left_out"] if b not in todo]
    if missing:
        print(f"loo lawcheck: no leave-one-out law or no block for {', '.join(missing)} - not checked", flush=True)
    for i, b in enumerate(todo, 1):
        ob = out / b
        if (ob / "law_validation.json").is_file():
            continue
        ob.mkdir(parents=True, exist_ok=True)
        # the block alone first; if the law check does not take one block, with one companion (a block's law-held
        # result does not depend on the other blocks of its run: the law is held and every block has its own poses,
        # points and units)
        others = [c for c in sorted(plan["blocks"]) if c != b]
        tries = [("alone", [b], ["--one-block-ok"])] + ([("with " + others[0], [b, others[0]], [])] if others else [])
        rc = None
        for how, names_, extra in tries:
            bf = ob / "blocks.txt"
            bf.write_text("".join(f"{n}={plan['blocks'][n]}\n" for n in names_), encoding="utf-8")
            cmd = [python, "-m", "rpp", "--log", str(ob / "lawcheck_log.txt"), "calib", "lawcheck", "--blocks-file", str(bf),
                   "--root", str(plan.get("root") or loo.parents[1]), "--out", str(ob), "--points", str(points),
                   "--law", f"full={laws['full']}", "--law", f"without_{b}={laws[f'without_{b}']}"] + extra
            print(f"loo lawcheck: block {i} of {len(todo)}, {b} ({how}): the full law and the law without it -> {ob}", flush=True)
            rc = run(cmd).returncode
            if rc == 0 and (ob / "law_validation.json").is_file():
                break
            print(f"loo lawcheck: {b} ({how}) ended with {rc} and no law_validation.json", flush=True)
        if not (ob / "law_validation.json").is_file():
            failed.append(b)
    merged = merge_blocks(out, todo)
    if not merged["held"].get("full", {}).get("blocks"):
        return 2
    (out / "law_validation.json").write_text(json.dumps(merged, indent=1, default=float), encoding="utf-8")
    return 3 if (failed or missing) else 0


def merge_blocks(out: Path, blocks: Sequence[str]) -> Dict[str, Any]:
    """The per-block results as one ``law_validation`` record with the keys :func:`summarize` reads: ``held`` {law:
    {"blocks": {block: ...}}} and ``deviations`` {law: {"cameras": [...], "rigs": [...]}}."""
    res: Dict[str, Any] = {"held": {}, "deviations": {}, "per_block": True, "blocks_checked": [], "blocks_failed": []}
    for b in blocks:
        f = out / b / "law_validation.json"
        if not f.is_file():
            res["blocks_failed"].append(b)
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        res["blocks_checked"].append(b)
        for law, h in (d.get("held") or {}).items():
            hb = (h.get("blocks") or {}).get(b)
            if hb:
                res["held"].setdefault(law, {"blocks": {}})["blocks"][b] = hb
        for law, dv in (d.get("deviations") or {}).items():
            t = res["deviations"].setdefault(law, {"cameras": [], "rigs": []})
            t["cameras"] += _cam_rows(dv, b)
            t["rigs"] += _rig_rows(dv, b)
    return res


def _cam_rows(dev: Dict[str, Any], block: str) -> List[Dict[str, Any]]:
    return [c for c in (dev.get("cameras") or []) if c.get("scape") == block]


def _rig_rows(dev: Dict[str, Any], block: str) -> List[Dict[str, Any]]:
    return [r for r in (dev.get("rigs") or []) if r.get("scape") == block]


def _rms_z(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    z = [r.get(f"z_{key}") for r in rows if r.get(f"z_{key}") is not None]
    return float((sum(x * x for x in z) / len(z)) ** 0.5) if z else None


def summarize(out: Path) -> Dict[str, Any]:
    res = json.loads((out / "law_validation.json").read_text(encoding="utf-8"))
    held, devs = res.get("held", {}), res.get("deviations", {})
    rows = []
    for k in held:
        if not k.startswith("without_"):
            continue
        b = k[len("without_"):]
        hb = (held[k].get("blocks") or {}).get(b)
        hf = (held.get("full", {}).get("blocks") or {}).get(b)
        if not hb or not hf:
            continue
        row = {"block": b,
               "heldout_median_px": hb["median_px"], "insample_median_px": hf["median_px"],
               "heldout_rms_px": hb["rms_px"], "insample_rms_px": hf["rms_px"],
               "heldout_corner_px": hb.get("corner_median_px"), "insample_corner_px": hf.get("corner_median_px"),
               "observations": hb.get("observations")}
        row["median_ratio"] = row["heldout_median_px"] / row["insample_median_px"] if row["insample_median_px"] else None
        for tag, lab in ((k, "heldout"), ("full", "insample")):
            cs, rs = _cam_rows(devs.get(tag, {}), b), _rig_rows(devs.get(tag, {}), b)
            for p in ("fx", "k1"):
                row[f"{lab}_rmsz_{p}"] = _rms_z(cs, p)
            for p in ("pitch", "yaw", "roll"):
                row[f"{lab}_rmsz_{p}"] = _rms_z(rs, p)
            fx = [c["d_fx"] for c in cs if c.get("d_fx") is not None]
            row[f"{lab}_mean_dfx_ppm"] = sum(fx) / len(fx) if fx else None
        rows.append(row)
    rows.sort(key=lambda r: -(r["median_ratio"] or 0))
    agg = {}
    if rows:
        import statistics as S
        agg = {"blocks": len(rows),
               "median_ratio_median": S.median(r["median_ratio"] for r in rows if r["median_ratio"]),
               "median_ratio_max": max(r["median_ratio"] for r in rows if r["median_ratio"]),
               "heldout_median_px_mean": S.mean(r["heldout_median_px"] for r in rows),
               "insample_median_px_mean": S.mean(r["insample_median_px"] for r in rows)}
    rec = {"rows": rows, "summary": agg}
    (out / "heldout.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")

    def f(x, n=3):
        return "" if x is None else f"{x:.{n}f}"
    md = ["# Navcam law, held out (leave one block out)", "",
          "Each block read with the law fitted without it (held out) and with the law fitted on all 12 (in sample).  "
          "Residuals: law held, full-resolution px.  rms z: the block's free units against the law.", ""]
    if agg:
        md += [f"Over {agg['blocks']} blocks: held-out / in-sample median residual {agg['median_ratio_median']:.3f} "
               f"(largest {agg['median_ratio_max']:.3f}); mean median residual {agg['heldout_median_px_mean']:.4f} px held out, "
               f"{agg['insample_median_px_mean']:.4f} px in sample.", ""]
    md += ["| block | median px (held / in) | ratio | corner px (held / in) | mean dfx ppm (held / in) | rms z fx | rms z k1 | rms z pitch | rms z yaw | rms z roll |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['block']} | {f(r['heldout_median_px'], 4)} / {f(r['insample_median_px'], 4)} | {f(r['median_ratio'])} | "
                  f"{f(r['heldout_corner_px'])} / {f(r['insample_corner_px'])} | {f(r['heldout_mean_dfx_ppm'], 0)} / {f(r['insample_mean_dfx_ppm'], 0)} | "
                  + " | ".join(f"{f(r[f'heldout_rmsz_{p}'], 2)} / {f(r[f'insample_rmsz_{p}'], 2)}" for p in ("fx", "k1", "pitch", "yaw", "roll")) + " |")
    (out / "heldout.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--loo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--points", type=int, default=4000)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--all-laws-all-blocks", action="store_true",
                    help="the z116 way: every law held on every block in one run (about an hour a law); default since "
                         "1.1.3: each block alone with the full law and the law fitted without it")
    a = ap.parse_args(argv)
    out = a.out or a.loo / "lawcheck_heldout"
    if not a.summary_only and not (out / "law_validation.json").is_file():
        rc = run_check(a.loo, out, a.points) if a.all_laws_all_blocks else run_per_block(a.loo, out, a.points)
        if not (out / "law_validation.json").is_file() or rc not in (0, 3):
            print(f"loo lawcheck: the law check ended with {rc} and no law_validation.json", flush=True)
            return rc or 2
        if rc == 3:
            print("loo lawcheck: some blocks were not checked (lines above); the summary has the others", flush=True)
    rec = summarize(out)
    print(json.dumps(rec["summary"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
