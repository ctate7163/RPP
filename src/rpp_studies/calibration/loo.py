"""rpp_studies.calibration.loo - leave-one-block-out runs of a joint (1.0.8; change notes of 25 Nov 2026, C6, the
block level; Christian, 26 Nov 2026: "append the leave one out joint and other calibration tests to the end of the
process").

The joint (``rpp calib zcam`` or ``rpp calib navcam``, never promoted) is run once over all of its blocks ("full")
and once with each block left out, each in its own process and folder under ``--out``; a run whose folder already
has its model files is not made again, so the command can be stopped and started.  Then every number of the
candidate model files is compared: the full value, the leave-one-out mean, the jackknife standard deviation
(sqrt((n - 1) / n * sum((x_i - mean)^2))) and the largest change with the block that makes it -
``loo_summary.csv``, ``loo_summary.json`` and ``report.md``.

    python -m rpp_studies.calibration.loo --which zcam --zoom 34 --group zcam34_joint,zcam_consensus --root D:\\rover_blocks_f3

Not here yet (C6): the adjustment of the left-out block with its cameras held at the leave-one-out model, and the
pan and target levels.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BIG = {"zcam_joint.json", "tied_joint.json", "block_lines.json", "check.json", "promotion_check.json", "loo_summary.json"}
MAX_MODEL_BYTES = 2_000_000
SKIP_KEYS = ("sha", "date", "stamp", "fingerprint", "seconds", "time", "version")


def model_files(folder: Path) -> List[Path]:
    """The candidate model files of a joint's folder: its ``M2020_*.json`` (cameras, rig, focus model), else every
    small .json that is not one of the joint's large records."""
    fs = [f for f in sorted(folder.rglob("*.json")) if f.name not in BIG and f.stat().st_size <= MAX_MODEL_BYTES]
    named = [f for f in fs if f.name.upper().startswith("M2020_")]
    return named or fs


def flatten(x: Any, pre: str = "") -> Dict[str, float]:
    """{path: number} of the numeric leaves of a JSON value (bools, non-finite numbers and bookkeeping keys left out)."""
    out: Dict[str, float] = {}
    if isinstance(x, bool) or x is None:
        return out
    if isinstance(x, (int, float)):
        if math.isfinite(float(x)):
            out[pre] = float(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            if any(s in str(k).lower() for s in SKIP_KEYS):
                continue
            out.update(flatten(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(x, list) and len(x) <= 64:
        for i, v in enumerate(x):
            out.update(flatten(v, f"{pre}[{i}]"))
    return out


def numbers_of(folder: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for f in model_files(folder):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.update({f"{f.name}:{k}": v for k, v in flatten(d).items()})
    return out


def summarize(out: Path, left_out: Sequence[str]) -> Dict[str, Any]:
    """The comparison of the runs under ``out`` (``full`` and ``without_<block>``): the three files, and the record."""
    full = numbers_of(out / "full")
    runs = {b: numbers_of(out / f"without_{b}") for b in left_out}
    runs = {b: v for b, v in runs.items() if v}
    n = len(runs)
    rows = []
    for key, x in full.items():
        vals = {b: v[key] for b, v in runs.items() if key in v}
        if n < 2 or len(vals) < n:                               # a number of every run only (not a block's own entry)
            continue
        xs = list(vals.values())
        mean = sum(xs) / n
        jk = math.sqrt((n - 1) / n * sum((v - mean) ** 2 for v in xs))
        worst = max(vals, key=lambda b: abs(vals[b] - x))
        rows.append({"parameter": key, "full": x, "loo_mean": mean, "jackknife_sd": jk, "max_change": vals[worst] - x,
                     "max_change_without": worst, "relative": abs(vals[worst] - x) / max(abs(x), 1e-12)})
    rows.sort(key=lambda r: -r["relative"])
    rec = {"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "blocks_left_out": sorted(runs), "missing": sorted(set(left_out) - set(runs)),
           "full_run": bool(full), "parameters": len(rows), "rows": rows}
    (out / "loo_summary.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    with open(out / "loo_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["parameter", "full", "loo_mean", "jackknife_sd", "max_change", "max_change_without", "relative"])
        w.writeheader()
        w.writerows(rows)
    moving = [r for r in rows if r["jackknife_sd"] > 0]
    lines = ["# Leave-one-block-out", "",
             f"{n} block(s) left out in turn" + (f"; no model from: {', '.join(rec['missing'])}" if rec["missing"] else "")
             + ("" if full else "; THE FULL RUN GAVE NO MODEL") + f". {len(rows)} numbers compared, {len(moving)} of them change.", "",
             "Jackknife sd = sqrt((n - 1) / n x sum((x_i - mean)^2)) over the leave-one-out values (1 sigma).", "",
             "The 60 numbers that change most against their own size (all of them: loo_summary.csv):", "",
             "| parameter | full | jackknife sd | largest change | without |", "|---|---|---|---|---|"]
    lines += [f"| {r['parameter']} | {r['full']:.6g} | {r['jackknife_sd']:.3g} | {r['max_change']:+.3g} | {r['max_change_without']} |"
              for r in moving[:60]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rec


def main(argv: Optional[Sequence[str]] = None, runner=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--which", choices=["zcam", "navcam"], default="zcam")
    ap.add_argument("--zoom", type=int, default=34)
    ap.add_argument("--group", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--only", nargs="*", default=None, metavar="BLOCK", help="leave out these blocks only")
    ap.add_argument("--limit-hours", type=float, default=None, help="start no further run after this many hours")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("extra", nargs="*", help="after --: further arguments of rpp calib")
    a = ap.parse_args(argv)
    from .cli import _navcam_blocks
    ns = argparse.Namespace(blocks=None, root=a.root, sites_file=None, which=a.which, zoom=a.zoom, group=a.group,
                            zcam_blocks=False, zcam_take=None)
    blocks = _navcam_blocks(ns)
    if len(blocks) < 3:
        print(f"ERROR: {len(blocks)} finished block(s) - leave-one-out needs at least 3", file=sys.stderr)
        return 1
    from rpp import env as rpp_env
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or next(iter(blocks.values())).parent)
    tag = f"zcam{a.zoom}" if a.which == "zcam" else "navcam"
    out = Path(a.out) if a.out else root / "camera_analysis" / f"loo_{tag}_{datetime.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(blocks)
    left = [b for b in names if not a.only or b in a.only]
    (out / "loo_plan.json").write_text(json.dumps({"which": a.which, "zoom": a.zoom, "group": ns.group, "root": str(root),
                                                   "blocks": {n: str(w) for n, w in blocks.items()}, "left_out": left,
                                                   "iterations": a.iterations, "extra": a.extra}, indent=1), encoding="utf-8")
    run = runner or (lambda argv_: subprocess.run(argv_).returncode)
    t0 = time.time()
    todo = [("full", names)] + [(f"without_{b}", [n for n in names if n != b]) for b in left]
    for k, (name, use) in enumerate(todo):
        if a.summary_only:
            break
        d = out / name
        if d.is_dir() and model_files(d):
            print(f"loo: {name} is there - not made again", flush=True)
            continue
        if a.limit_hours and (time.time() - t0) / 3600.0 > a.limit_hours:
            print(f"loo: {a.limit_hours:g} h are over - {len(todo) - k} run(s) not started", flush=True)
            break
        cmd = [sys.executable, "-m", "rpp", "--log", f"{d}_log.txt", "calib", a.which]
        cmd += ["--zoom", str(a.zoom), "--no-k-tests"] if a.which == "zcam" else []
        cmd += ["--blocks", *[f"{n}={blocks[n]}" for n in use], "--root", str(root), "--out", str(d), "--no-promote",
                "--no-diagnostics", "--iterations", str(a.iterations), *a.extra]
        print(f"loo: {name} ({k + 1} of {len(todo)}, {len(use)} blocks; {(time.time() - t0) / 3600:.1f} h so far)", flush=True)
        t1 = time.time()
        rc = run(cmd)
        (out / f"{name}_exit.json").write_text(json.dumps({"exit": rc, "minutes": round((time.time() - t1) / 60, 1)}), encoding="utf-8")
        summarize(out, left)                                     # after every run: what is there can be read
    rec = summarize(out, left)
    print(f"loo: {len(rec['blocks_left_out'])} of {len(left)} leave-one-out model(s), {rec['parameters']} numbers compared -> {out / 'report.md'}", flush=True)
    return 0 if rec["full_run"] and not rec["missing"] else 2


if __name__ == "__main__":
    sys.exit(main())
