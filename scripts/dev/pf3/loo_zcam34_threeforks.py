"""The two missing Mastcam-Z 34 mm leave-one-block-out runs: Three Forks north and south (z116).

Christian, 8 Dec 2026: "put these tests together into a command".  camera_analysis/loo_zcam34_20261127 has the full
run and 16 of its 18 leave-one-out runs; without_threeforks_north and without_threeforks_south never ran (the run was
stopped).  This runs them on exactly the 18 blocks of that folder's loo_plan.json (``rpp_studies.calibration.loo`` would
take today's block list instead, which has changed since), with the same options, then writes the summary again
(report.md, loo_summary.csv/.json) over all 18 - a dated copy of the earlier summary is kept first.

Note: the two runs use today's ``calib zcam``; the other 17 are the 27 Nov code.  loo_runs_code.json records which.

    python scripts/dev/pf3/loo_zcam34_threeforks.py --loo D:\\rover_blocks_f3\\camera_analysis\\loo_zcam34_20261127
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

WANTED = ("threeforks_north", "threeforks_south")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--loo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=list(WANTED))
    ap.add_argument("--code", default="", help="a label of the code used (written to loo_runs_code.json)")
    a = ap.parse_args(argv)
    from rpp_studies.calibration import loo as L
    plan = json.loads((a.loo / "loo_plan.json").read_text(encoding="utf-8"))
    blocks, root = plan["blocks"], plan["root"]
    names = sorted(blocks)
    for s in ("report.md", "loo_summary.csv", "loo_summary.json"):
        f = a.loo / s
        if f.is_file() and not (a.loo / f"{f.stem}_before_threeforks{f.suffix}").is_file():
            shutil.copy2(f, a.loo / f"{f.stem}_before_threeforks{f.suffix}")
    codef = a.loo / "loo_runs_code.json"
    code = json.loads(codef.read_text(encoding="utf-8")) if codef.is_file() else {}
    rc_all = 0
    for b in a.only:
        if b not in blocks:
            print(f"loo z34: {b} is not in the plan - skipped", flush=True)
            continue
        d = a.loo / f"without_{b}"
        if d.is_dir() and L.model_files(d):
            print(f"loo z34: {d.name} is there - not made again", flush=True)
            continue
        use = [n for n in names if n != b]
        cmd = [sys.executable, "-m", "rpp", "--log", f"{d}_log.txt", "calib", "zcam", "--zoom", str(plan.get("zoom", 34)),
               "--no-k-tests", "--blocks", *[f"{n}={blocks[n]}" for n in use], "--root", str(root), "--out", str(d),
               "--no-promote", "--no-diagnostics", "--iterations", str(plan.get("iterations", 300)), *plan.get("extra", [])]
        print(f"loo z34: {d.name} ({len(use)} blocks)", flush=True)
        t1 = time.time()
        rc = subprocess.run(cmd).returncode
        (a.loo / f"without_{b}_exit.json").write_text(json.dumps({"exit": rc, "minutes": round((time.time() - t1) / 60, 1)}),
                                                      encoding="utf-8")
        code[f"without_{b}"] = {"code": a.code, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "exit": rc}
        codef.write_text(json.dumps(code, indent=1), encoding="utf-8")
        rc_all = rc_all or rc
    rec = L.summarize(a.loo, plan["left_out"])
    print(f"loo z34: {len(rec['blocks_left_out'])} of {len(plan['left_out'])} leave-one-out models; missing {rec['missing']}", flush=True)
    return 0 if not rec["missing"] else (rc_all or 2)


if __name__ == "__main__":
    raise SystemExit(main())
