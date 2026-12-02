"""Autopilot check of the RPV station run (1 Dec 2026, Christian: "Set a task every 3 hours for the next two days to
check the latest rpv processed assets and results and test fixes to include in the next station. Track the continuous
improvement so that you know it is working").

Reads the station records staged from D:\\rover_blocks_f3\\single_sites (post.json, post_display.json, ktx2.json,
<prefix>_model_check.json, <prefix>_station_scape_shell.json) and the run logs, and prints one table: per station
what made it (fast or heavy, RPP, post / sky / display versions), the self-checks (sky land_painted_deg2, the enhanced
views' level, KTX2 failures, the model check flag) and the minutes the run took.  With --ledger it appends the
summary to a JSON-lines ledger, so successive checks can be compared (stations finished, flags open, minutes a
station).

    python scripts/dev/autopilot/rpv_check.py /mnt/user-data/uploads/rover_blocks_f3/single_sites \\
        --log .../rpv_v1p10_log_post.txt --code-sky 4 --code-post 8 --code-display 3 --ledger ledger.jsonl
"""
import argparse
import datetime
import json
import re
from pathlib import Path


def _read(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                             # noqa: BLE001
        return {}


def station_row(d: Path, code: dict) -> dict:
    post, disp, k2 = _read(d / "post.json"), _read(d / "post_display.json"), _read(d / "ktx2.json")
    mc = next(iter(sorted(d.glob("*_model_check.json"))), None)
    mcj = _read(mc) if mc else {}
    sky = disp.get("clean_sky") or {}
    chk = disp.get("check") or {}
    row = {"station": d.name, "fast": post.get("fast"), "post_version": post.get("version"),
           "display_version": disp.get("version"), "sky_version": disp.get("sky"), "display_finished": disp.get("finished"),
           "land_painted_deg2": sky.get("land_painted_deg2"), "enh_ratio": chk.get("enh_ratio"),
           "enh_flag": chk.get("flag"), "ktx2_failed": len(k2.get("failed") or {}) if k2 else None,
           "ktx2_version": k2.get("version"), "model_flag": mcj.get("flag") or mcj.get("flags")}
    issues = []
    if code.get("sky") and row["sky_version"] not in (None, code["sky"]):
        issues.append(f"sky v{row['sky_version']} (code v{code['sky']})")
    if code.get("display") and row["display_version"] not in (None, code["display"]):
        issues.append(f"display v{row['display_version']} (code v{code['display']})")
    if row["land_painted_deg2"] is not None and row["land_painted_deg2"] > 5:
        issues.append(f"sky paints {row['land_painted_deg2']} deg2 of land")
    from rpp.ibr.single_sites import display_flags              # 2 Dec: today's rule, not the flag stored by the run
    if chk and display_flags(chk):
        issues.append(f"enhanced level {display_flags(chk)}")
    if row["ktx2_failed"]:
        issues.append(f"{row['ktx2_failed']} KTX2 failed")
    if row["model_flag"]:
        issues.append(f"model check: {row['model_flag']}")
    row["issues"] = issues
    return row


def log_minutes(log: Path) -> dict:
    out = {}
    if log and log.is_file():
        for m in re.finditer(r"^(\S+ \S+),\d+ rpp\.ibr\.finish INFO finishing pass: (\S+) finished in ([\d.]+) min",
                             log.read_text(encoding="utf-8", errors="replace"), re.M):
            out[m.group(2)] = {"at": m.group(1), "minutes": float(m.group(3))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("single_sites")
    ap.add_argument("--log", default=None)
    ap.add_argument("--code-sky", type=int, default=None)
    ap.add_argument("--code-post", type=int, default=None)
    ap.add_argument("--code-display", type=int, default=None)
    ap.add_argument("--ledger", default=None)
    a = ap.parse_args(argv)
    code = {"sky": a.code_sky, "post": a.code_post, "display": a.code_display}
    rows = [station_row(d, code) for d in sorted(Path(a.single_sites).iterdir()) if d.is_dir() and d.name.startswith("Sol")]
    mins = log_minutes(Path(a.log)) if a.log else {}
    print(f"{'station':14} {'fast':5} {'sky':4} {'disp':4} {'land':6} {'enh':6} {'min':5}  issues")
    for r in rows:
        m = mins.get(r["station"], {}).get("minutes")
        print(f"{r['station']:14} {str(r['fast']):5} {str(r['sky_version']):4} {str(r['display_version']):4} "
              f"{str(r['land_painted_deg2']):6} {str(r['enh_ratio']):6} {str(m):5}  {'; '.join(r['issues'])}")
    current = [r for r in rows if code.get("sky") and r["sky_version"] == code["sky"]]
    summary = {"at": datetime.datetime.now().isoformat(timespec="minutes"), "stations": len(rows),
               "current_sky": len(current), "with_issues": sum(1 for r in rows if r["issues"]),
               "flags": {r["station"]: r["issues"] for r in rows if r["issues"]},
               "minutes_median": sorted(v["minutes"] for v in mins.values())[len(mins) // 2] if mins else None,
               "finished_in_log": len(mins)}
    print(json.dumps({k: v for k, v in summary.items() if k != "flags"}))
    if a.ledger:
        with open(a.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
