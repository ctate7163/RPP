"""A new mast chain from the recent results, checked against the deck fiducials (10 Dec 2026; Christian: "refine a new
mast chain from recent results.  ensure that it is consistent with the fiducials").

    python mast_chain_build.py navcam EOD_REPORT.json OUT      -> OUT\\deck_joint_mast_model_PF3D6_20261210.json
    python mast_chain_build.py finish OUT [JOINT_MODEL.json]   -> OUT\\M2020_mast_chain_PF3D6_Z34_20261210.json, mast_chain_report.md

``navcam``: the chain of pf3's last deck joint (D6: 191 stations, the pf3 final cameras; the chain in use so far is
DJ32 of 7 Nov) in the form rpp.mast reads (rpp_studies.calibration.fiducials.chain_from_eod_report).
``finish``: the Mastcam-Z 34 mm mount (each eye's center and rotation in the head frame) from the fit to the surveyed
deck targets through that chain (OUT\\fid_new\\zcam34_fiducial_anchor.json, focal length on the law), added to the chain
file as ``zcam``; and the report: is it consistent with the fiducials?  Candidate only - nothing is promoted."""
import json
import sys
from pathlib import Path

import numpy as np

NAV = "deck_joint_mast_model_PF3D6_20261210.json"
FULL = "M2020_mast_chain_PF3D6_Z34_20261210.json"
LIMITS = {"center_routes_mm": 1.0, "epoch_spread_mm": 1.0, "focal_free_ppm": 500.0, "baseline_mm": 0.25, "rms_px": 1.5}


def f3(v):
    return "(" + ", ".join(f"{float(a):+.2f}" for a in v) + ")"


def navcam(eod: Path, out: Path) -> int:
    from rpp_studies.calibration.fiducials import chain_from_eod_report
    out.mkdir(parents=True, exist_ok=True)
    E = json.loads(Path(eod).read_text(encoding="utf-8"))
    ch = chain_from_eod_report(E, name="M2020 deck_joint mast model (PF3 D6, 191 stations; candidate of 10 Dec 2026)")
    ch["source_file"] = str(eod)
    ch["jackknife_sd"] = {k: v.get("jk_sd") for k, v in (E.get("mast") or {}).items() if isinstance(v, dict)}
    (out / NAV).write_text(json.dumps(ch, indent=1), encoding="utf-8")
    print(f"mast chain: {out / NAV}; deck rms {(ch.get('rms') or {}).get('deck')} px, tie {(ch.get('rms') or {}).get('tie')} px")
    return 0


def _fid(out: Path, name: str):
    f = out / name / "zcam34_fiducial_anchor.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _head(out: Path, name: str):
    for f in sorted((out / name).glob("zcam_mast_head_*.json")):
        return json.loads(f.read_text(encoding="utf-8"))
    return None


def finish(out: Path, joint: Path = None) -> int:
    ch = json.loads((out / NAV).read_text(encoding="utf-8"))
    new, old = _fid(out, "fid_new"), _fid(out, "fid_dj32")
    L = ["# Mast chain candidate PF3 D6 + Mastcam-Z 34 mm (10 Dec 2026)", "",
         f"Navcam chain: pf3's last deck joint (D6); deck targets rms {(ch.get('rms') or {}).get('deck')} px, tie points "
         f"{(ch.get('rms') or {}).get('tie')} px, chain positions {(ch.get('rms') or {}).get('chain_pos')} px. It is fitted to the "
         "surveyed deck targets, so the Navcam side is consistent with the fiducials by construction; the rms says how well.", ""]
    checks = []
    if not new:
        L.append("NO Mastcam-Z fit through the new chain (fid_new): the chain file carries the Navcam only.")
        (out / "mast_chain_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return 1
    law, free = new["fits"].get("law"), new["fits"].get("free")
    ch["zcam"] = {"34": {e: {"c_m": v["c_m"], "Q_rotvec_rad": v["q_rotvec"], "c_mast_mm": v["c_mast_mm"], "c_mast_sd_mm": v["c_mast_sd_mm"],
                             "frames": v["frames"], "targets": v["targets"], "rms_px": v["rms_px"]} for e, v in law["eyes"].items()},
                  "note": "each eye's center (head frame, m) and rotation (cam <- head, rotvec rad) from the surveyed deck targets through "
                          "this chain, focal length on the 34 mm law of 10 Dec (rpp_studies.calibration.zcam_fiducials); use with rpp.mast.head_pose",
                  "pair": law.get("pair")}
    (out / FULL).write_text(json.dumps(ch, indent=1), encoding="utf-8")
    L += ["## Mastcam-Z 34 mm against the deck targets", "", "| chain | focal | eye | center, level mast frame (mm) | sd (mm) | focal scale (ppm) | frames | rms (px) |", "|---|---|---|---|---|---|---:|---:|"]
    for nm, rec in (("new (PF3 D6)", new), ("DJ32 (7 Nov)", old)):
        for how, ft in ((rec or {}).get("fits") or {}).items():
            for e, v in ft["eyes"].items():
                sc = "held" if v.get("s_sd_ppm") is None else f"{v['s_ppm']:+.0f} +- {v['s_sd_ppm']:.0f}"
                L.append(f"| {nm} | {how} | {e} | {f3(v['c_mast_mm'])} | {f3(v['c_mast_sd_mm'])} | {sc} | {v['frames']} | {v['rms_px']:.2f} |")
    for e, v in law["eyes"].items():
        checks.append((f"{e} deck-target rms through the new chain", v["rms_px"], LIMITS["rms_px"], "px", v["rms_px"] <= LIMITS["rms_px"]))
        if old and e in old["fits"]["law"]["eyes"]:
            o = old["fits"]["law"]["eyes"][e]["rms_px"]
            checks.append((f"{e} rms, new chain against DJ32 ({o:.2f} px)", v["rms_px"], o * 1.05, "px", v["rms_px"] <= o * 1.05))
    if free:
        for e, v in free["eyes"].items():
            checks.append((f"{e} focal scale the deck asks for, focal free", abs(v["s_ppm"]), LIMITS["focal_free_ppm"], "ppm", abs(v["s_ppm"]) <= max(LIMITS["focal_free_ppm"], 3 * (v["s_sd_ppm"] or 0))))
    pr = law.get("pair")
    if pr and joint and Path(joint).is_file():
        b = json.loads(Path(joint).read_text(encoding="utf-8"))["rig"]["baseline_m"] * 1e3
        d = pr["baseline_mm"] - b
        checks.append((f"Mastcam-Z baseline from the deck targets ({pr['baseline_mm']:.2f} +- {pr['baseline_sd_mm']:.2f} mm) against the joint's ({b:.2f} mm)",
                       abs(d), max(LIMITS["baseline_mm"], 3 * pr["baseline_sd_mm"]), "mm", abs(d) <= max(LIMITS["baseline_mm"], 3 * pr["baseline_sd_mm"])))
    ep = {n: _fid(out, n) for n in ("fid_early", "fid_mid", "fid_late")}
    for e in law["eyes"]:
        cs = [np.asarray(r["fits"]["law"]["eyes"][e]["c_mast_mm"], float) for r in ep.values() if r and e in r["fits"]["law"]["eyes"]]
        if len(cs) >= 2:
            sp = np.max(cs, 0) - np.min(cs, 0)
            checks.append((f"{e} center, spread of the mission thirds {f3(sp)} mm", float(sp.max()), LIMITS["epoch_spread_mm"], "mm", float(sp.max()) <= LIMITS["epoch_spread_mm"]))
    hd = _head(out, "head_deck_new")
    if hd:
        L += ["", "## Against the Navcam through the realigned deck block (new chain)", ""]
        for cam, m in (hd.get("mount") or {}).items():
            if "centre_mast_mm" not in m or cam not in law["eyes"]:
                continue
            d = np.asarray(law["eyes"][cam]["c_mast_mm"], float) - np.asarray(m["centre_mast_mm"], float)
            L.append(f"- {cam}: block route {f3(m['centre_mast_mm'])} mm ({m.get('stations_34')} stations); deck-target route minus it {f3(d)} mm")
            checks.append((f"{cam} center, deck-target route against block route {f3(d)} mm (across the boresight: the block route holds the along-axis term)",
                           float(np.abs(d).max()), LIMITS["center_routes_mm"], "mm", float(np.abs(d).max()) <= LIMITS["center_routes_mm"]))
        nav = hd.get("navcam_mast_mm")
        if nav:
            L += ["", f"Navcam centers in the level mast frame: NL {f3(nav['NL'])}, NR {f3(nav['NR'])} mm.", ""]
            for e, v in law["eyes"].items():
                L.append(f"- {e} minus NL: {f3(np.asarray(v['c_mast_mm'], float) - np.asarray(nav['NL'], float))} mm (sd {f3(v['c_mast_sd_mm'])})")
    else:
        L += ["", "No block-route result (head_deck_new): the realigned deck block was not read."]
    L += ["", "## Consistent with the fiducials?", "", "| check | value | limit | |", "|---|---:|---:|---|"]
    for name, val, lim, unit, ok in checks:
        L.append(f"| {name} | {val:.2f} {unit} | {lim:.2f} {unit} | {'ok' if ok else 'NOT ok'} |")
    bad = [c for c in checks if not c[4]]
    L += ["", f"Verdict: {'consistent on every check' if not bad else str(len(bad)) + ' of ' + str(len(checks)) + ' checks not ok'} "
              f"(limits are Claude's first choice, not a standard). Candidate only: nothing is promoted; `{FULL}` is in this folder."]
    (out / "mast_chain_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0 if not bad else 1


if __name__ == "__main__":
    if sys.argv[1] == "navcam":
        sys.exit(navcam(Path(sys.argv[2]), Path(sys.argv[3])))
    sys.exit(finish(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None))
