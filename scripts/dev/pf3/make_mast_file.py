"""1.1.3: write ``M2020_mast.json`` (rpp.mast) from a deck joint's ``eod_report.json`` and the rover-frame label table.

    python scripts/dev/pf3/make_mast_file.py --eod D:\\rover_blocks_f3\\camera_analysis\\pf3\\D6\\eod_report.json
        --labels D:\\rover_blocks_f3\\camera_analysis\\rover_frame_labels.json --out <folder>
        [--zcam-head zcam_mast_head_<tag>.json]

* chain: the report's mast parameters (rpp_studies.calibration.fiducials.chain_from_eod_report);
* hazcam: the report's front and rear mounts and rigs;
* zcam: each zoom's cameras on the head, from ``--zcam-head`` (the block-derived mounts of
  rpp_studies.calibration.zcam_mast_head run with this chain).  Without it the file has no Mastcam-Z mount: the
  labels' own poses are not a substitute (their camera frame belongs to the labels' intrinsics, and the labels hold
  more than one calibration epoch at some zooms - counted in check.zcam_label_epochs).
"""
import argparse
import collections
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
CLUSTER_ARCMIN = 3.0


def cluster_median(c: np.ndarray, q: np.ndarray, radius_arcmin: float = CLUSTER_ARCMIN):
    """The median mount of the densest cluster of rotations (rotation vectors ``q``, rad) and its members."""
    r = np.radians(radius_arcmin / 60.0)
    idx = np.linspace(0, len(q) - 1, min(len(q), 400)).astype(int)
    n = [(np.linalg.norm(q - q[i], axis=1) < r).sum() for i in idx]
    qm = q[idx[int(np.argmax(n))]]
    keep = np.ones(len(q), bool)
    for _ in range(8):
        keep = np.linalg.norm(q - qm, axis=1) < r
        if keep.sum() < 3:
            break
        qm = np.median(q[keep], 0)
    return np.median(c[keep], 0), qm, keep


def main(argv=None) -> int:
    from rpp import mast as MM
    from rpp.filenames import parse_filename
    from rpp_studies.calibration.fiducials import chain_from_eod_report
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eod", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zcam-head", default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    E = json.loads(Path(a.eod).read_text(encoding="utf-8"))
    chain = chain_from_eod_report(E, a.name)
    F = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    rad = lambda v: np.radians(np.asarray(v, float) / 1e3).tolist()                                     # noqa: E731
    haz = {}
    for fam, key in (("F", "fhaz"), ("R", "rhaz")):
        h = E.get(key)
        if h:
            haz[fam] = {"C_L_m": (np.asarray(h[f"C_{fam}L_mm"]["value"], float) / 1e3).tolist(),
                        "R_L_rotvec_rad": rad(h[f"R_{fam}L_rotvec_mdeg"]["value"]), "rig_rotvec_rad": rad(h["rig_rotvec_mdeg"]["value"]),
                        "C_R_in_L_m": (np.asarray(h[f"C_{fam}R_in_{fam}L_mm"]["value"], float) / 1e3).tolist(),
                        "baseline_mm": float(h["baseline_mm"]["value"]), "stations": h.get("n_stations")}
    Z = collections.defaultdict(list)
    nav = collections.defaultdict(list)
    for k, v in F.items():
        r = v.get("rsm") or {}
        if v.get("R_cam_rnav") is None or r.get("az_resolver") is None:
            continue
        Rl, Cl, az, el = np.array(v["R_cam_rnav"]), np.array(v["C_rnav"]), r["az_resolver"], r["el_resolver"]
        if k[:2] == "ZL":
            zoom = parse_filename(k + ".IMG").zoom_mm
            if zoom:
                c, Q = MM.head_mount(chain, Rl, Cl, az, el)
                from scipy.spatial.transform import Rotation
                Z[int(zoom)].append((c, Rotation.from_matrix(Q).as_rotvec()))
        elif k[0] == "N":
            R, C = MM.chain_pose(chain, k[1], az, el, (v.get("navcam_plate_T") or {}).get(k[1]))
            nav[k[1]].append(np.degrees(np.arccos(np.clip((np.trace(R @ Rl.T) - 1) / 2, -1, 1))) * 60)
    zc = {}
    lab_scatter = {}
    for zoom, rows in sorted(Z.items()):                         # information only: the labels' own mounts are NOT used
        if len(rows) >= 10:
            c, q = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            _, qm, keep = cluster_median(c, q)
            lab_scatter[f"ZL{zoom:03d}"] = {"frames": int(len(rows)), "in_largest_cluster": int(keep.sum())}
    if a.zcam_head:
        head = json.loads(Path(a.zcam_head).read_text(encoding="utf-8"))
        for cam, e in (head.get("mount") or {}).items():         # rpp_studies.calibration.zcam_mast_head: the blocks' poses
            for z, mz in (e.get("zooms") or {}).items():
                if e.get("c_Z_m") is not None and mz.get("Q_Z_rotvec_rad") is not None:
                    zc[f"{cam}{int(z):03d}"] = {"c_m": list(e["c_Z_m"]), "Q_rotvec_rad": list(mz["Q_Z_rotvec_rad"]), "status": "blocks",
                                                "stations": mz.get("stations"), "frames": mz.get("frames"),
                                                "frame_rms_mdeg": mz.get("frame_rms_mdeg"),
                                                "source": f"the aligned blocks' poses through the chain ({Path(a.zcam_head).name})"}
        print("Mastcam-Z mounts:", sorted(zc))
    out = {"form": "mast-v1", "frame": "ROVER_NAV_FRAME", "units": "m, rad",
           "source": f"deck joint {E.get('run', '')} ({E.get('n_stations', '?')} stations, sols {E.get('sol_range')})",
           "made": datetime.date.today().isoformat(), "chain": chain, "zcam": zc, "hazcam": haz,
           "zcam_note": ("no Mastcam-Z mount yet: rpp cmod build points a Mastcam-Z frame as its label does" if not zc else
                         "Mastcam-Z on the head from the aligned blocks (zcam_mast_head)"),
           "check": {"navcam_chain_vs_label_arcmin_median": {e: float(np.median(v)) for e, v in nav.items()},
                     "zcam_label_epochs": lab_scatter,
                     "note": "the chain against the labels' own Navcam poses: what the chain corrects"}}
    (Path(a.out)).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "deck_joint_mast_model_chain.json").write_text(json.dumps(chain, indent=1), encoding="utf-8")   # for zcam_mast_head --chain
    f = Path(a.out) / MM.MAST_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f, out["check"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
