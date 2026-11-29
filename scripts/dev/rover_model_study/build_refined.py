"""Build src/rpp/data/rover/perseverance_rmech_refined.npz - the NASA model refined on the stations' own Navcam frames
(1.0.9; Christian, 28 Nov 2026: "Implement 1 through 4").

Input: the stations' rover triangulations of tri.py (f3big_<station>.json: points on the rover from the station's
own frames, aligned poses) and their rover poses (with_rover/rover_deck.json), the VF table (VF01-VF88, VA01-VA63:
RNAV, from the deck-joint chain).  Steps:

0. each station's placement corrected as rpp.ibr.rover_fit does it (robust point-to-plane on the body);
1. pieces of the body and arm base (welded connected pieces) moved rigidly (priors 1 deg, 10 mm) - kept only where
   the stations left out of the fit confirm it (leave one station out);
2. the stowed arm: three rigid groups (by RMECH y) fitted to the 63 stowed-arm VFs and the stations' arm points;
3. surfaces raised or lowered where the hardware stands off the model the same way at >= 3 stations (3 cm cells,
   |median| > 4 mm, station spread < half of it): the faces there subdivided to <= 8 mm and moved along their normals
   by the points' kernel mean (12 mm), nothing outside those cells.

Every step is checked leaving one station out (--validate).  The antenna (pointed every sol), the suspension and
the wheels (articulated; rpp.ibr.rover_fit moves the wheels per station) are not refined.

    python build_refined.py <work dir with f3big_*.json> <staged single_sites root> [--validate] [--out FILE]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from rpp.ibr import rover_model as rm                      # noqa: E402
from rpp.ibr import rover_fit as rf                        # noqa: E402
from rpp.ibr.rover_deck import MECH_IN_RNAV_M             # noqa: E402

STATIONS = ["Sol0052", "Sol0474", "Sol0960", "Sol1308", "Sol1411"]
VF_TABLE = "/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json"
REFINE_PARTS = ("body", "arm_base")
ARM_SPLITS_Y = (-0.45, 0.10)
CELL = 0.03
REGION_MIN_MM, REGION_MIN_ST = 4.0, 3
SUB_EDGE = 0.012
KERNEL = 0.012
MAX_DISP = 0.045
POSES = None                    # --poses: a folder pattern ({} the station) with rover_fit's rover_deck.json


def welded_pieces(V, F):
    key = np.round(V * 1e4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    Fw = inv[F]
    n = int(inv.max()) + 1
    _, lab = connected_components(coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n)), directed=False)
    return lab[Fw[:, 0]]


def signed(Y, V, F):
    s = rf._scene(V, F)
    r = s.compute_closest_points(o3d.core.Tensor(Y.astype(np.float32)))
    q, t = r["points"].numpy(), r["primitive_ids"].numpy().astype(np.int64)
    nn, _ = rf._normals(V, F)
    return ((Y - q) * nn[t]).sum(1), np.linalg.norm(Y - q, axis=1), t


def load_points(work, root):
    """The stations' points in RMECH after their placement correction (rover_fit.fit_rigid on the base body)."""
    V, F, P, meta = rm._base()
    pidx = {p: i for i, p in enumerate(meta["parts"])}
    rows, recs = [], {}
    body = F[P == pidx["body"]]
    for s in STATIONS:
        pose = json.load(open(Path(root) / s / "with_rover" / "rover_deck.json"))
        R, t = rf.pose_matrix(pose)
        D = json.load(open(Path(work) / f"f3big_{s}.json"))["pts"]
        D = [p for p in D if max(p["res_px"].values()) <= 1.5]
        Ym = np.array([p["Y_mech"] for p in D])
        Yb = (Ym + MECH_IN_RNAV_M) @ R.T + t
        Vb = (V + MECH_IN_RNAV_M) @ R.T + t
        part = np.array([p["part"] for p in D])
        bsel = part == "body"
        if POSES:                                            # the placement rpp.ibr.rover_fit made (base model)
            pose2 = json.load(open(Path(POSES.format(s)) / "rover_deck.json"))
            fit = json.load(open(Path(POSES.format(s)) / "rover_fit.json"))["placement"]
            fit = {k: fit.get(k) for k in ("n", "inliers", "before_mm", "after_mm", "rot_deg", "shift_mm", "taken")}
            if not fit.get("taken"):
                pose2 = pose
        else:
            fit = rf.fit_rigid(Yb[bsel], Vb, body)
            pose2 = rf.compose(pose, fit)
        R2, t2 = rf.pose_matrix(pose2)
        Ym2 = (Yb - t2) @ R2 - MECH_IN_RNAV_M
        recs[s] = {k: fit.get(k) for k in ("n", "inliers", "before_mm", "after_mm", "rot_deg", "shift_mm", "taken")}
        for y, pa in zip(Ym2, part):
            rows.append((s, y, pa))
    st = np.array([r[0] for r in rows])
    Y = np.array([r[1] for r in rows])
    part = np.array([r[2] for r in rows])
    return st, Y, part, recs


def vf_points():
    d = json.load(open(VF_TABLE))["points"]
    rig = np.array([(np.array(v["rnav_mm"]) / 1000 - MECH_IN_RNAV_M) for k, v in d.items() if v.get("class") != "stowed_arm"])
    arm = np.array([(np.array(v["rnav_mm"]) / 1000 - MECH_IN_RNAV_M) for k, v in d.items() if v.get("class") == "stowed_arm"])
    return rig, arm


def rigid_fit(Y, w, V, F, prior_deg=1.0, prior_m=0.010):
    """rover_fit.fit_rigid's linearization with weights (the VFs weigh more)."""
    c = Y.mean(0)
    Rt, tt = np.eye(3), np.zeros(3)
    nn0, _ = rf._normals(V, F)
    for _ in range(12):
        Vm = (V - c) @ Rt.T + c + tt
        s = rf._scene(Vm, F)
        r = s.compute_closest_points(o3d.core.Tensor(Y.astype(np.float32)))
        q, tid = r["points"].numpy(), r["primitive_ids"].numpy().astype(np.int64)
        nn = nn0[tid] @ Rt.T
        res = ((Y - q) * nn).sum(1)
        hub = np.where(np.abs(res) < 0.004, 1.0, 0.004 / np.maximum(np.abs(res), 1e-9)) * w
        hub[np.linalg.norm(Y - q, axis=1) > 0.03] = 0
        sw = np.sqrt(hub) / 0.002
        A = np.c_[np.cross(q - c - tt, nn), nn]
        rv = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / 2
        Ap = np.diag(np.r_[np.full(3, 1 / np.radians(prior_deg)), np.full(3, 1 / prior_m)])
        x, *_ = np.linalg.lstsq(np.vstack([A * sw[:, None], Ap]), np.r_[res * sw, -Ap @ np.r_[rv, tt]], rcond=None)
        dR = rf._rotvec_matrix(x[:3])
        Rt, tt = dR @ Rt, dR @ tt + x[3:]
        if np.linalg.norm(x[3:]) < 1e-6 and np.linalg.norm(x[:3]) < 1e-7:
            break
    return c, Rt, tt


def move(V, vi, c, R, t):
    V = V.copy()
    V[vi] = (V[vi] - c) @ R.T + c + t
    return V


def build(st, Y, part, rigvf, armvf, train_st, log=print):
    """The refined (V, F, P) from the training stations' points; and the record."""
    V, F, P, meta = rm._base()
    V = V.copy()
    pidx = {p: i for i, p in enumerate(meta["parts"])}
    tr = np.isin(st, train_st)
    rec = {"pieces": [], "arm": [], "regions": 0}
    # 1. pieces of the body and arm base
    sel = np.isin(P, [pidx[p] for p in REFINE_PARTS])
    fidx = np.flatnonzero(sel)
    piece = welded_pieces(V, F[sel])
    Yb = np.vstack([Y[tr & ~np.isin(part, ["arm", "wheels", "suspension", "antenna"])], rigvf])
    sb = np.r_[st[tr & ~np.isin(part, ["arm", "wheels", "suspension", "antenna"])], np.full(len(rigvf), "VF")]
    wb = np.r_[np.ones(len(Yb) - len(rigvf)), np.full(len(rigvf), 4.0)]
    sd, ud, tid = signed(Yb, V, F[sel])
    near = ud < 0.045
    pc = piece[tid]
    for pid in np.unique(pc[near]):
        m = near & (pc == pid)
        if m.sum() < 12 or len(set(sb[m]) - {"VF"}) < 3:
            continue
        fs = fidx[piece == pid]
        _, _, r0 = None, None, sd[m]
        c, R, t = rigid_fit(Yb[m], wb[m], V, F[fs])
        Vt = move(V, np.unique(F[fs]), c, R, t)
        r1, _, _ = signed(Yb[m], Vt, F[fs])
        b0, b1 = 1000 * np.median(np.abs(r0)), 1000 * np.median(np.abs(r1))
        # leave-one-station-out within the training stations: the piece's move must hold up
        ok, tests = 0, 0
        for h in sorted(set(sb[m]) - {"VF"}):
            mh, mt = m & (sb == h), m & (sb != h)
            if mh.sum() < 3 or mt.sum() < 10:
                continue
            c2, R2, t2 = rigid_fit(Yb[mt], wb[mt], V, F[fs])
            V2 = move(V, np.unique(F[fs]), c2, R2, t2)
            h0, _, _ = signed(Yb[mh], V, F[fs])
            h1, _, _ = signed(Yb[mh], V2, F[fs])
            tests += 1
            ok += np.median(np.abs(h1)) < np.median(np.abs(h0)) - 0.0003
        if b0 - b1 >= 1.0 and tests >= 2 and ok >= tests - 1:
            V = Vt
            rec["pieces"].append({"faces": int(len(fs)), "n": int(m.sum()), "before_mm": round(b0, 2), "after_mm": round(b1, 2),
                                  "rot_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2),
                                  "shift_mm": round(float(1000 * np.linalg.norm(t)), 1), "loso": f"{ok}/{tests}",
                                  "bbox_mm": [np.round(1000 * V[np.unique(F[fs])].min(0)).tolist(), np.round(1000 * V[np.unique(F[fs])].max(0)).tolist()]})
    log(f"  pieces moved: {len(rec['pieces'])}")
    # 2. the stowed arm: three groups by y
    selA = P == pidx["arm"]
    fA = np.flatnonzero(selA)
    pA = welded_pieces(V, F[selA])
    cy = np.array([V[np.unique(F[fA[pA == k]])][:, 1].mean() for k in range(pA.max() + 1)])
    grp = np.digitize(cy[pA], ARM_SPLITS_Y)
    Ya = np.vstack([Y[tr & (part == "arm")], armvf])
    wa = np.r_[np.ones(int((tr & (part == "arm")).sum())), np.full(len(armvf), 4.0)]
    for gi in range(len(ARM_SPLITS_Y) + 1):
        fs = fA[grp == gi]
        if not len(fs):
            continue
        _, ud2, _ = signed(Ya, V, F[fs])
        m = ud2 < 0.03
        if m.sum() < 15:
            continue
        r0, _, _ = signed(Ya[m], V, F[fs])
        c, R, t = rigid_fit(Ya[m], wa[m], V, F[fs], prior_deg=2.0, prior_m=0.02)
        Vt = move(V, np.unique(F[fs]), c, R, t)
        r1, _, _ = signed(Ya[m], Vt, F[fs])
        b0, b1 = 1000 * np.median(np.abs(r0)), 1000 * np.median(np.abs(r1))
        if b0 - b1 >= 0.5:
            V = Vt
        rec["arm"].append({"group": gi, "faces": int(len(fs)), "n": int(m.sum()), "before_mm": round(b0, 2), "after_mm": round(b1, 2),
                           "taken": bool(b0 - b1 >= 0.5), "rot_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2),
                           "shift_mm": round(float(1000 * np.linalg.norm(t)), 1)})
    log(f"  arm groups: {[(a['group'], a['before_mm'], a['after_mm'], a['taken']) for a in rec['arm']]}")
    # 3. regions off at >= 3 stations: subdivide there, move the surface along its normals
    selR = np.isin(P, [pidx[p] for p in REFINE_PARTS + ("arm",)])
    Yr = Y[tr & ~np.isin(part, ["wheels", "suspension", "antenna"])]
    sr = st[tr & ~np.isin(part, ["wheels", "suspension", "antenna"])]
    sdr, udr, _ = signed(Yr, V, F[selR])
    ok = udr < 0.06
    cells = {}
    for k, s_, d in zip(map(tuple, np.floor(Yr[ok] / CELL).astype(int)), sr[ok], sdr[ok]):
        cells.setdefault(k, {}).setdefault(s_, []).append(d)
    flagged = []
    for k, v in cells.items():
        if len(v) < REGION_MIN_ST:
            continue
        meds = np.array([np.median(x) for x in v.values()])
        cm = np.median(meds)
        if abs(cm) * 1000 > REGION_MIN_MM and np.median(np.abs(meds - cm)) < 0.5 * abs(cm) and np.all(np.sign(meds) == np.sign(cm)):
            flagged.append(k)
    rec["regions"] = len(flagged)
    rec["region_cells_m"] = (np.array(flagged) + 0.5) * CELL if flagged else np.zeros((0, 3))
    if flagged:
        fl = (np.array(flagged) + 0.5) * CELL
        tree_c = cKDTree(fl)
        Fr_idx = np.flatnonzero(selR)
        Fk = [F[~selR]]
        Pk = [P[~selR]]
        Vl = [V]
        nv = len(V)
        Fsub = F[Fr_idx]
        Psub = P[Fr_idx]
        for it in range(7):
            VV = np.vstack(Vl)
            a, b, c = VV[Fsub[:, 0]], VV[Fsub[:, 1]], VV[Fsub[:, 2]]
            e = np.max(np.c_[np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
            dmin, _ = tree_c.query((a + b + c) / 3)
            split = (e > SUB_EDGE) & (dmin < CELL * 0.9 + e / 2)
            if not split.any():
                break
            mid = {}
            newv = []

            def m_(i, j):
                nonlocal nv
                k = (min(i, j), max(i, j))
                if k not in mid:
                    mid[k] = nv
                    newv.append((VV[i] + VV[j]) / 2)
                    nv += 1
                return mid[k]
            keep_f, keep_p = [Fsub[~split]], [Psub[~split]]
            nf = []
            for f in Fsub[split]:
                i, j, k = f
                ij, jk, ki = m_(i, j), m_(j, k), m_(k, i)
                nf += [[i, ij, ki], [ij, j, jk], [ki, jk, k], [ij, jk, ki]]
            keep_f.append(np.array(nf, np.int64))
            keep_p.append(np.repeat(Psub[split], 4))
            Fsub, Psub = np.vstack(keep_f), np.concatenate(keep_p)
            Vl.append(np.array(newv))
        VV = np.vstack(Vl)
        # welded normals over the refined faces
        key = np.round(VV * 1e5).astype(np.int64)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        a, b, c = VV[Fsub[:, 0]], VV[Fsub[:, 1]], VV[Fsub[:, 2]]
        fn = np.cross(b - a, c - a)
        vn = np.zeros((len(uk), 3))
        for j in range(3):
            np.add.at(vn, inv[Fsub[:, j]], fn)
        vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-15
        Vu = np.zeros((len(uk), 3))
        Vu[inv] = VV
        sdr2, udr2, tid2 = signed(Yr, VV, Fsub)
        nn2, _ = rf._normals(VV, Fsub)
        good = udr2 < 0.06
        tree = cKDTree(Yr[good])
        Yg, sg, ng, stg = Yr[good], sdr2[good], nn2[tid2[good]], sr[good]
        incell = tree_c.query(Vu)[0] < CELL * 0.75
        disp = np.zeros(len(uk))
        for vi in np.flatnonzero(incell):
            idx = np.array(tree.query_ball_point(Vu[vi], KERNEL * 2))
            if not len(idx):
                continue
            idx = idx[(ng[idx] @ vn[vi]) > 0.6]
            if len(idx) < 3:
                continue
            d2 = np.sum((Yg[idx] - Vu[vi]) ** 2, 1)
            k = np.exp(-0.5 * d2 / KERNEL ** 2)
            s_ = sg[idx]
            k = k * (np.abs(s_ - np.median(s_)) < 0.008)
            if len(set(stg[idx][k > 0.1])) < 2 or k.sum() < 1.5:
                continue
            disp[vi] = (k * s_).sum() / (k.sum() + 0.3)
        disp = np.clip(disp, -MAX_DISP, MAX_DISP)
        VV = VV + disp[inv][:, None] * vn[inv]
        rec["vertices_moved_2mm"] = int((np.abs(disp) > 0.002).sum())
        rec["faces_added"] = int(len(Fsub) - len(Fr_idx))
        F = np.vstack([Fk[0], Fsub])
        P = np.concatenate([Pk[0], Psub])
        V = VV
        # drop unused vertices
        used = np.unique(F)
        remap = -np.ones(len(V), np.int64)
        remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]
    log(f"  regions: {rec['regions']} cells, {rec.get('faces_added', 0)} faces added, {rec.get('vertices_moved_2mm', 0)} vertices moved > 2 mm")
    return V, F, P, rec


def evaluate(st, Y, part, V, F, P, which, parts=("body", "arm_base", "arm"), cells=None):
    V0, F0, P0, meta = rm._base()
    pidx = {p: i for i, p in enumerate(meta["parts"])}
    out = {}
    for grp, pl in (("body", ("body", "arm_base")), ("arm", ("arm",))):
        m = np.isin(st, which) & np.isin(part, pl)
        if not m.any():
            continue
        s0, u0, _ = signed(Y[m], V0, F0[np.isin(P0, [pidx[p] for p in pl])])
        s1, u1, _ = signed(Y[m], V, F[np.isin(P, [pidx[p] for p in pl])])
        k = (u0 < 0.06)
        if cells is not None and len(cells):
            kk = k & (cKDTree(cells).query(Y[m])[0] < CELL * 0.75)
            if kk.sum() >= 5:
                out[grp + "_in_regions"] = {"n": int(kk.sum()), "before": [round(1000 * float(np.percentile(np.abs(s0[kk]), q)), 2) for q in (50, 75, 90)],
                                            "after": [round(1000 * float(np.percentile(np.abs(s1[kk]), q)), 2) for q in (50, 75, 90)]}
        out[grp] = {"n": int(k.sum()), "before": [round(1000 * float(np.percentile(np.abs(s0[k]), q)), 2) for q in (50, 75, 90)],
                    "after": [round(1000 * float(np.percentile(np.abs(s1[k]), q)), 2) for q in (50, 75, 90)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("root")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--out", default=str(rm.REFINED_FILE))
    ap.add_argument("--poses", default=None)
    a = ap.parse_args()
    global POSES
    POSES = a.poses
    rm.ROVER_REFINED = False
    rm._cache.clear()
    t0 = time.time()
    st, Y, part, recs = load_points(a.work, a.root)
    print("placement corrections (body fit):", json.dumps({k: {kk: round(v, 2) if isinstance(v, float) else v for kk, v in r.items()} for k, r in recs.items()}))
    rigvf, armvf = vf_points()
    val = {}
    if a.validate:
        for h in STATIONS:
            print("leave out", h)
            V, F, P, rec = build(st, Y, part, rigvf, armvf, [s for s in STATIONS if s != h])
            val[h] = evaluate(st, Y, part, V, F, P, [h], cells=rec['region_cells_m'])
            print("  held-out", h, val[h])
    print("final build, all stations")
    V, F, P, rec = build(st, Y, part, rigvf, armvf, STATIONS)
    rec["region_cells_m"] = np.round(rec["region_cells_m"], 3).tolist()
    rec["validation_leave_one_station_out_mm_p50_p75_p90"] = val
    rec["placement_corrections"] = recs
    rec["training"] = evaluate(st, Y, part, V, F, P, STATIONS)
    meta = {"base": rm.base_key(), "made": time.strftime("%Y-%m-%d"), "by": "scripts/dev/rover_model_study/build_refined.py",
            "stations": STATIONS, "vf_table": Path(VF_TABLE).name, **rec}
    np.savez_compressed(a.out, vertices=V.astype(np.float32), faces=F.astype(np.int32), part=P.astype(np.int8),
                        meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("training", rec["training"])
    print(f"wrote {a.out}: {len(V)} vertices, {len(F)} faces ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
