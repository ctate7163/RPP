"""The free-space check on one station's cloud, before it is part of the station run (Christian, 8 Dec 2026: "Add
the free space check").

    python free_space_test.py --station D:\\rover_stations\\Sol0474 [--out "D:\\code\\RPP\\Claude outputs"]

Reads the station's cloud (mesh_report.json: points_file, the block's fused.ply), its dense workspace (depth maps,
sparse model), ground_plane.json and mesh.ply.  Writes, changing nothing of the station:
  <station>\\free_space_test.json        counts by range and height, the wall gate before and after, timings
  <station>\\free_space_dropped.npy      the dropped points (block frame, float32) for the station run to use later
  <out>\\<label>_free_space_test.png     a map from above: dropped points by height, the walls that lose their hold
Needs rpp (the bundle e checkout on PYTHONPATH) for the mesh and the wall gate; free_space.py comes from beside this
file when the checkout has no rpp.ibr.free_space.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_cloud(pf: Path, pivot, up, radius_m):
    from rpp.sfm.dense import _PLY_TYPES, read_ply_header
    with open(pf, "rb") as f:
        hdr = read_ply_header(f, pf)
    props, n, inside = [], 0, False
    for ln in hdr.decode("ascii", "replace").splitlines():
        q = ln.split()
        if q[:2] == ["element", "vertex"]:
            n, inside = int(q[2]), True
        elif q[:1] == ["element"]:
            inside = False
        elif inside and q[:1] == ["property"] and len(q) == 3:
            props.append((q[2], _PLY_TYPES[q[1]]))
    a = np.memmap(pf, dtype=np.dtype(props), mode="r", offset=len(hdr), shape=(n,))
    P, u = np.asarray(pivot, float), np.asarray(up, float) / np.linalg.norm(up)
    parts = []
    for i0 in range(0, n, 2_000_000):
        b = a[i0:i0 + 2_000_000]
        X = np.stack([b["x"], b["y"], b["z"]], 1).astype(np.float64)
        v = X - P
        h = np.linalg.norm(v - (v @ u)[:, None] * u, axis=1)
        parts.append(X[h <= radius_m].astype(np.float32))
    del a
    return np.concatenate(parts), n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--station", required=True)
    ap.add_argument("--out", default=r"D:\code\RPP\Claude outputs")
    ap.add_argument("--radius", type=float, default=None)
    a = ap.parse_args(argv)
    try:
        from rpp.ibr import free_space as FS
    except ImportError:
        sys.path.insert(0, str(HERE))
        import free_space as FS
    from rpp.ibr import mesh as M
    st = Path(a.station)
    label = st.name
    var = st / "with_rover" if not (st / "mesh_report.json").is_file() else st
    mrep = json.loads((var / "mesh_report.json").read_text(encoding="utf-8"))
    pf = Path(mrep["points_file"])
    gp = json.loads((var / "ground_plane.json").read_text(encoding="utf-8"))
    pivot, up = np.asarray(gp["centre"], float), np.asarray(gp["up"], float)
    up /= np.linalg.norm(up)
    radius = float(a.radius or FS.RADIUS_M)
    t0 = time.time()
    X, n_all = load_cloud(pf, pivot, up, radius)
    print(f"{label}: {len(X)} of {n_all} fused points within {radius:g} m ({time.time() - t0:.0f} s)", flush=True)
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    drop, rec = FS.free_space_points(X, pf.parent, pivot, up, radius_m=radius, progress=True)
    if "skipped" in rec:
        print(f"free space: not run - {rec['skipped']}", flush=True)
        return 2
    nconf = rec.pop("_conflicts")
    rec.pop("_supports")
    rec.pop("_index")
    print(f"free space: {rec['dropped']} of {rec['points_looked_at']} points dropped, {rec['images_used']} images, {rec['seconds']} s", flush=True)
    v = X.astype(np.float64) - pivot
    hz = np.linalg.norm(v - (v @ up)[:, None] * up, axis=1)
    # height over the local ground: the 10th percentile of the kept points' height in 1 m cells
    ht = v @ up
    cell = np.floor(np.c_[v @ np.cross(up, [1, 0, 0] if abs(up[0]) < .9 else [0, 1, 0]), v @ np.cross(up, np.cross(up, [1, 0, 0] if abs(up[0]) < .9 else [0, 1, 0]))]).astype(np.int64)
    key = (cell[:, 0] + 100000) * 200001 + (cell[:, 1] + 100000)
    order = np.argsort(key, kind="stable")
    ks, starts = np.unique(key[order], return_index=True)
    ground = np.empty(len(X))
    for i, s0 in enumerate(starts):
        s1 = starts[i + 1] if i + 1 < len(starts) else len(order)
        idx = order[s0:s1]
        keep = idx[~drop[idx]]
        ground[idx] = np.percentile(ht[keep if len(keep) else idx], 10)
    above = ht - ground
    rings = [0, 2, 5, 10, 15, 20, 30, 45]
    rec["by_range_m"] = {f"{lo}-{hi}": {"points": int(((hz >= lo) & (hz < hi)).sum()), "dropped": int((drop & (hz >= lo) & (hz < hi)).sum())}
                         for lo, hi in zip(rings[:-1], rings[1:])}
    hb = [-10, 0.1, 0.3, 1.0, 3.0, 100]
    rec["by_height_over_ground_m"] = {f"{lo}-{hi}": {"points": int(((above >= lo) & (above < hi)).sum()),
                                                     "dropped": int((drop & (above >= lo) & (above < hi)).sum())}
                                      for lo, hi in zip(hb[:-1], hb[1:])}
    rec["conflict_histogram"] = np.bincount(np.minimum(nconf, 20)).tolist()
    np.save(st / "free_space_dropped.npy", X[drop])
    # the wall gate on the station's mesh.ply with all points and with the kept ones
    walls = {}
    try:
        V, F = M.read_mesh(var / "mesh.ply")
        rt = tuple(int(x) for x in mrep["rover_triangles"]) if mrep.get("rover_triangles") else None
        idx = M.wall_candidates(V, F, pivot, up, rt)
        far = 80.0
        Xs = X if radius >= far else X
        share_all = M.wall_support(V, F, idx, Xs, pivot)
        share_kept = M.wall_support(V, F, idx, Xs[~drop], pivot)
        held_all = share_all >= M.WALL_SUPPORT_SHARE
        held_kept = share_kept >= M.WALL_SUPPORT_SHARE
        lost = idx[held_all & ~held_kept]
        walls = {"candidates": int(len(idx)), "held_with_all_points": int(held_all.sum()), "held_with_kept_points": int(held_kept.sum()),
                 "lose_their_hold": int(len(lost)), "support_share": M.WALL_SUPPORT_SHARE}
        cen_lost = V[F[lost]].mean(axis=1) if len(lost) else np.zeros((0, 3))
    except Exception as e:                                  # noqa: BLE001
        walls = {"error": f"{type(e).__name__}: {e}"}
        cen_lost = np.zeros((0, 3))
    rec["walls_of_mesh_ply"] = walls
    rec["seconds_total"] = round(time.time() - t0, 1)
    (st / "free_space_test.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("by_range_m", "by_height_over_ground_m", "walls_of_mesh_ply")}, indent=1), flush=True)
    # the map
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < .9 else np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    k = ~drop & (hz < 40)
    sub = np.flatnonzero(k)[:: max(1, int(k.sum() // 400_000))]
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    ax.scatter(v[sub] @ e1, v[sub] @ e2, s=0.2, c="0.75", lw=0, rasterized=True, label="kept points")
    d = np.flatnonzero(drop & (hz < 40))
    sc = ax.scatter(v[d] @ e1, v[d] @ e2, s=1.0, c=np.clip(above[d], 0, 3), cmap="plasma", lw=0, rasterized=True, label="dropped points")
    if len(cen_lost):
        w = cen_lost - pivot
        ax.scatter(w @ e1, w @ e2, s=8, marker="x", c="#2a78d6", lw=0.8, label="walls of mesh.ply that lose their hold")
    plt.colorbar(sc, ax=ax, shrink=0.7, label="dropped point's height over the local ground (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_xlabel("m (plane axis 1)")
    ax.set_ylabel("m (plane axis 2)")
    ax.set_title(f"{label}: free-space check - {rec['dropped']:,} of {rec['points_looked_at']:,} fused points within {radius:g} m dropped "
                 f"({rec['images_used']} images)", fontsize=10)
    ax.legend(loc="lower left", markerscale=6, fontsize=8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{label}_free_space_test.png", bbox_inches="tight")
    print(f"written: {st / 'free_space_test.json'}, {out / (label + '_free_space_test.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
