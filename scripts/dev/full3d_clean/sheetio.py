"""A station's mesh and frame, for the terrain-sheet experiments (no frames needed)."""
import json, glob, os
import numpy as np
import open3d as o3d


def load(d):
    st = json.load(open(os.path.join(d, "station.json")))
    rep = json.load(open(os.path.join(d, "mesh_report.json")))
    m = o3d.io.read_triangle_mesh(os.path.join(d, "mesh.ply"))
    V, F = np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int64)
    P = np.array(st["pivot_block_m"], float)
    u, n, e = (np.array(st[k], float) for k in ("up_block", "north_block", "east_block"))
    tt = rep.get("terrain_triangles")
    fill = None
    if tt:
        fill = np.ones(len(F), bool)
        fill[tt[0]:tt[1]] = False
    rt = rep.get("rover_triangles")
    if rt:
        keep = np.ones(len(F), bool); keep[rt[0]:rt[1]] = False
        F = F[keep]; fill = None if fill is None else fill[keep]
    return V, F, P, u, n, e, fill, st, rep


def near(V, F, P, u, fill, radius=20.5):
    d = V - P
    hor = np.linalg.norm(d - np.outer(d @ u, u), axis=1)
    kw = (hor <= radius)[F].any(axis=1)
    return F[kw], None if fill is None else fill[kw]
