"""Posts and pits in the delivered terrain sheets: per station, how much of the sheet stands as thin tall columns or
falls as narrow deep pits.  python survey.py <stations root> [station ...]"""
import sys, json, glob, os
import numpy as np
from scipy import ndimage as ndi
import open3d as o3d

CELL, R = 0.05, 20.0
POSTS = ((0.3, 0.45), (0.6, 0.9), (1.2, 1.8))      # narrower than (m) and taller than (m)
PITS = ((0.3, 0.45), (0.6, 0.9), (1.2, 1.8), (2.4, 3.6))


def grids(V, F):
    """Top and bottom heights of the sheet on a grid (y up; x, z level)."""
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    n = int(2 * R / CELL)
    ax = -R + CELL * (np.arange(n) + 0.5)
    X, Z = np.meshgrid(ax, ax)
    ins = np.hypot(X, Z) <= R - 0.1
    def cast(y0, dy):
        o = np.stack([X[ins], np.full(ins.sum(), y0), Z[ins]], 1).astype(np.float32)
        d = np.tile(np.array([[0, dy, 0]], np.float32), (len(o), 1))
        t = sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1)))["t_hit"].numpy()
        g = np.full(X.shape, np.nan)
        g[ins] = np.where(np.isfinite(t), y0 + dy * t, np.nan)
        return g
    return cast(float(V[:, 1].max()) + 5, -1.0), cast(float(V[:, 1].min()) - 5, 1.0), ins, X, Z


def measure(V, F):
    top, bot, ins, X, Z = grids(V, F)
    have = np.isfinite(top)
    T = np.where(have, top, -1e4); B = np.where(have, bot, 1e4)
    post = np.zeros(top.shape, bool); pit = np.zeros(top.shape, bool)
    for w, t in POSTS:
        k = max(3, int(round(w / CELL)) | 1)
        er = ndi.grey_erosion(np.where(have, T, 1e4), size=(k, k)); op = ndi.grey_dilation(np.where(have, er, -1e4), size=(k, k))
        post |= have & (T - op > t)
    for w, t in PITS:
        k = max(3, int(round(w / CELL)) | 1)
        di = ndi.grey_dilation(np.where(have, B, -1e4), size=(k, k)); cl = ndi.grey_erosion(np.where(have, di, 1e4), size=(k, k))
        pit |= have & (cl - B > t)
    med = ndi.median_filter(np.where(have, T, 0), size=int(2.0 / CELL) | 1)
    out = {"post_m2": round(float(post.sum()) * CELL ** 2, 3), "pit_m2": round(float(pit.sum()) * CELL ** 2, 3),
           "holes_m2": round(float((ins & ~have).sum()) * CELL ** 2, 3),
           "lowest_below_ground_m": round(float(np.nanmax(np.where(have, med - bot, np.nan))), 2),
           "highest_above_ground_m": round(float(np.nanmax(np.where(have, top - med, np.nan))), 2)}
    lab, nb = ndi.label(post | pit, structure=np.ones((3, 3), bool))
    pieces = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        s = lab[sl] == i
        yy, xx = np.nonzero(s)
        x, z = X[sl][s].mean(), Z[sl][s].mean()
        pieces.append({"m2": round(float(s.sum()) * CELL ** 2, 3), "x": round(float(x), 2), "z": round(float(z), 2), "range_m": round(float(np.hypot(x, z)), 1),
                       "up_m": round(float(np.nanmax((top - med)[sl][s])), 2), "down_m": round(float(np.nanmax((med - bot)[sl][s])), 2),
                       "kind": "post" if post[sl][s].sum() >= pit[sl][s].sum() else "pit"})
    pieces.sort(key=lambda p: -p["m2"] * max(p["up_m"], p["down_m"]))
    out["pieces"] = len(pieces); out["posts"] = sum(p["kind"] == "post" for p in pieces); out["pits"] = sum(p["kind"] == "pit" for p in pieces)
    out["largest"] = pieces[:6]
    return out, (top, bot, post, pit)


if __name__ == "__main__":
    root = sys.argv[1]
    names = sys.argv[2:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(root + "/*/*_station_scape_terrain.npz"))
    res = {}
    for nm in names:
        f = glob.glob(f"{root}/{nm}/*_station_scape_terrain.npz")
        if not f:
            continue
        z = np.load(f[0])
        r, _ = measure(z["V"], z["F"])
        res[nm] = r
        print(nm, {k: v for k, v in r.items() if k != "largest"}, flush=True)
    json.dump(res, open("/tmp/survey_sheets.json", "w"), indent=1)
