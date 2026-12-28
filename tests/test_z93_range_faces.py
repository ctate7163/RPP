"""1.1.2 z93: a rock's faces from the mast's range image in place of the sheet's drape columns."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as SM


def _sheet_with_block(step=0.05):
    """A height field 2-5 m north (-z) of the pivot at y=-1.5 with a 0.6 m block from z=-3.0 to -3.8, x in -0.5..0.5:
    the drape gives a vertical face at z=-3.0 made of columns."""
    xs = np.arange(-1.0, 1.0001, step)
    zs = np.arange(-5.0, -2.0001, step)
    X, Z = np.meshgrid(xs, zs)
    H = np.where((np.abs(X) <= 0.5) & (Z <= -3.0) & (Z >= -3.8), -0.9, -1.5)
    V = np.stack([X.ravel(), H.ravel(), Z.ravel()], 1)
    nx = len(xs)
    F = []
    for i in range(len(zs) - 1):
        for j in range(nx - 1):
            a, b, c, d = i * nx + j, i * nx + j + 1, (i + 1) * nx + j, (i + 1) * nx + j + 1
            F += [(a, c, b), (b, c, d)]
    return V, np.array(F)


def _points(undercut=0.15, k=600000, seed=0):
    """What the mast measured: the ground, the block's top, and its face - undercut ``undercut`` m below its top."""
    rng = np.random.default_rng(seed)
    g = np.c_[rng.uniform(-1, 1, k), np.full(k, -1.5), rng.uniform(-5, -2, k)]
    g = g[~((np.abs(g[:, 0]) <= 0.5) & (g[:, 2] <= -3.0 + undercut) & (g[:, 2] >= -3.8))]
    top = np.c_[rng.uniform(-0.5, 0.5, k // 4), np.full(k // 4, -0.9), rng.uniform(-3.8, -3.0, k // 4)]
    y = rng.uniform(-1.5, -0.9, k // 2)
    face = np.c_[rng.uniform(-0.5, 0.5, k // 2), y, -3.0 + undercut * (y < -1.0)]     # undercut below 0.5 m height
    return np.vstack([g, top, face])


def test_face_patch_replaces_the_columns():
    V, F = _sheet_with_block()
    V2, F2, rec = SM.view_face_patches(V, F, _points(), [0, 0, 0], [0, 1, 0])
    assert rec["faces"] >= 1 and rec["patch_triangles"] > 100 and rec["sheet_removed"] > 0
    assert len(V2) == len(np.unique(F2))                       # no vertex left unused
    # the face near the pivot is now where the mast saw it: the undercut part about 15 cm back
    c = V2[F2].mean(1)
    n = np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]])
    steep = np.abs(n[:, 1]) / np.linalg.norm(n, axis=1) < 0.5
    low = steep & (np.abs(c[:, 0]) < 0.3) & (c[:, 1] < -1.1) & (c[:, 1] > -1.45)
    assert low.sum() > 20 and abs(np.median(c[low, 2]) - (-2.85)) < 0.05


def test_off_switch(monkeypatch):
    V, F = _sheet_with_block()
    monkeypatch.setattr(SM, "VIEW_PATCH", False)
    V2, F2, rec = SM.view_face_patches(V, F, _points(), [0, 0, 0], [0, 1, 0])
    assert rec["on"] is False and V2 is V and F2 is F


def test_no_support_no_change():
    V, F = _sheet_with_block()
    V2, F2, rec = SM.view_face_patches(V, F, None, [0, 0, 0], [0, 1, 0])
    assert rec["on"] is False and V2 is V


def _curtain(n=10, x0=3.0, h=0.6):
    """A vertical curtain 1 m wide at x = x0, from y=-1.5 up h, between a held top edge and a held foot."""
    zs, ys = np.linspace(-0.5, 0.5, n), np.linspace(-1.5, -1.5 + h, n)
    Z, Yy = np.meshgrid(zs, ys)
    V = np.stack([np.full(Z.size, x0), Yy.ravel(), Z.ravel()], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [(a, b, c), (b, d, c)]
    return V, np.array(F)


def test_unmeasured_curtain_is_opened_and_a_measured_wall_kept():
    V, F = _curtain()
    rng = np.random.default_rng(0)
    edges = np.vstack([np.c_[np.full(400, 3.0), np.full(400, -0.9), rng.uniform(-0.5, 0.5, 400)],     # the top edge
                       np.c_[np.full(400, 3.0), np.full(400, -1.5), rng.uniform(-0.5, 0.5, 400)]])    # the foot
    V2, F2, rec = SM.split_held_walls(V, F, edges, [0, 0, 0], [0, 1, 0])
    assert rec.get("opened", 0) > 0.5 * len(F)                      # only the edges measured: the curtain goes
    face = np.c_[np.full(20000, 3.0), rng.uniform(-1.5, -0.9, 20000), rng.uniform(-0.5, 0.5, 20000)]
    V3, F3, rec3 = SM.split_held_walls(V, F, np.vstack([edges, face]), [0, 0, 0], [0, 1, 0])
    assert rec3.get("opened", 0) == 0 and len(F3) == len(F)         # a measured face stays


def test_other_viewpoints_do_not_make_a_face_twice():
    V, F = _sheet_with_block()
    S = _points()
    V1, F1, r1 = SM.view_face_patches(V, F, S, [0, 0, 0], [0, 1, 0], views=None)
    V2, F2, r2 = SM.view_face_patches(V, F, S, [0, 0, 0], [0, 1, 0], views=[[0.3, 0.0, 0.0]])   # nearly the same place
    assert len(r2["views"]) == 1                                    # merged into the pivot (within 1 m)
    V3, F3, r3 = SM.view_face_patches(V, F, S, [0, 0, 0], [0, 1, 0], views=[[1.5, 0.0, 0.0]])
    assert r3["views"][1]["face_bins"] < 0.5 * r3["views"][0]["face_bins"] + 1    # the same face mostly held already
