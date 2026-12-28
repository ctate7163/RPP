"""1.1.4 (12 Dec 2026): the block mesh is one surface - no vertical line crosses the terrain more than once."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")


def _h(x, y):
    z = 0.15 * np.sin(x * 0.7) * np.cos(y * 0.5) + 0.03 * x
    for cx, cy, s, t in ((3, 1, 0.4, 0.35), (-6, 4, 0.8, 0.6), (10, -8, 1.5, 0.9), (-15, -12, 2.0, 1.2), (20, 5, 1.0, 0.7)):
        z = z + t * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))                # rocks and mounds
    return z


def _terrain(n=400_000, radius=30.0, seed=0):
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.random(n)) * rng.random(n) ** 0.5          # denser near the mast, like a station's cloud
    a = rng.random(n) * 2 * np.pi
    x, y = r * np.cos(a), r * np.sin(a)
    h = _h
    z = h(x, y)
    e = 1e-3
    nx, ny = -(h(x + e, y) - z) / e, -(h(x, y + e) - z) / e
    N = np.stack([nx, ny, np.ones(n)], axis=1)
    N /= np.linalg.norm(N, axis=1)[:, None]
    P = np.stack([x, y, z + rng.normal(0, 0.002, n) * (1 + r / 5)], axis=1)
    return P, N


def _crossings(V, F, radius, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    r = (radius - 1.0) * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    o = np.stack([r * np.cos(a), r * np.sin(a), np.full(n, 50.0)], axis=1)
    d = np.broadcast_to(np.array([0.0, 0.0, -1.0]), o.shape)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    rays = o3d.core.Tensor(np.concatenate([o, d], axis=1).astype(np.float32))
    return sc.count_intersections(rays).numpy()


def test_one_poisson_gives_one_layer_on_rough_ground():
    from rover_photogrammetry.ibr import mesh
    P, N = _terrain()
    pivot = np.array([0.0, 0.0, 2.0])
    V, F, how, rep = mesh.one_surface_poisson(P, N, pivot, (0, 0, 1), 30.0)
    assert len(F) > 10000
    c = _crossings(V, F, 30.0)
    assert (c > 1).mean() < 0.002, f"{100 * (c > 1).mean():.2f} % of vertical lines cross the terrain more than once"
    assert (c == 0).mean() < 0.02, f"{100 * (c == 0).mean():.2f} % of vertical lines find no terrain"
    lab = mesh.connected_components(F, len(V))
    assert np.bincount(lab).max() > 0.98 * len(F)                # one connected sheet
    # true to the ground it was made from
    dz = np.abs(V[:, 2] - _h(V[:, 0], V[:, 1]))[np.hypot(V[:, 0], V[:, 1]) < 28.0]
    assert np.median(dz) < 0.005 and np.percentile(dz, 99) < 0.05, (np.median(dz), np.percentile(dz, 99))


def test_zones_gave_more_than_one_layer():
    """What the test is for: the zones' overlap at the circles (documentation of the fault, not a requirement)."""
    from rover_photogrammetry.ibr import mesh
    P, N = _terrain(n=200_000)
    V, F, _, _ = mesh.zoned_poisson(P, N, np.array([0.0, 0.0, 2.0]), (0, 0, 1), 30.0, height_field=False)
    c = _crossings(V, F, 30.0)
    assert (c > 1).mean() > 0.01


def test_warp_and_back_and_normals():
    from rover_photogrammetry.ibr import mesh
    rng = np.random.default_rng(0)
    X = rng.normal(0, 30, (1000, 3))
    P = np.array([1.0, 2.0, 3.0])
    assert np.allclose(mesh.range_warp(mesh.range_warp(X, P), P, back=True), X, atol=1e-8)
    # a plane's normal stays the plane's normal in the warped space (finite differences)
    n = np.array([0.2, -0.1, 1.0]); n /= np.linalg.norm(n)
    t1 = np.cross(n, [1, 0, 0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    e = 1e-5
    w0 = mesh.range_warp(X, P)
    a = (mesh.range_warp(X + e * t1, P) - w0) / e
    b = (mesh.range_warp(X + e * t2, P) - w0) / e
    nw = np.cross(a, b); nw /= np.linalg.norm(nw, axis=1)[:, None]
    got = mesh.range_warp_normals(np.broadcast_to(n, X.shape), X, P)
    assert np.abs((nw * got).sum(axis=1)).min() > 0.9999


def test_layers_check_sees_a_second_sheet():
    from rover_photogrammetry.ibr import model_check as mc
    g = np.linspace(-20, 20, 81)
    X, Z = np.meshgrid(g, g)
    V = np.stack([X.ravel(), np.full(X.size, -2.0), Z.ravel()], axis=1)          # y up: a floor 2 m under the pivot
    i = np.arange(81 * 81).reshape(81, 81)
    F = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3),
                        np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])

    class C:                                                                     # what layers() needs of a Caster
        def __init__(self, V, F):
            self.part = {"V": V, "F": F}
    one = mc.layers([C(V, F)])
    assert one["worst"] < 0.001
    V2 = V.copy()
    V2[:, 1] -= 0.01                                                             # a second sheet 1 cm under, 4-12 m out
    r = np.hypot(V2[F][:, :, 0], V2[F][:, :, 2]).mean(axis=1)
    two = mc.layers([C(V, F), C(V2, F[(r > 4) & (r < 12)])])
    assert two["worst"] > mc.LAYER_LIMIT and two["mast_by_ring_m"]["4-12"] > 0.3


def test_a_measured_overhang_is_not_trimmed_as_underside():
    """dev6: a down-facing sheet under the surface goes; the same sheet stays where measured down-facing points lie on it."""
    from rover_photogrammetry.ibr import mesh
    g = np.linspace(-2, 2, 41)
    X, Y = np.meshgrid(g, g)
    i = np.arange(41 * 41).reshape(41, 41)
    Fu = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3),
                         np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
    top = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    low = top - [0, 0, 0.3]
    V = np.vstack([top, low])
    if mesh.triangle_geometry(top, Fu)[1][0, 2] < 0:             # the upper sheet faces up
        Fu = Fu[:, ::-1]
    F = np.vstack([Fu, Fu[:, ::-1] + len(top)])                  # the lower sheet faces down
    V1, F1, rep = mesh.trim_underside(V, F, (0, 0, 1))
    assert len(F1) == len(Fu) and rep["dropped"] == len(Fu)
    pts = low[(low[:, 0] > 0)]                                   # measured, down-facing, on half of the lower sheet
    pts = np.repeat(pts, 4, axis=0) + np.random.default_rng(0).normal(0, 0.005, (4 * len(pts), 3))
    V2, F2, rep2 = mesh.trim_underside(V, F, (0, 0, 1), down_points=pts, reach_m=lambda c: np.full(len(c), 0.08))
    assert rep2["measured_overhang_kept"] > 0.4 * len(Fu) and len(Fu) < len(F2) < len(F)
