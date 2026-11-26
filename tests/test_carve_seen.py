"""1.0.8: the one sheet carved where the mesh is seen past it (station_mesh.carve_seen) - an overhang stays."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")


def _box(x0, x1, y0, y1, z0, z1):
    V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                  [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


def _scene():
    """Flat ground; 3 m north-east of the pivot a ledge 0.5 to 0.6 m up reaching 1 m out from its rock."""
    n = 121
    g = np.linspace(-6.0, 6.0, n)
    X, Y = np.meshgrid(g, g)
    Vg = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    Fg = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    parts = [(Vg, Fg), _box(3.0, 4.0, -1.0, 1.0, 0.5, 0.6), _box(4.0, 4.6, -1.0, 1.0, 0.0, 0.6)]
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


_SC = {}


def _hit(V, F, o, d):
    key = (id(V), id(F))
    if key not in _SC:
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        _SC[key] = (sc, V, F)
    r = np.concatenate([o, d / np.linalg.norm(d)])[None].astype(np.float32)
    return float(_SC[key][0].cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()[0])


def test_the_ledge_stays_open(monkeypatch):
    from rpp.ibr import station_mesh as sm
    V, F = _scene()
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    monkeypatch.setattr(sm, "TOP_FLOATERS", False)
    monkeypatch.setattr(sm, "CARVE_STEP_DEG", 0.25)
    monkeypatch.setattr(sm, "CARVE_MAX_EDGE", (5.0, 0.0))             # (the test's boxes are of meter-long triangles)
    monkeypatch.setattr(sm, "TOP_CARVE_SEEN", False)
    Vo, Fo, _ = sm.top_sheet(V, F, P, up, 5.5, 60000, step_m=0.05)
    monkeypatch.setattr(sm, "TOP_CARVE_SEEN", True)
    Vn, Fn, rec = sm.top_sheet(V, F, P, up, 5.5, 60000, step_m=0.05)
    assert rec["seen_concave"]["mesh_triangles"] > 0
    target = np.array([3.8, 0.0, 0.0])                       # the ground under the ledge, seen by the mast below its rim
    d = target - P
    true = np.linalg.norm(d)
    assert _hit(Vo, Fo, P, d) < true - 0.3                  # the old sheet: a wall from the rim straight down
    assert abs(_hit(Vn, Fn, P, d) - true) < 0.1             # carved: the mast sees under the ledge again
    # and no ray from the viewer's volume falls through where the old sheet held it
    for e in sm.CARVE_CHECK_EYES:
        o = P + np.array(e)
        for az in np.radians(np.arange(0, 360, 5)):
            for el in np.radians([-15, -25, -40, -60]):
                dd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                if np.isfinite(_hit(Vo, Fo, o, dd)):
                    assert np.isfinite(_hit(Vn, Fn, o, dd))
