"""1.0.8: the one sheet carved where the mesh is seen past it (station_mesh.carve_seen) - an overhang stays."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d", exc_type=ImportError)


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
    from rover_photogrammetry.ibr import station_mesh as sm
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


def test_the_model_step_takes_the_rover_model_again_and_the_back_cylinder_is_in(tmp_path):
    """1.0.8 (Christian, 26 Nov 2026): the two deck cylinders at the front stay out of the rover model, the one at the
    back on the center line is real and is in; the model step replaces the rover triangles an earlier mesh step left."""
    import json
    import numpy as np
    import pytest
    from rover_photogrammetry.ibr import mesh as M, rover_model as RM
    names = [s["name"] for s in RM.PART_REMOVE]
    assert names[:2] == ["deck cylinder by the mast", "deck cylinder, left"]   # (1.1.1 removes more: the bracket pin)
    assert not any("back" in n for n in names)
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")
    pose = {"R_block_from_mech": np.eye(3).tolist(), "origin_block_m": [0.0, 0.0, 0.0]}
    try:
        Vm, Fm = RM.model_in_block(pose, parts=("body",))
    except Exception:                                            # the pose's own keys: the folder test on the PC covers it
        pytest.skip("this pose form is not the rover_deck.json's")
    Vt = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    old = Fm[: len(Fm) - 50]                                     # an earlier version's model: fewer triangles
    M.write_mesh(tmp_path / "mesh.ply", np.vstack([Vt, Vm]), np.vstack([[[0, 1, 2]], old + 3]))
    (tmp_path / "mesh_report.json").write_text(json.dumps({"rover_triangles": [1, 1 + len(old)], "rover_deck": {"model_parts": ["body"]}}))
    (tmp_path / "rover_deck.json").write_text(json.dumps(pose))
    (tmp_path / "ground_plane.json").write_text(json.dumps({"centre": [0, 0, 0], "up": [0, 0, 1], "normal": [0, 0, 1], "offset": 0.0, "point": [0, 0, 0], "radius_m": 5.0}))
    sc = M.load_scene(tmp_path, rover_again=True)
    assert sc.rover_triangles == (1, 1 + len(Fm)) and len(sc.mesh_F) == 1 + len(Fm)
    assert M.load_scene(tmp_path).rover_triangles == (1, 1 + len(old))


def test_a_needle_under_the_ledge_stays_out(monkeypatch):
    """4 Dec 2026 (Sol0474's workspace rock): a mesh triangle hanging from the ledge into the air - its centroid near
    the ledge's fused points, its tip near none - is not put in by the carving (CARVE_VERTEX_SUPPORT)."""
    from rover_photogrammetry.ibr import station_mesh as sm
    V, F = _scene()
    tip = np.array([3.3, 0.0, 0.30])                          # under the ledge, in the air (centroid within tol)
    nv = len(V)
    V = np.vstack([V, [[3.2, -0.08, 0.5], [3.2, 0.08, 0.5]], tip])
    F = np.vstack([F, [[nv, nv + 1, nv + 2]]])
    rng = np.random.default_rng(0)
    sup = []                                                  # fused points on the true surfaces only
    sup.append(np.column_stack([rng.uniform(-6, 6, 60000), rng.uniform(-6, 6, 60000), np.zeros(60000)]))
    for z in (0.5, 0.6):
        sup.append(np.column_stack([rng.uniform(3.0, 4.0, 4000), rng.uniform(-1, 1, 4000), np.full(4000, z)]))
    sup = np.vstack(sup)
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    monkeypatch.setattr(sm, "TOP_FLOATERS", False)
    monkeypatch.setattr(sm, "CARVE_STEP_DEG", 0.25)
    monkeypatch.setattr(sm, "CARVE_MAX_EDGE", (5.0, 0.0))
    monkeypatch.setattr(sm, "CARVE_VERTEX_SUPPORT", True)
    Vn, Fn, rec = sm.top_sheet(V, F, P, up, 5.5, 60000, step_m=0.05, support=sup)
    assert not np.any(np.all(np.isclose(Vn, tip, atol=1e-6), axis=1))
    assert all("pieces_left_whole" in r for r in rec["seen_concave"]["rounds"])   # z73: a piece is carved whole or not
