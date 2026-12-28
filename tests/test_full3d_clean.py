"""1.0.9 (Christian, 29 Nov 2026: "remake the Terrain blending, posts and pits, curtains, shell. Build so that own full 3d
will cover everything"): the deep pits raised, the carving held under the cleaned sheet, the textures' detail from one
frame, the shell's back layer colored by its far side, the model checked from the viewer's own eyes and the drive."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d", exc_type=ImportError)


def _grid_mesh(H, step, P):
    """A height field (rows along y, columns along x, heights above the pivot ``P``) as triangles."""
    n = H.shape[0]
    ax = -(n - 1) / 2 * step + step * np.arange(n)
    X, Y = np.meshgrid(ax, ax)
    V = np.stack([X.ravel() + P[0], Y.ravel() + P[1], H.ravel() + P[2]], 1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return V, np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]), X, Y


def test_a_deep_narrow_pit_the_mast_cannot_see_into_is_raised_and_a_bowl_stays():
    from rover_photogrammetry.ibr import station_mesh as sm
    P = np.array([0.0, 0.0, 2.0])
    g, n = 0.05, 241                                             # 12 m square
    H = np.full((n, n), -2.0)
    ax = -(n - 1) / 2 * g + g * np.arange(n)
    X, Y = np.meshgrid(ax, ax)
    shaft = (np.abs(X - 5.0) < 0.25) & (np.abs(Y) < 0.25)       # 0.5 m wide, 6 m deep, 5 m out: the mesh fell through
    bowl = np.hypot(X + 3.0, Y - 3.0) < 1.0                      # 2 m wide, 0.4 m deep: a real hollow
    under = np.hypot(X, Y) < 0.6                                 # 1.2 m wide, 2 m deep, under the mast: its floor is seen
    H[shaft] = -8.0
    H[bowl] = -2.4
    H[under] = -4.0
    V, F, _, _ = _grid_mesh(H, g, P)                             # (block z = the pivot's 2 m + the height about it)
    rc = sm._raycaster(V, F)
    e1, e2, u = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    out, rec = sm.deep_pits(rc, H.astype(np.float32), np.ones(H.shape, bool), X, Y, P, u, e1, e2, g)
    assert out[shaft].min() > -2.5 and rec["pits"] >= 1 and rec["raised_by_m_max"] > 5.0
    assert np.allclose(out[bowl], -2.4)                          # not deeper than its width allows: stays
    assert out[under].min() < -3.9 and rec["kept_seen"] >= 1     # the mast sees its floor: stays


def test_the_carving_puts_back_nothing_the_cleaning_took(monkeypatch):
    """The ledge of test_carve_seen, as if the floaters' rule had lowered it: with the cleaned sheet at the ground no mesh
    triangle above it comes in, and still no ray falls through."""
    from rover_photogrammetry.ibr import station_mesh as sm
    from test_carve_seen import _scene, _hit
    V, F = _scene()
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    for k, v in (("TOP_FLOATERS", False), ("CARVE_STEP_DEG", 0.25), ("CARVE_MAX_EDGE", (5.0, 0.0)), ("TOP_CARVE_SEEN", False),
                 ("TOP_DEEP_PITS", ())):
        monkeypatch.setattr(sm, k, v)
    Vs, Fs, _ = sm.top_sheet(V, F, P, up, 5.5, 60000, step_m=0.05)
    free = sm.carve_seen(Vs, Fs, V, F, P, up, 5.5, cleaned=lambda X: (np.full(len(X), 10.0), (np.asarray(X) - P) @ up))
    held = sm.carve_seen(Vs, Fs, V, F, P, up, 5.5, cleaned=lambda X: (np.full(len(X), -2.0), (np.asarray(X) - P) @ up))
    assert free[2]["mesh_triangles_above_the_cleaned_sheet"] == 0 and free[2]["mesh_triangles"] > 0
    assert held[2]["mesh_triangles_above_the_cleaned_sheet"] > 0
    Vh, Fh = held[0], held[1]
    for e in sm.CARVE_CHECK_EYES[:9]:
        o = P + np.array(e)
        for az in np.radians(np.arange(0, 360, 10)):
            for el in np.radians([-15, -30, -50]):
                dd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                if np.isfinite(_hit(Vs, Fs, o, dd)):
                    assert np.isfinite(_hit(Vh, Fh, o, dd))


def test_the_textures_detail_comes_from_the_best_resolved_frame(tmp_path):
    """Two frames see flat ground: one plain (gray 150) from 4 m, one striped (150 +- 60) from 3 m.  Blended, the stripes
    are weakened; with ``detail_one_frame`` they come whole from the nearer frame, and the mean brightness is the same."""
    import cv2
    import pycolmap
    from rover_photogrammetry.ibr import ods as O
    from rover_photogrammetry.ibr.raycast import Scene
    Vg = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], float)
    sc = Scene((Vg, np.array([[0, 1, 2], [0, 2, 3]])))
    W = H = 400
    cam = pycolmap.Camera(model="PINHOLE", width=W, height=H, params=[200.0, 200.0, 200.0, 200.0])
    R = np.diag([1.0, -1.0, -1.0])
    plain = np.full((H, W, 3), 150, np.uint8)
    stripes = plain.copy()
    stripes[:, 0::4] = 210
    stripes[:, 1::4] = 210
    stripes[:, 2::4] = 90
    stripes[:, 3::4] = 90
    srcs = []
    for i, (x, z, img) in enumerate(((-0.1, 4.0, plain), (0.1, 3.0, stripes))):
        f = tmp_path / f"g{i}.png"
        cv2.imwrite(str(f), img)
        srcs.append(O.SourceImage(f.name, cam, R, np.array([x, 0.0, z]), f, None, 1.0))
    xs = np.linspace(-0.3, 0.3, 241)
    o = np.stack([xs, np.zeros_like(xs), np.full_like(xs, 3.5)], 1)
    d = np.tile([[0.0, 0.0, -1.0]], (len(xs), 1))
    a = O.shade_rays(sc, srcs, o, d)["rgb"][:, 0].astype(float)
    b = O.shade_rays(sc, srcs, o, d, detail_one_frame=64.0)["rgb"][:, 0].astype(float)
    assert b.std() > 1.4 * a.std() and abs(b.mean() - a.mean()) < 4.0


def test_the_back_layer_is_colored_by_its_far_side():
    """Behind a wall the back layer's vertices - the skirt and the floor under it - take the far side's direction."""
    from rover_photogrammetry.ibr import shell
    from test_shell import _depth
    dep = _depth(wall=(100.0, 140.0, 6.0, 25.0))
    old = shell.FLOOR_FAR_COLOR
    try:
        shell.FLOOR_FAR_COLOR = False
        a = shell.build_shell(dep)
        shell.FLOOR_FAR_COLOR = True
        b = shell.build_shell(dep)
    finally:
        shell.FLOOR_FAR_COLOR = old

    def off_own(sh):
        back = sh["layer"] == 1
        v = sh["V"][back].astype(float)
        el = np.degrees(np.arcsin(v[:, 1] / np.linalg.norm(v, axis=1)))
        return int((np.abs(el - sh["el"][back]) > 0.2).sum())
    assert off_own(b) > off_own(a) > 0
    # on the disc a vertex takes the picture of the direction it is colored by (shell._dirs)
    front = b["layer"] == 0
    v = b["V"][front].astype(float)
    assert np.allclose(shell._dirs(b["el"][front], b["az"][front]), v / np.linalg.norm(v, axis=1)[:, None], atol=1e-3)


def test_the_model_check_looks_from_the_viewers_eyes_and_the_drive():
    from rover_photogrammetry.ibr import model_check as mc
    assert all(e[1] <= 0.1 + 1e-9 and np.hypot(e[0], e[2]) <= 2.0 + 1e-6 for e in mc.VIEW_EYES)
    V, F, _, _ = _grid_mesh(np.zeros((81, 81)), 0.5, np.zeros(3))
    V = V[:, [0, 2, 1]] - np.array([0.0, 1.8, 0.0])              # page frame: y up, the ground 1.8 m under the pivot
    part = {"name": "terrain", "V": V.astype(np.float32), "F": F[:, ::-1].astype(np.uint32), "uv": np.zeros((len(V), 2), np.float32),
            "tex": np.full((4, 4, 3), 100, np.uint8)}
    eyes = mc.drive_eyes([mc.Caster(part)])
    assert len(eyes) == len(mc.DRIVE_SPOTS) and all(abs(e[1]) < 1e-3 for e in eyes)


def test_points_no_two_places_saw_are_dropped_when_alone(tmp_path, monkeypatch):
    """Ground points fused from two cameras 0.4 m apart, a few more from one place among them, and a cluster in the air
    from one place: the cluster goes, the one-place points on the ground stay."""
    import sys
    import types
    from rover_photogrammetry.ibr import mesh as M
    rng = np.random.default_rng(0)
    g = np.c_[rng.uniform(-3, 3, 40000), rng.uniform(2, 8, 40000), np.zeros(40000)]      # ground, triangulated (1100 a m2)
    g1 = np.c_[rng.uniform(-3, 3, 300), rng.uniform(2, 8, 300), np.zeros(300)]            # ground, one place
    air = np.c_[rng.normal(0, 0.05, 40), rng.normal(5, 0.05, 40), 2.5 + rng.normal(0, 0.05, 40)]   # a post, one place
    X = np.vstack([g, g1, air])
    centers = {1: (-0.2, 0, 2), 2: (0.2, 0, 2), 3: (0.0, 0, 1), 4: (0.001, 0, 1)}          # 3 and 4: the same place
    views = [[0, 1]] * len(g) + [[2, 3]] * len(g1) + [[2, 3]] * len(air)
    buf = [len(X), 0]
    for vv in views:
        buf += [len(vv)] + vv
    ply = tmp_path / "fused.ply"
    ply.write_bytes(b"")
    np.asarray(buf, np.uint32).tofile(str(ply) + ".vis")
    (tmp_path / "sparse").mkdir()
    (tmp_path / "sparse" / "images.bin").write_bytes(b"")

    class Im:
        def __init__(self, c):
            self.c = np.asarray(c, float)

        def projection_center(self):
            return self.c
    fake = types.SimpleNamespace(Reconstruction=lambda p: types.SimpleNamespace(images={k: Im(v) for k, v in centers.items()}))
    monkeypatch.setitem(sys.modules, "pycolmap", fake)
    drop, rec = M.one_place_points(X, ply, (0, 0, 2), (0, 0, 1))
    assert rec["one_place"] == len(g1) + len(air)
    assert drop[len(g) + len(g1):].all() and drop[len(g):len(g) + len(g1)].mean() < 0.05 and not drop[:len(g)].any()


def test_a_mesh_of_the_uncleaned_cloud_is_made_again(tmp_path):
    import json
    from rover_photogrammetry.ibr import single_sites as S
    (tmp_path / "mesh_report.json").write_text(json.dumps({"scene": {}}))
    run = {"out": str(tmp_path)}
    assert S.mesh_unclean(run)
    (tmp_path / "mesh_report.json").write_text(json.dumps({"one_place": {"dropped": 3}}))
    assert S.mesh_unclean(run) is None


def test_terrain_support_reads_the_terrain_record(tmp_path):
    """5 Dec 2026 (Bell Island Sol1454: a ground plane for a terrain, no flag): the terrain's own record says how many
    points of the dense cloud lie under it."""
    import json
    from rover_photogrammetry.ibr import model_check as mc
    assert mc.terrain_support(tmp_path, "Sol1") is None                                  # no record
    (tmp_path / "Sol1_station_scape_terrain.json").write_text(json.dumps({"vertices": 10}), encoding="utf-8")
    assert mc.terrain_support(tmp_path, "Sol1") is None                                  # a record older than 1.1.1
    (tmp_path / "Sol1_station_scape_terrain.json").write_text(json.dumps({"top_sheet": {}}), encoding="utf-8")
    assert mc.terrain_support(tmp_path, "Sol1") == 0                                     # built without a cloud
    (tmp_path / "Sol1_station_scape_terrain.json").write_text(
        json.dumps({"top_sheet": {"mvs_support": {"points": 7600000}}}), encoding="utf-8")
    assert mc.terrain_support(tmp_path, "Sol1") == 7600000
