"""1.1.2 z92: rock faces onto the surface the mast measured (2.5D along the view direction)."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as SM


def _wall(x0=3.0, n=12, h=0.6):
    """A vertical wall facing the pivot (origin, up = y) at x = x0, 1 m wide, h tall, as a grid of triangles."""
    zs, ys = np.linspace(-0.5, 0.5, n), np.linspace(-1.5, -1.5 + h, n)
    Z, Yy = np.meshgrid(zs, ys)
    V = np.stack([np.full(Z.size, x0), Yy.ravel(), Z.ravel()], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [(a, b, c), (b, d, c)]
    return V, np.array(F)


def _points_on(x, h=0.6, k=40000, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.full(k, x), rng.uniform(-1.5, -1.5 + h, k), rng.uniform(-0.5, 0.5, k)], 1)


def test_wall_in_front_moves_back_onto_the_measured_face():
    V, F = _wall(3.0)
    S = _points_on(3.12)                                         # the mast measured the face 12 cm further back
    V2, F2, rec = SM.view_faces(V, F, S, [0, 0, 0], [0, 1, 0])
    assert rec["vertices_moved"] > 0.8 * len(V)
    assert abs(np.median(V2[:len(V), 0] - V[:, 0]) - 0.12) < 0.03                 # onto the plane x = 3.12


def test_wall_on_or_behind_the_measured_face_stays():
    V, F = _wall(3.0)
    for x in (3.0, 2.8):                                         # on it, or the measured surface nearer (a blind side)
        V2, F2, rec = SM.view_faces(V, F, _points_on(x), [0, 0, 0], [0, 1, 0])
        assert rec["vertices_moved"] == 0 and np.allclose(V2, V)


def test_no_jump_onto_a_surface_far_behind():
    V, F = _wall(3.0)
    V2, F2, rec = SM.view_faces(V, F, _points_on(4.5), [0, 0, 0], [0, 1, 0])    # 1.5 m back: another surface
    assert rec["vertices_moved"] == 0


def test_bisection_is_conforming():
    V, F = _wall(3.0, n=4)
    V2, F2, new = SM._bisect(V, F, np.arange(len(F)))
    E = np.sort(np.vstack([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]), 1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    assert cnt.max() <= 2 and len(new) > 0                      # no edge with three triangles, no T-junction left open
    a2 = np.linalg.norm(np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]]), axis=1).sum()
    a1 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    assert abs(a1 - a2) < 1e-9                                   # the same surface, cut


def test_other_viewpoints_off_by_default():
    assert SM.VIEW_OTHER_POINTS is False
    assert len(SM.view_points([0, 0, 0], [[5, 0, 0], [5.5, 0, 0], [40, 0, 0]])) == 2
