"""rover_photogrammetry.ibr.station_mesh.layout_xatlas: a curved part becomes few charts, every texel maps onto its own triangle, the
reserved strip stays free."""
import numpy as np
import pytest

xatlas = pytest.importorskip("xatlas")
from rover_photogrammetry.ibr import station_mesh as SM  # noqa: E402


def _cylinder(n=48, h=6, r=0.05, length=0.6):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z = np.linspace(0, length, h)
    V = np.array([[r * np.cos(t), r * np.sin(t), zz] for zz in z for t in a])
    F = []
    for i in range(h - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [[p, q, p + n], [q, q + n, p + n]]
    return V, np.array(F)


def test_cylinder_in_few_charts_and_texels_on_their_triangles():
    V, F = _cylinder()
    # the same cylinder as triangle soup, as the rover part arrives (no shared vertices)
    Vs = V[F].reshape(-1, 3)
    Fs = np.arange(len(Vs)).reshape(-1, 3)
    cells = SM.layout_xatlas(Vs, Fs, 512, reserved=[(0, 0, 4, 64)], padding=2)
    assert cells["xatlas"]["charts"] <= 4 and cells["xatlas"]["vertices_indexed"] == len(V)
    tm, A = cells["tri_map"], cells["tri_A"]
    assert (tm[0:64, 0:5] < 0).all() and cells["uv"][..., 0].min() * 512 >= 4
    ys, xs = np.nonzero(tm >= 0)
    t = tm[ys, xs]
    P = A[t, :, 0] * (xs + 0.5)[:, None] + A[t, :, 1] * (ys + 0.5)[:, None] + A[t, :, 2]
    VF = Vs[Fs][t]
    n = np.cross(VF[:, 1] - VF[:, 0], VF[:, 2] - VF[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    assert np.abs(((P - VF[:, 0]) * n).sum(1)).max() < 1e-9                  # on the triangle's plane
    assert cells["xatlas"]["texture_share"] > 0.3
    # the chart map and the fill: an uncolored chart gets the default, a colored one fills itself
    rgb = np.zeros((512, 512, 3), np.float32)
    have = np.zeros((512, 512), bool)
    have[tm >= 0] = (xs % 2 == 0)
    rgb[have] = 100.0
    n_ = SM.fill_chart_masks(rgb, have, cells, (7.0, 7.0, 7.0))
    assert n_ > 0 and np.allclose(rgb[(tm >= 0)], 100.0, atol=1e-3)
