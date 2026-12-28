"""Behind a ledge that is the skyline there is only sky (rover_photogrammetry.ibr.ledge), on a made-up model: a wall 2 m over the eye at 10 m to the north,
hidden ground behind it that rises to just under the line, and to the east open ground with a far hill that the mast sees."""
import numpy as np
import pytest

pytest.importorskip("open3d")
from rover_photogrammetry.ibr import ledge as L                                   # noqa: E402

STEP = 1.0


def sheet(az, h, y):
    """A sheet over azimuths ``az`` through the level distances ``h`` with the heights ``y``."""
    A, k = np.radians(np.asarray(az, float)), len(h)
    V = np.concatenate([np.stack([hh * np.sin(A), np.full(len(A), yy), -hh * np.cos(A)], 1) for hh, yy in zip(h, y)]).astype(np.float32)
    n = len(A)
    q = np.array([[(r + 1) * n + c, r * n + c, r * n + c + 1, (r + 1) * n + c + 1] for r in range(k - 1) for c in range(n - 1)])
    return V, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def uv_of(X):
    X = np.asarray(X, float)
    return np.stack([np.arctan2(X[:, 0], -X[:, 2]) / 7.0, np.degrees(np.arctan2(X[:, 1], np.hypot(X[:, 0], X[:, 2]))) / 100.0], 1).astype(np.float32)


@pytest.fixture()
def model():
    top = np.degrees(np.arctan2(2.0, 10.0))
    wall = sheet(np.arange(-30, 31, 0.5), [3.0, 10.0, 10.05], [-2.0, -2.0, 2.0])                 # floor, then the wall's face
    hill = [40.0 * np.tan(np.radians(top - 0.1)), 80.0 * np.tan(np.radians(top - 0.1))]
    behind = sheet(np.arange(-30, 31, 0.5), [10.05, 14.0, 40.0, 80.0], [2.0, -1.5, hill[0], hill[1]])
    open_ = sheet(np.arange(30, 91, 0.5), [3.0, 40.0, 80.0], [-2.0, -2.0, 6.0])                  # ground, and a far hill that is seen
    V, F = wall[0], wall[1]
    far_V, far_F = np.concatenate([behind[0], open_[0]]), np.concatenate([behind[1], open_[1] + len(behind[0])])
    line = np.where(np.minimum(np.arange(360) + 0.5, 359.5 - np.arange(360)) < 30, top, np.degrees(np.arctan2(6.0, 80.0)))
    return (V, F, uv_of(V)), (far_V, far_F, uv_of(far_V)), list(line), top


def first_uv(meshes, eye, d):
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene()
    n, U, T = [], [], []
    for V, F, uv in meshes:
        s.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
        U.append(uv), T.append(np.asarray(F))
    h = s.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(np.asarray(eye, float), d.shape), d], 1).astype(np.float32)))
    g, p, b = h["geometry_ids"].numpy().astype(int), h["primitive_ids"].numpy().astype(int), h["primitive_uvs"].numpy()
    out = np.full((len(d), 2), np.nan)
    for i in np.flatnonzero(np.isfinite(h["t_hit"].numpy())):
        a = U[g[i]][T[g[i]][p[i]]]
        out[i] = a[0] * (1 - b[i].sum()) + a[1] * b[i, 0] + a[2] * b[i, 1]
    return out


def test_only_sky_behind_the_ledge_and_nothing_seen_changes(model):
    near, far, line, top = model
    M, rec = L.sky_behind([near, far], line, STEP, uv_of)
    assert rec["triangles"] > 100 and 50 <= rec["ledge_deg"] <= 62
    A, E = np.meshgrid(np.arange(-40, 80, 0.7), np.arange(-20, top + 0.3, 0.31))
    d = L._directions(A.ravel(), E.ravel())
    a, b = first_uv([near, far], (0, 0, 0), d), first_uv(M, (0, 0, 0), d)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-6              # from the mast: the same picture
    # an eye 2.5 m higher sees over the wall what lies behind it: before in the wall's colors, now in the sky's
    d = L._directions(np.linspace(-20, 20, 60), np.full(60, 6.0))
    over = first_uv(M, (0, 2.5, 0), d)[:, 1] * 100.0
    assert np.nanmin(first_uv([near, far], (0, 2.5, 0), d)[:, 1] * 100.0) < top
    assert np.all(over > top + 0.5) and np.all(over < top + 1.0)
    for (V, F, _), (V2, F2, _) in zip([near, far], M):                                              # the shape is the same
        assert np.array_equal(V[F], V2[F2]) and len(F) == len(F2)


def test_the_low_ground_behind_it_stays_a_floor(model):
    near, far, line, _ = model
    M, _ = L.sky_behind([near, far], line, STEP, uv_of)
    V, F, uv = M[1]
    kept = (np.abs(uv[F].mean(1) - far[2][far[1]].mean(1)).max(1) < 1e-6)
    low = V[F][..., 1].max(1) < -1.0
    assert kept[low].all()


def test_land_seen_over_a_ledge_is_left_alone(model):
    """The far hill stands over the wall too: the wall is no skyline then, and nothing changes behind it."""
    near, far, line, top = model
    over = sheet(np.arange(-30, 31, 0.5), [80.0, 81.0], [10.0, 40.0])
    far = (np.concatenate([far[0], over[0]]), np.concatenate([far[1], over[1] + len(far[0])]), uv_of(np.concatenate([far[0], over[0]])))
    line = [26.0 if min(i + 0.5, 359.5 - i) < 30 else v for i, v in enumerate(line)]
    M, rec = L.sky_behind([near, far], line, STEP, uv_of)
    assert rec["triangles"] == 0 and rec["ledge_deg"] == 0
