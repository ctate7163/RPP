"""rover_photogrammetry.ibr.free_space: a slab floating over the ground goes, a rock and the ground behind it stay."""
import numpy as np

from rover_photogrammetry.ibr import free_space as FS


def _look_at(C, target):
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])                      # world -> camera rows


def _render(R, C, K, rock):
    """The camera-z depth of the ground z = 0 and an axis box ``rock`` (lo, hi) seen by a pinhole camera."""
    fx, fy, cx, cy, W, H = K
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)       # camera rays with z = 1
    dw = dc @ R                                                                # world directions (z_cam = 1 per unit)
    t = np.where(dw[..., 2] < -1e-9, -C[2] / dw[..., 2], np.inf)              # the ground
    lo, hi = (np.asarray(b, float) for b in rock)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - C) / dw, (hi - C) / dw
    tn = np.nanmax(np.minimum(t1, t2), axis=-1)
    tf = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tf >= tn) & (tn > 0)
    t = np.where(hit & (tn < t), tn, t)
    return np.where(np.isfinite(t), t, 0).astype(np.float32)


def test_slab_dropped_rock_and_hidden_ground_kept():
    rock = ((3.0, -0.5, 0.0), (4.0, 0.5, 1.0))
    K = (80.0, 80.0, 80.0, 60.0, 160, 120)
    cams = [np.array([0.0, 0.0, 2.0]), np.array([0.0, 2.0, 2.0]), np.array([0.0, -2.0, 2.0]), np.array([7.0, 3.0, 2.0])]
    views = []
    for C in cams:
        R = _look_at(C, (4.0, 0.0, 0.0))
        views.append((R, C, K, _render(R, C, K, rock)))
    rng = np.random.default_rng(1)
    ground = np.c_[rng.uniform(1, 8, 400), rng.uniform(-2, 2, 400), np.zeros(400)]
    ground = ground[~((ground[:, 0] > 2.9) & (ground[:, 0] < 4.1) & (np.abs(ground[:, 1]) < 0.6))]
    rock_top = np.c_[rng.uniform(3.05, 3.95, 100), rng.uniform(-0.45, 0.45, 100), np.ones(100)]
    rock_face = np.c_[np.full(100, 3.0), rng.uniform(-0.45, 0.45, 100), rng.uniform(0.05, 0.95, 100)]
    behind = np.c_[rng.uniform(4.1, 5.0, 100), rng.uniform(-0.3, 0.3, 100), np.zeros(100)]   # hidden from some cameras
    slab = np.c_[rng.uniform(5.5, 6.5, 100), rng.uniform(-1, 1, 100), np.full(100, 0.8)]      # nothing there
    X = np.concatenate([ground, rock_top, rock_face, behind, slab]).astype(np.float32)
    nconf, nsup = np.zeros(len(X), np.int16), np.zeros(len(X), np.int16)
    for v in views:
        FS.add_view(X, v, nconf, nsup)
    drop = (nconf >= FS.MIN_CONFLICTS) & (nconf > nsup)
    k = np.cumsum([0, len(ground), len(rock_top), len(rock_face), len(behind), len(slab)])
    parts = {n: drop[k[i]:k[i + 1]] for i, n in enumerate(["ground", "rock_top", "rock_face", "behind", "slab"])}
    assert parts["slab"].mean() > 0.9
    for n in ("ground", "rock_top", "rock_face", "behind"):
        assert parts[n].mean() < 0.02, (n, parts[n].mean())


def test_window_min_ignores_holes():
    d = np.array([[0, 5, 5], [5, 2, 5], [5, 5, 0]], np.float32)
    m = FS._window_min(d, 1)
    assert m[0, 0] == 2 and m[1, 1] == 2 and np.isinf(FS._window_min(np.zeros((2, 2), np.float32), 1)).all()


def test_colmap_array_round_trip(tmp_path):
    d = np.arange(12, dtype=np.float32).reshape(3, 4)
    f = tmp_path / "x.geometric.bin"
    f.write_bytes(b"4&3&1&" + np.asfortranarray(d.T).astype(np.float32).tobytes(order="F"))
    assert np.array_equal(FS.read_colmap_array(f), d)
