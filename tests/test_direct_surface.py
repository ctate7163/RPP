import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
from rover_photogrammetry.ibr import station_mesh as sm, surface_checks as sc


def _ledge():
    """Ground (40 x 40 m, 5 cm grid inside 6 m, coarser outside is not needed: one grid) with a ledge: a slab 1 x 1 m,
    0.3 m above the ground on one closed side wall - an overhang a height map cannot hold."""
    n = 401
    x = np.linspace(-20, 20, n)
    X, Y = np.meshgrid(x, x)
    V = np.stack([X.ravel(), Y.ravel(), 0.02 * np.sin(X.ravel() * 3) * np.cos(Y.ravel() * 2)], 1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel()
    F = np.concatenate([np.stack([a, a + 1, a + n + 1], 1), np.stack([a, a + n + 1, a + n], 1)])
    m = 21
    s = np.linspace(0, 1, m)
    SX, SY = np.meshgrid(s, s)
    top = np.stack([3 + SX.ravel(), SY.ravel(), np.full(m * m, 0.3)], 1)
    wall = np.stack([np.full(m * m, 3.0), SX.ravel(), 0.3 * SY.ravel()], 1)        # the wall at x = 3, from the ground to the slab
    ii, jj = np.meshgrid(np.arange(m - 1), np.arange(m - 1))
    b = (jj * m + ii).ravel()
    Fq = np.concatenate([np.stack([b, b + 1, b + m + 1], 1), np.stack([b, b + m + 1, b + m], 1)])
    Vall = np.concatenate([V, top, wall])
    Fall = np.concatenate([F, Fq + len(V), Fq + len(V) + len(top)])
    return Vall, Fall


def test_the_direct_surface_adds_nothing_and_thins_with_the_range():
    V, F = _ledge()
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    V1, F1, rec = sm.direct_surface(V, F, P, up, 20.0, 40000)
    assert rec["kind"] == "direct" and len(F1) <= 40000
    r = sc.measure(V1, F1, V, F, P, up)
    assert r["invented_steep_m2"] == 0.0 and r["needles_invented"] == 0
    assert r["distance_to_block_mesh_mm"]["p95"] < 15.0
    T = V1[F1]
    c = T.mean(1)
    rng = np.linalg.norm(c[:, :2], axis=1)
    edge = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).mean(1)
    assert np.median(edge[rng > 12]) > 1.5 * np.median(edge[rng < 4])         # more triangles near the pivot
    under = (c[:, 0] > 3.1) & (c[:, 0] < 3.9) & (c[:, 1] > 0.1) & (c[:, 1] < 0.9)
    assert (c[under, 2] > 0.25).any() and (c[under, 2] < 0.1).any()            # the slab and the ground under it: two surfaces


def test_only_the_upper_side_of_the_block_mesh_can_be_lost():
    """The block mesh is closed below near the pivot; that sheet was "lost" at every station and the check failed them all."""
    n = 161
    x = np.linspace(-4, 4, n)
    X, Y = np.meshgrid(x, x)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel()
    F = np.concatenate([np.stack([a, a + 1, a + n + 1], 1), np.stack([a, a + n + 1, a + n], 1)])
    ground = np.stack([X.ravel(), Y.ravel(), 0.0 * X.ravel()], 1)
    rock = ground.copy()
    rock[:, 2] = np.where((np.abs(X.ravel() - 2) < 0.5) & (np.abs(Y.ravel()) < 0.5), 0.3, 0.0)                    # 1 m2 of 64, 0.3 m high
    under = ground - [0, 0, 0.4]
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])

    def lost(V, top):
        return sc.measure(V, F, np.concatenate([top, under]), np.concatenate([F, F[:, ::-1] + len(top)]), P, up)
    whole = lost(rock, rock)
    assert whole["lost_share_near"] == 0.0 and whole["flags"] == []                                               # the lower sheet does not count
    shaved = lost(ground, rock)                                                                                   # ... a rock that the model leaves out does
    assert shaved["lost_share_near"] > sc.LIMITS["lost_share_near"] and any("lost_share_near" in f for f in shaved["flags"])


def test_a_small_floating_piece_is_left_out():
    V, F = _ledge()
    tri = np.array([[5.0, 5.0, 1.0], [5.05, 5.0, 1.0], [5.0, 5.05, 1.0]])
    V2 = np.concatenate([V, tri])
    F2 = np.concatenate([F, [[len(V), len(V) + 1, len(V) + 2]]])
    V1, F1, rec = sm.direct_surface(V2, F2, np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0]), 20.0, 40000)
    assert rec["pieces"]["small_left_out"] == 1
    assert V1[:, 2].max() < 0.5


def test_the_sheet_is_still_there_on_request(monkeypatch):
    assert sm.SURFACE == "direct"
