"""1.1.5.dev24 bundle d (Christian, 16 Dec 2026: "build the fix to the holes ... without adding spikes or other
problems"): the holes the fan leaves open are closed as the mast sees them, with rim vertices only."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as sm


def _sheet(holes, n=201, half=20.0, y=-2.0):
    """A flat sheet of n x n vertices under the mast (y up, the mast at the origin), without the cells for which
    ``holes(ix, iz)`` is true."""
    g = np.linspace(-half, half, n)
    X, Z = np.meshgrid(g, g, indexing="ij")
    V = np.stack([X.ravel(), np.full(n * n, y), Z.ravel()], 1).astype(np.float32)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            if holes(i, j):
                continue
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            F += [(a, d, b), (b, d, c)]                          # facing up
    return V, np.asarray(F, np.int64), np.zeros((n * n, 2), np.float32)


def _uv_of(P):
    return np.zeros((len(P), 2), np.float32)


def _open_deg2(V, F, lo=-55.0, hi=-6.5):
    cov = sm.view_cover(np.asarray(V, float), F, 4096)
    H, W = cov.shape
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    return float(((cov == 0) & ((el > lo) & (el < hi))[:, None]).sum()) / (W / 360.0) ** 2


def test_two_holes_touching_at_a_corner_are_closed_with_rim_vertices_only():
    def holes(i, j):                                             # two 2 m squares that meet at one corner: one rim, not simple
        return (130 <= i < 140 and 100 <= j < 110) or (140 <= i < 150 and 110 <= j < 120)
    V, F, uv = _sheet(holes)
    before = _open_deg2(V, F)
    sm.HOLE_VIEW = False
    try:
        V0, F0, _, r0 = sm.close_holes(V, F, uv, _uv_of)
    finally:
        sm.HOLE_VIEW = True
    assert r0["left_open"]["not_simple"] == 1 and len(F0) == len(F)          # as before bundle d: left open
    V1, F1, uv1, r1 = sm.close_holes(V, F, uv, _uv_of)
    assert r1["left_open"]["not_simple"] == 0 and r1["closed_in_view"]["triangles_added"] > 0
    assert before > 3.0 and _open_deg2(V1, F1) < 0.05 * before               # the mast sees (almost) no gap
    old = {tuple(q) for q in np.round(V.astype(float) / 1e-4).astype(np.int64)}
    new = np.round(V1[len(V):].astype(float) / 1e-4).astype(np.int64)
    assert all(tuple(q) in old for q in new)                                  # no vertex made: nothing can stand up
    assert np.allclose(V1[len(V):][:, 1], -2.0) and len(uv1) == len(V1)
    assert r1["closed_in_view"]["longest_edge_m"] <= sm.HOLE_VIEW_MAX_EDGE_M


def test_a_gap_around_a_piece_of_surface_is_closed():
    def holes(i, j):                                             # a 4 m ring of nothing around a 1.6 m piece of surface
        return (160 <= i < 180 and 90 <= j < 110) and not (166 <= i < 174 and 96 <= j < 104)
    V, F, uv = _sheet(holes)
    V1, F1, _, r1 = sm.close_holes(V, F, uv, _uv_of)
    assert r1["closed_in_view"]["triangles_added"] > 0
    assert _open_deg2(V1, F1) < 0.05 * _open_deg2(V, F)
    old = {tuple(q) for q in np.round(V.astype(float) / 1e-4).astype(np.int64)}
    made = [q for q in np.round(V1[len(V):].astype(float) / 1e-4).astype(np.int64) if tuple(q) not in old]
    assert len(made) <= r1["closed"]                             # at most the fans' middles (as before bundle d)


def test_a_sheet_along_the_line_of_sight_is_not_made():
    V, F, uv = _sheet(lambda i, j: False)
    V2 = V.astype(float).copy()
    near = (np.abs(V2[:, 2]) < 1.05) & (np.abs(V2[:, 0] - 4.0) < 0.05)      # a row of vertices 4 m out
    far = (np.abs(V2[:, 2]) < 1.05) & (np.abs(V2[:, 0] - 4.4) < 0.05)       # ... and the next row, dropped 4 m
    V2[far, 1] -= 4.0
    T, rec = sm.close_holes_in_view(V2, np.flatnonzero(near | far), np.zeros((2048, 4096), np.uint8))
    assert rec["along_the_view"] > 0
    r = np.linalg.norm(V2[T], axis=2)
    assert len(T) == 0 or float((r.max(axis=1) / r.min(axis=1)).max()) <= sm.HOLE_VIEW_MAX_RANGE_RATIO
