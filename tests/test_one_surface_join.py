"""1.2.1: the full 3D model as one surface (rover_photogrammetry.ibr.one_surface; the layers check of 1.1.4 is tests/test_one_surface.py) - the far land sewn to the terrain's rim, no shell.

The faults these guard against, each seen on real stations: a black line where the shell lay within centimeters of the
terrain (two surfaces), black where a surface was not filled in (an edge with one triangle), and a vertex of one side
in the middle of an edge of the other (a hairline crack)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry.ibr import one_surface as OS

ROOT = Path(__file__).resolve().parents[1]


def disc(radius=40.0, rings=24, n=180, y=-2.0, bump=0.3, doubled=True):
    """A terrain part: a disc about the mast with relief; with ``doubled`` every vertex of one sector is stored twice
    (the real terrain's vertices are doubled along its texture's seams)."""
    r = np.linspace(radius / rings, radius, rings)
    a = np.arange(n) * 2 * np.pi / n
    R, A = np.meshgrid(r, a, indexing="ij")
    V = np.stack([R * np.sin(A), y + bump * np.sin(3 * A) * R / radius, -R * np.cos(A)], -1).reshape(-1, 3)
    V = np.vstack([[0.0, y, 0.0], V]).astype(np.float32)
    idx = 1 + np.arange(rings * n).reshape(rings, n)
    F = [(0, idx[0, (j + 1) % n], idx[0, j]) for j in range(n)]
    for i in range(rings - 1):
        for j in range(n):
            a0, a1, b0, b1 = idx[i, j], idx[i, (j + 1) % n], idx[i + 1, j], idx[i + 1, (j + 1) % n]
            F += [(a0, a1, b1), (a0, b1, b0)]
    F = np.asarray(F, np.int64)
    if doubled:                                                  # the triangles of one sector on copies of their vertices
        sec = (np.arctan2(V[F][:, :, 0], -V[F][:, :, 2]).mean(axis=1) % (2 * np.pi)) < 1.0
        ids = np.unique(F[sec])
        new = np.full(len(V), -1, np.int64)
        new[ids] = len(V) + np.arange(len(ids))
        F[sec] = new[F[sec]]
        V = np.vstack([V, V[ids]])
    return V, F.astype(np.uint32), np.zeros((len(V), 2), np.float32)


def depth_image(H=720, W=1440, y=-2.0, ridge=True):
    """A center depth image: flat ground ``-y`` under the pivot, a ridge 60 m off over a third of the azimuths (a step
    in depth against the ground behind it), sky above."""
    el = np.radians(90.0 - (np.arange(H) + 0.5) / H * 180.0)[:, None]
    az = (np.arange(W) + 0.5) / W * 2 * np.pi
    rng = np.where(el < -0.002, -y / np.maximum(np.sin(-el), 1e-6), np.inf) * np.ones((1, W))
    rng[rng > 2500.0] = np.inf
    if ridge:
        m = (az > 1.0) & (az < 3.0)
        top = np.radians(4.0)
        hit = (el < top) & m[None, :]
        rng = np.where(hit, np.minimum(rng, 60.0 / np.cos(el)), rng)
    return rng.astype(np.float32)


@pytest.fixture(scope="module")
def station():
    from rover_photogrammetry.ibr.shell import build_shell
    tV, tF, tuv = disc()
    sh = build_shell(depth_image())
    return tV, tF, tuv, sh["V"], sh["F"], np.zeros((len(sh["V"]), 2), np.float32), sh["layer"]


def test_the_join_leaves_no_open_edge_and_nothing_over_the_terrain(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    ck = OS.check(J["V"], J["F"], J["part"])
    assert ck["open_edges_outside_terrain"] == 0, ck
    assert ck["over_terrain_m2"] < 1.0, ck
    assert ck["open_edges"] == 0, ck                             # this terrain has no opening of its own
    assert ck["ok"]
    assert J["record"]["far_openings_closed"] > 0                # the slits at the ridge's step in depth
    np.testing.assert_array_equal(J["V"][:len(tV)], tV)          # the real mesh, untouched
    np.testing.assert_array_equal(J["F"][:len(tF)], tF)


def test_every_rim_edge_has_exactly_one_sewn_triangle_on_its_own_vertices(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    rim, openings, _ = OS.rim_loop(tV, tF)
    assert openings == []
    Z = J["F"].astype(np.int64)[J["part"] == 1]
    sewn = {tuple(sorted(e)) for t in Z for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    rim_edges = [tuple(sorted((int(rim[k]), int(rim[(k + 1) % len(rim)])))) for k in range(len(rim))]
    assert all(e in sewn for e in rim_edges)                     # no rim edge without its triangle (no gap at the cut)
    on_rim = np.isin(Z, rim).sum(axis=1)
    assert int((on_rim == 2).sum()) == len(rim)                  # one triangle an edge - none split by a far vertex
    assert int((on_rim == 3).sum()) == 0


def test_todays_two_meshes_fail_the_check(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    V = np.vstack([tV, sV])
    F = np.vstack([tF.astype(np.int64), sF.astype(np.int64) + len(tV)])
    part = np.r_[np.zeros(len(tF), np.uint8), np.full(len(sF), 2, np.uint8)]
    ck = OS.check(V, F, part)
    assert not ck["ok"]
    assert ck["over_terrain_m2"] > OS.OVER_TERRAIN_M2           # the shell begins inside the terrain (35 m)
    assert ck["open_edges_outside_terrain"] > 0                  # and is not joined to it


def test_a_gap_in_the_join_is_found(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    k = int(np.flatnonzero(J["part"] == 1)[7])
    ck = OS.check(J["V"], np.delete(J["F"], k, axis=0), np.delete(J["part"], k))
    assert not ck["ok"] and ck["open_edges_outside_terrain"] >= 2        # its neighbors' sides (the rim's own is the terrain's)


def test_a_terrain_without_one_rim_is_refused(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    half = tF[np.arctan2(tV[tF][:, :, 0], -tV[tF][:, :, 2]).min(axis=1) > 0]     # no loop round the mast
    with pytest.raises(ValueError, match="rim"):
        OS.join(tV, half, tuv, sV, sF, suv, layer)


# ---------------------------------------------------------------- a real terrain: pieces, cracks, sheets that overlap
def broken(gap=0.12, under=0.0, sector=(1.0, 2.2), crest=24.0):
    """The disc with a crest: beyond ``crest`` m in one sector the ground is a piece of its own, ``gap`` m from the rest all round and
    0.25 m lower; with ``under`` it reaches that many meters under the rest instead."""
    V, F, _ = disc(doubled=False, rings=48, n=360)
    F = F.astype(np.int64)
    az = np.arctan2(V[:, 0], -V[:, 2]) % (2 * np.pi)
    r = np.hypot(V[:, 0], V[:, 2])
    mid_az, mid_r = az[F].mean(axis=1), r[F].mean(axis=1)
    wrap = np.ptp(az[F], axis=1) > np.pi
    out = ~wrap & (mid_az > sector[0]) & (mid_az < sector[1]) & (mid_r > crest)
    ids = np.unique(F[out])
    P = V[ids].astype(np.float64)
    a, q = az[ids], r[ids]
    if under:                                                    # another row of triangles on its inner side
        q = np.where(q < crest + 0.9, q - under, q)
    else:
        q = np.where(q < crest + 0.9, q + gap, q)
        a = np.where(a < sector[0] + 0.02, a + gap / q, np.where(a > sector[1] - 0.02, a - gap / q, a))
    P[:, 0], P[:, 2], P[:, 1] = q * np.sin(a), -q * np.cos(a), P[:, 1] - 0.25
    new = np.full(len(V), -1, np.int64)
    new[ids] = len(V) + np.arange(len(ids))
    F[out] = new[F[out]]
    V = np.vstack([V, P.astype(np.float32)])
    return V, F.astype(np.uint32), np.zeros((len(V), 2), np.float32)


def _plan_m2(V, F):
    P = np.asarray(V, float)[np.asarray(F, np.int64)]
    a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    return float(0.5 * np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum())


def test_a_piece_behind_a_crack_is_part_of_the_terrain_and_the_crack_is_closed(station):
    _, _, _, sV, sF, suv, layer = station
    tV, tF, tuv = broken()
    rim, openings, rec = OS.rim_loop(tV, tF)
    assert rec["pieces"] == 2 and rec["pieces_beyond"] == 1 and openings == []
    assert abs(abs(OS.turns(tV[rim].astype(float))) - 1.0) < 1e-6
    assert abs(OS.plan_area(tV[rim].astype(float))) == pytest.approx(np.pi * 40.0 ** 2, rel=0.01)       # both pieces' ground
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    ck = OS.check(J["V"], J["F"], J["part"])
    assert ck["ok"] and ck["open_edges"] == 0 and ck["over_terrain_m2"] < 5.0, ck     # (the crack is a cell wide)
    fill = J["F"][J["part"] == 4]
    crack = 0.12 * (24.0 * 1.2 + 2 * 16.0)
    assert 0.5 * crack < _plan_m2(J["V"], fill) < 2.0 * crack    # the crack, and not the ground beside it
    np.testing.assert_array_equal(J["F"][:len(tF)], tF)


def test_no_third_sheet_is_sewn_where_two_pieces_overlap(station):
    _, _, _, sV, sF, suv, layer = station
    tV, tF, tuv = broken(under=2.0)
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    rr = J["record"]["rim"]
    assert rr["sheets_left_out"] >= 1 and rr["m2_left_out"] > 30.0          # 2 m under the crest over 28 m of it
    ck = OS.check(J["V"], J["F"], J["part"])
    assert ck["ok"], ck                                          # what is open lies over the terrain
    assert ck["over_terrain_m2"] < 10.0
    assert _plan_m2(J["V"], J["F"][J["part"] == 4]) < 10.0


def test_an_open_side_of_a_fill_away_from_the_terrain_is_a_gap(station):
    _, _, _, sV, sF, suv, layer = station
    tV, tF, tuv = disc(rings=48, n=360, doubled=False)
    P = tV[tF].mean(axis=1)
    r, az = np.hypot(P[:, 0], P[:, 2]), np.arctan2(P[:, 0], -P[:, 2])
    J = OS.join(tV, tF[~((np.abs(r - 36.0) < 1.5) & (np.abs(az - 1.0) < 0.05))], tuv, sV, sF, suv, layer)       # an opening of 3 x 3.6 m
    assert OS.check(J["V"], J["F"], J["part"])["ok"]
    X = J["V"][J["F"].astype(np.int64)].mean(axis=1)
    mid = np.array([36 * np.sin(1.0), X[J["part"] == 4][:, 1].mean(), -36 * np.cos(1.0)])
    k = int(np.where(J["part"] == 4, np.linalg.norm(X - mid, axis=1), np.inf).argmin())
    ck = OS.check(J["V"], np.delete(J["F"], k, axis=0), np.delete(J["part"], k))
    assert not ck["ok"] and ck["open_edges_outside_terrain"] > 0


def test_an_opening_far_out_is_closed_and_one_nearby_is_left(station):
    _, _, _, sV, sF, suv, layer = station
    tV, tF, tuv = disc(rings=48, n=360, doubled=False)
    P = tV[tF].mean(axis=1)
    r, az = np.hypot(P[:, 0], P[:, 2]), np.arctan2(P[:, 0], -P[:, 2])
    far, near = (np.abs(r - 36.0) < 1.5) & (np.abs(az - 1.0) < 0.05), (np.abs(r - 20.0) < 1.0) & (np.abs(az + 1.0) < 0.05)
    J = OS.join(tV, tF[~(far | near)], tuv, sV, sF, suv, layer)
    rr = J["record"]["rim"]
    assert rr["openings"] == 2 and rr["openings_closed"] == 1
    ck = OS.check(J["V"], J["F"], J["part"])
    assert ck["ok"] and ck["open_edges"] == rr["open_edges_inside"] > 0     # the one nearby, the terrain's own
    assert _plan_m2(J["V"], J["F"][J["part"] == 4]) == pytest.approx(_plan_m2(tV, tF[far]), rel=0.02)


def test_the_borders_of_a_mesh_are_closed_walks_that_use_every_open_side_once():
    rng = np.random.default_rng(3)
    V, F, _ = disc(rings=6, n=20, doubled=False)
    for k in range(20):
        W = F[rng.random(len(F)) > 0.35].astype(np.int64)
        if k % 2:                                                # a mended hole: a side with three triangles
            e = W[0]
            W = np.vstack([W, [[e[0], e[1], len(V)]]])
        walks = OS.border_walks(W)
        sides = [tuple(sorted((int(a), int(b)))) for c, _, _ in walks for a, b in zip(c, np.roll(c, -1))]
        u, cnt = np.unique(np.sort(OS._edges(W), axis=1), axis=0, return_counts=True)
        assert sorted(sides) == sorted(tuple(int(x) for x in q) for q in u[cnt % 2 == 1])


def test_two_loops_that_touch_at_a_vertex_are_walked_apart():
    # a square ring of 8 triangles whose hole touches its outside at vertex 0
    P = np.array([(0, 0), (4, 0), (4, 4), (0, 4), (2, 1), (2, 2), (1, 2)], float)
    F = np.array([(0, 1, 4), (1, 2, 4), (2, 5, 4), (2, 3, 5), (3, 6, 5), (3, 0, 6)])
    walks = sorted((len(c) for c, _, _ in OS.border_walks(F)))
    assert sum(walks) == 8 and len(P) == 7                       # outside 0 1 2 3, hole 0 4 5 6
    assert walks in ([4, 4], [8])                                # each vertex 0 passed once a side


def test_the_least_surface_closes_a_crack_whose_sides_cross():
    s = np.linspace(0, 30, 160)
    a = np.stack([s, 0.05 * np.sin(3 * s), 0.10 * np.sin(5 * s)], 1)
    b = np.stack([s, 0.05 * np.cos(2 * s) - 0.03, 0.08 * np.cos(4 * s)], 1)[::-1]
    P = np.vstack([a, b])
    T = OS.least_surface(P)
    assert len(T) == len(P) - 2
    u, cnt = np.unique(np.sort(OS._edges(T), axis=1), axis=0, return_counts=True)
    ring = {tuple(sorted((k, (k + 1) % len(P)))) for k in range(len(P))}
    assert {tuple(int(x) for x in q) for q in u[cnt == 1]} == ring and cnt.max() == 2
    L = np.linalg.norm(P[T] - np.roll(P[T], 1, axis=1), axis=2)
    assert L.max() < 1.0                                         # from side to side, never along the crack
    d = {(int(x), int(y)) for t in T for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert all((k, (k + 1) % len(P)) in d for k in range(len(P)))           # the way the loop goes


def test_the_least_surface_of_a_long_loop_is_cut_at_a_narrow_place():
    n = 3 * OS.LEAST_MOST
    s = np.linspace(0, 60, n // 2)
    P = np.vstack([np.stack([s, 0 * s, 0.2 + 0 * s], 1), np.stack([s, 0 * s, 0 * s], 1)[::-1]])
    T = OS.least_surface(P)
    assert len(T) == len(P) - 2
    A = P[T]
    assert 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1).sum() == pytest.approx(12.0, rel=1e-3)


def test_what_of_a_surface_lies_over_the_terrain_is_measured_in_square_meters():
    V, F, _ = disc(rings=48, n=360, doubled=False)
    top, low = OS.ground(V, F, 41.0)
    on = np.isfinite(top)
    assert on.sum() * OS.CELL_M ** 2 == pytest.approx(np.pi * 1600, rel=0.02) and (top[on] >= low[on]).all()
    Q = np.array([(30, 0, -10), (50, 0, -10), (50, 0, 10), (30, 0, 10)], float)
    X, f, w = OS.over(Q, np.array([(0, 1, 2), (0, 2, 3)]), on, 41.0)
    z = np.linspace(-10, 10, 2001)
    assert w.sum() == pytest.approx(float((np.sqrt(1600 - z ** 2) - 30).mean() * 20), rel=0.02)
    assert set(f) == {0, 1} and len(X) == len(w)


@pytest.mark.parametrize("step", [4.0, 0.5])
def test_wide_sewn_triangles_are_halved_without_a_vertex_on_a_neighbors_side(step):
    a = np.radians(np.arange(0, 360, step))
    n = len(a)
    V = np.vstack([np.stack([q * np.sin(a), y + 0 * a, -q * np.cos(a)], 1) for q, y in ((30, -2), (90, 6))]).astype(np.float32)
    S = np.array([t for k in range(n) for t in ((k, (k + 1) % n, n + k), ((k + 1) % n, n + (k + 1) % n, n + k))])       # 7.6 deg high

    def uv_of(X):
        return np.stack([X[:, 0] / np.linalg.norm(X, axis=1), X[:, 1] / np.linalg.norm(X, axis=1)], 1)
    V2, uv2, S2, of = OS.finer(V, uv_of(V), S, uv_of)
    np.testing.assert_array_equal(V2[:len(V)], V)
    np.testing.assert_allclose(uv2, uv_of(V2.astype(float)), atol=1e-5)     # every vertex has the place of its own direction
    area = lambda v, t: np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum()     # noqa: E731
    assert area(V2.astype(float), S2) == pytest.approx(area(V.astype(float), S), rel=1e-5)
    assert set(of) == set(range(len(S)))
    u, cnt = np.unique(np.sort(OS._edges(S2), axis=1), axis=0, return_counts=True)
    u0, cnt0 = np.unique(np.sort(OS._edges(S), axis=1), axis=0, return_counts=True)
    assert cnt.max() == 2
    assert {tuple(q) for q in u[cnt == 1]} == {tuple(q) for q in u0[cnt0 == 1]}    # the outer sides as they were
    P = V2[S2].astype(float)
    P /= np.linalg.norm(P, axis=2)[:, :, None]
    wide = np.degrees(np.arccos(np.clip((P * np.roll(P, -1, axis=1)).sum(axis=2), -1, 1))).max()
    assert wide <= (OS.WIDE_DEG + 1e-3 if step < 1 else 1.3 * step)          # beside outer sides of 4 deg about as wide as they ...
    assert len(S2) < 40 * len(S)                                 # ... and not halved for ever


def test_terrain_above_the_line_is_left_out_but_not_where_no_frame_saw():
    V, F, _ = disc(rings=48, n=360, doubled=False)
    V = V.copy()
    r, az = np.hypot(V[:, 0], V[:, 2]), np.degrees(np.arctan2(V[:, 0], -V[:, 2])) % 360
    up = (r > 25) & (((az > 40) & (az < 60)) | ((az > 200) & (az < 220)))   # two sheets that stand up into the sky
    V[up, 1] += (r[up] - 25) * 0.5
    sk = [0.2] * 360
    keep = OS.land_faces(V, F, sk, 1.0)
    d = OS.skyline_height(V, sk, 1.0)[F.astype(np.int64)]
    assert (~keep).sum() > 100 and (d[~keep] > 0).all() and (d[keep].min(axis=1) <= OS.SKYLINE_TOL_DEG).all()
    line = OS.over_unseen(V, F, sk, 1.0, range(198, 223))
    assert line[:198] == sk[:198] and max(line[200:219]) > 5.0
    keep2 = OS.land_faces(V, F, line, 1.0)
    a = az[F.astype(np.int64)].mean(axis=1)
    assert keep2[(a > 199) & (a < 221)].all() and not keep2[(a > 42) & (a < 58)].all()


def _far(patches=(), H=720, W=1440):
    """A center depth: from the rim the land falls away to 200 m and goes on to 2.5 km at the horizon, sky above; ``patches``: (azimuths from,
    to, elevations from, to in rad, distance) stand in front of it."""
    from rover_photogrammetry.ibr.shell import build_shell
    el = np.radians(90.0 - (np.arange(H) + 0.5) / H * 180.0)[:, None] * np.ones((1, W))
    az = np.ones((H, 1)) * (np.arange(W) + 0.5) / W * 2 * np.pi
    low = np.radians(-2.9)
    rng = np.where(el < low, 2.0 / np.maximum(np.sin(-el), 1e-6), np.where(el < 0, 200.0 * (2500.0 / 200.0) ** ((el - low) / -low), np.inf))
    for a0, a1, e0, e1, d in patches:
        rng = np.where((az > a0) & (az < a1) & (el > e0) & (el < e1), d / np.cos(el), rng)
    sh = build_shell(rng.astype(np.float32))
    return sh["V"], sh["F"], np.zeros((len(sh["V"]), 2), np.float32), sh["layer"]


def test_ground_with_a_step_all_round_it_is_kept_and_sewn_in():
    tV, tF, tuv = disc(rings=48, n=360, doubled=False)
    d = np.radians
    one, two = (d(40), d(70), d(-2.95), d(-1.2), 46.0), (d(200), d(215), d(-2.95), d(-0.6), 60.0)      # from the rim up, before land 200 m off
    sV, sF, suv, layer = _far([one, two])
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    far = J["record"]["far"]
    assert far["pieces"] == 3 and far["islands"] == 2 and far["islands_outside"] == 0 and far["rings_left_out"] == []
    ck = OS.check(J["V"], J["F"], J["part"])
    assert ck["ok"] and ck["open_edges"] == 0, ck
    P = J["V"][J["F"].astype(np.int64)[J["part"] == 2]].astype(float).mean(axis=1)
    r = np.hypot(P[:, 0], P[:, 2])
    assert ((r > 44) & (r < 48)).sum() > 50 and ((r > 58) & (r < 62)).sum() > 10
    # from the mast every direction meets a surface, and in those of the two pieces that surface is the piece
    X = J["V"][J["F"].astype(np.int64)].astype(float)
    for (a0, a1, e0, e1, far_m), n_in in ((one, 6), (two, 3)):
        for a in np.linspace(a0 + 0.03, a1 - 0.03, n_in):
            e = 0.5 * (max(e0, d(-2.4)) + e1)
            o = np.array([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)])
            u, v = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
            h = np.cross(o, v)
            q = (u * h).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = -X[:, 0]
                b = (s * h).sum(axis=1) / q
                c = (np.cross(s, u) * o).sum(axis=1) / q
                t = (np.cross(s, u) * v).sum(axis=1) / q
                hit = (np.abs(q) > 1e-12) & (b >= -1e-9) & (c >= -1e-9) & (b + c <= 1 + 1e-9) & (t > 0)
            assert hit.any() and t[hit].min() == pytest.approx(far_m / np.cos(e), rel=0.02)


def _skyline(step=0.5):
    """A skyline table over the test station: 0.4 deg, 4.3 deg over the ridge's azimuths, with a gap."""
    mid = np.radians((np.arange(int(360 / step)) + 0.5) * step)
    sk = np.where((mid > 1.0) & (mid < 3.0), 4.3, 0.4).tolist()
    sk[5] = None
    return sk, step


def test_the_cut_leaves_no_triangle_across_the_skyline_and_opens_no_edge(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    sk, step = _skyline()
    before = OS.skyline_check(J["V"], J["F"], J["part"], np.zeros(len(J["F"]), bool), sk, step)
    assert before["across_skyline"] > 0 and not before["ok"]    # the fault is there before the cut
    C = OS.cut_at_skyline(J["V"], J["F"], J["uv"], J["part"], sk, step)
    after = OS.skyline_check(C["V"], C["F"], C["part"], C["sky"], sk, step)
    assert after == dict(after, across_skyline=0, land_above_skyline=0, sky_below_skyline=0, ok=True)
    assert C["record"]["triangles_split"] > 0 and C["sky"].any() and not C["sky"][C["part"] == 0].any()
    ck = OS.check(C["V"], C["F"], C["part"])
    assert ck["ok"] and ck["open_edges"] == 0                    # a split edge is split for both its triangles
    np.testing.assert_array_equal(C["V"][:len(tV)], tV)          # the terrain is not touched
    np.testing.assert_array_equal(C["F"][C["part"] == 0], tF)
    d = OS.skyline_height(C["V"][len(J["V"]):], sk, step)
    assert np.abs(d).max() < OS.SKYLINE_TOL_DEG                  # the new vertices are on the line


def test_the_skyline_guards_find_a_wrong_class_and_a_crossing(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    sk, step = _skyline()
    C = OS.cut_at_skyline(J["V"], J["F"], J["uv"], J["part"], sk, step)
    sky = C["sky"].copy()
    k = int(np.flatnonzero(sky)[0])
    sky[k] = False                                               # a sky triangle counted as land
    assert OS.skyline_check(C["V"], C["F"], C["part"], sky, sk, step)["land_above_skyline"] == 1
    low = [None if v is None else v - 3.0 for v in sk]           # another line: the cut no longer follows it
    r = OS.skyline_check(C["V"], C["F"], C["part"], C["sky"], low, step)
    assert not r["ok"] and r["across_skyline"] > 0


def test_a_skyline_under_the_terrain_does_not_split_the_rim(station):
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    C = OS.cut_at_skyline(J["V"], J["F"], J["uv"], J["part"], [-20.0] * 720, 0.5)
    assert C["record"]["terrain_vertices_above_the_skyline"] > 0
    assert OS.check(C["V"], C["F"], C["part"])["ok"]             # no vertex in the middle of a rim edge


def test_where_the_terrain_stands_above_the_line_the_sky_begins_at_it(station):
    """1.2.1.dev14 (Sol0477, Sol1883): the line runs through the terrain's rim.  A rim vertex above it counted as below, so an edge from
    it up into the sky was split at a place it does not have, and land was drawn to the edge's upper end."""
    tV, tF, tuv, sV, sF, suv, layer = station
    J = OS.join(tV, tF, tuv, sV, sF, suv, layer)
    sk = [-2.9] * 360                                            # the rim lies at -2.86 deg, its waves reach 0.4 deg to both sides
    C = OS.cut_at_skyline(J["V"], J["F"], J["uv"], J["part"], sk, 1.0)
    assert C["record"]["terrain_vertices_above_the_skyline"] > 20 and C["record"]["triangles_split"] > 0
    r = OS.skyline_check(C["V"], C["F"], C["part"], C["sky"], sk, 1.0)
    assert r == dict(r, across_skyline=0, land_above_skyline=0, sky_below_skyline=0, ok=True)
    assert np.abs(OS.skyline_height(C["V"][len(J["V"]):], sk, 1.0)).max() < OS.SKYLINE_TOL_DEG
    ck = OS.check(C["V"], C["F"], C["part"])
    assert ck["ok"] and ck["open_edges"] == 0
    np.testing.assert_array_equal(C["V"][:len(tV)], tV)


def test_far_part_cuts_at_the_stations_skyline_and_says_so(station, tmp_path):
    from rover_photogrammetry.ibr import shell
    tV, tF, tuv, sV, sF, suv, layer = station
    f = tmp_path / "s.npz"
    np.savez(f, V=sV, F=sF, uv=suv, layer=layer)
    sk, step = _skyline()
    (tmp_path / "S_station_scape_skyline.json").write_text(json.dumps({"skyline_deg": sk, "step_deg": step}), encoding="utf-8")
    assert shell.skyline_of(tmp_path, "S_") == (sk, step)       # the prefix as the model's files carry it
    assert shell.skyline_of(tmp_path, "T_") is None
    with np.load(f) as zs:
        with_line = shell.far_part(tV, tF, tuv, zs, (sk, step))
        without = shell.far_part(tV, tF, tuv, zs)
    assert with_line["record"]["skyline"]["cut"] and with_line["record"]["skyline"]["check"]["ok"]
    assert with_line["record"]["check"]["ok"]
    assert without["record"]["skyline"] == {"cut": False, "why": "the station has no skyline table"}


def test_only_the_stations_line_takes_anything_from_the_terrain(tmp_path):
    from rover_photogrammetry.ibr import shell
    V, F, _ = disc(rings=48, n=360, doubled=False)
    V = V.copy()
    r = np.hypot(V[:, 0], V[:, 2])
    V[r > 25, 1] += (r[r > 25] - 25) * 0.3
    f = tmp_path / "S_station_scape_skyline.json"
    assert shell.land_only(tmp_path, "S_", V, F)[1:] == (None, 0)
    f.write_text(json.dumps({"skyline_deg": [0.0] * 360, "step_deg": 1.0}), encoding="utf-8")
    same, line, n = shell.land_only(tmp_path, "S_", V, F)       # a table of the old rules
    assert n == 0 and len(same) == len(F) and line == ([0.0] * 360, 1.0)
    f.write_text(json.dumps({"skyline_deg": [0.0] * 360, "step_deg": 1.0, "by": "the station's line", "unseen_bins": [5]}), encoding="utf-8")
    less, line, n = shell.land_only(tmp_path, "S_", V, F)
    assert n > 1000 and len(less) == len(F) - n and line[0][5] > 1.0 and line[0][6] == 0.0


def test_zip_loops_uses_every_edge_of_both_loops_once():
    def ring(n, r, y, phase=0.0, back=False):
        a = phase + np.arange(n) * 2 * np.pi / n
        P = np.stack([r * np.sin(a), np.full(n, y), -r * np.cos(a)], 1)
        return P[::-1] if back else P
    A, B = ring(37, 40.0, -2.0), ring(23, 55.0, -1.0, 0.3, back=True)
    T = OS.zip_loops(np.arange(37), 100 + np.arange(23), A, B)
    assert len(T) == 37 + 23
    und = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    assert int((cnt == 1).sum()) == 37 + 23                      # the two loops' own edges
    assert int((cnt > 2).sum()) == 0


def test_triangles_that_touch_at_a_vertex_are_two_pieces():
    assert OS.pieces(np.array([(0, 1, 2), (2, 1, 3), (3, 4, 5), (5, 4, 6)])).tolist() == [0, 0, 1, 1]
    assert len(OS.pieces(np.zeros((0, 3), int))) == 0


def test_fill_loop_closes_a_concave_polygon_without_new_vertices():
    P = np.array([(0, 0), (4, 0), (4, 3), (2, 1), (0, 3)], float)
    T = OS.fill_loop(P)
    assert len(T) == 3 and T.max() < len(P)
    area = sum(0.5 * abs((P[b, 0] - P[a, 0]) * (P[c, 1] - P[a, 1]) - (P[b, 1] - P[a, 1]) * (P[c, 0] - P[a, 0])) for a, b, c in T)
    assert area == pytest.approx(8.0)


def test_the_new_file_is_not_in_the_station_code_key():
    from rover_photogrammetry.ibr import single_sites as SS
    assert "one_surface.py" in SS.NOT_IN_CODE_KEY                # or every station's mesh and panorama would be made again


def test_the_page_draws_a_one_surface_far_part_with_the_depth_test():
    page = (ROOT / "src" / "rover_photogrammetry" / "viewer" / "index.html").read_text(encoding="utf-8")
    assert page.count("depthTest: !(horizon && !rs.one_surface), depthWrite: !(horizon && !rs.one_surface)") == 3
    assert "depthTest: !horizon" not in page
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    m = re.search(r'<script type="module">(.*?)</script>', page, re.S)
    assert m
    r = subprocess.run([node, "--input-type=module", "--check"], input=m.group(1), capture_output=True, text=True,
                       encoding="utf-8")                              # Windows would write it as cp1252, which has no arrow
    assert r.returncode == 0, r.stderr[-600:]


def test_the_published_record_takes_the_fade_off_a_one_surface_model(tmp_path):
    from rover_photogrammetry.ibr import web
    d, w = tmp_path / "st", tmp_path / "web"
    d.mkdir()
    (w / "panos").mkdir(parents=True)
    (d / "S_station_scape.glb").write_bytes(b"glTF")
    rec = {"triangles": 10, "fade_m": None, "one_surface": {"check": {"ok": True}}}
    (d / "S_station_scape.json").write_text(json.dumps(rec), encoding="utf-8")
    out = web.station_scape(d, w)
    assert out["one_surface"] is True and out["fade_m"] is None
    rec["one_surface"] = {"error": "not joined"}
    (d / "S_station_scape.json").write_text(json.dumps(rec), encoding="utf-8")
    out = web.station_scape(d, w)
    assert "one_surface" not in out and out["fade_m"] == [8.0, 10.0]
