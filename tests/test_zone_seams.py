"""1.1.4: the block mesh's zone circles (rover_photogrammetry.ibr.mesh.MESH_ZONES) stitched in the direct surface
(rover_photogrammetry.ibr.station_mesh.stitch_zone_seams)."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as sm


def _sheet(r0, r1, z, step=0.05, n_az=None):
    """A polar grid sheet between radii r0 and r1 at height z (+z up), triangles facing up."""
    rs = np.arange(r0, r1 + 1e-9, step)
    n_az = n_az or int(2 * np.pi * r1 / step)
    th = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    R, T = np.meshgrid(rs, th, indexing="ij")
    V = np.stack([R * np.cos(T), R * np.sin(T), np.full_like(R, z)], -1).reshape(-1, 3)
    idx = np.arange(len(rs) * n_az).reshape(len(rs), n_az)
    a, b = idx[:-1], np.roll(idx[:-1], -1, axis=1)
    c, d = idx[1:], np.roll(idx[1:], -1, axis=1)
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    F[n[:, 2] < 0] = F[n[:, 2] < 0][:, [0, 2, 1]]
    return V, F


def _join(*parts):
    Vs, Fs, base = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def _cover_counts(V, F, r0, r1, step=0.02, top=-0.05):
    """How many top-layer triangles (all corners above ``top``) cover each point of a grid on the annulus r0..r1."""
    g = np.arange(-r1, r1 + 1e-9, step) + 0.00377              # off the vertices and edges of the polar grids
    X, Y = np.meshgrid(g, g)
    r = np.hypot(X, Y)
    pts = np.stack([X[(r > r0) & (r < r1)], Y[(r > r0) & (r < r1)]], 1)
    cnt = np.zeros(len(pts), np.int64)
    T = V[F[(V[F][..., 2] > top).all(axis=1)]]
    rc = np.hypot(T[..., 0], T[..., 1])
    T = T[(rc.max(axis=1) > r0 - 0.1) & (rc.min(axis=1) < r1 + 0.1)]
    order = np.argsort(pts[:, 0])
    xs = pts[order, 0]
    for t in T:
        lo, hi = np.searchsorted(xs, [t[:, 0].min() - 1e-9, t[:, 0].max() + 1e-9])
        idx = order[lo:hi]
        p = pts[idx]
        p = p[(p[:, 1] >= t[:, 1].min() - 1e-9) & (p[:, 1] <= t[:, 1].max() + 1e-9)]
        if not len(p):
            continue
        idx = idx[(pts[idx, 1] >= t[:, 1].min() - 1e-9) & (pts[idx, 1] <= t[:, 1].max() + 1e-9)]
        a, b, c = t[0, :2], t[1, :2], t[2, :2]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-14:
            continue
        l1 = ((b[1] - c[1]) * (p[:, 0] - c[0]) + (c[0] - b[0]) * (p[:, 1] - c[1])) / d
        l2 = ((c[1] - a[1]) * (p[:, 0] - c[0]) + (a[0] - c[0]) * (p[:, 1] - c[1])) / d
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (1 - l1 - l2 >= -1e-9)
        cnt[idx[inside]] += 1
    return cnt


def test_two_overlapping_zones_with_an_underside_are_zipped_on_the_top():
    inner = _sheet(2.0, 4.3, 0.00)
    outer = _sheet(3.7, 6.0, 0.02, step=0.06)                    # the next zone: coarser, 2 cm off, 0.3 m of overlap
    under = _sheet(2.0, 6.0, -0.20, step=0.08)                   # the Poisson underside
    V, F = _join(inner, outer, under)
    P, up = np.zeros(3), np.array([0.0, 0.0, 1.0])
    assert _cover_counts(V, F, 3.6, 4.4).max() == 2                 # the two zones overlap ...
    V2, F2, rec = sm.stitch_zone_seams(V, F, P, up, [4.0])
    c = _cover_counts(V2, F2, 3.5, 4.5)
    assert (c == 1).mean() > 0.995, np.bincount(c)                  # ... after: one top sheet, no gap, no overlap
    assert np.allclose(V2[:len(V)], V)                              # no vertex moved; the new ones lie on the two cuts
    r_new = np.hypot(V2[len(V):, 0], V2[len(V):, 1])
    assert np.all((np.abs(r_new - (4.0 - sm.ZONE_SEAM_HALF_M)) < 2e-3) | (np.abs(r_new - (4.0 + sm.ZONE_SEAM_HALF_M)) < 2e-3))
    s = rec["seams"][0]
    assert abs(s["inner_rim_joined_m"] - 2 * np.pi * (4.0 - sm.ZONE_SEAM_HALF_M)) < 1.0
    T = F2[-s["triangles"]:]
    n = np.cross(V2[T[:, 1]] - V2[T[:, 0]], V2[T[:, 2]] - V2[T[:, 0]])
    assert (n[:, 2] > 0).all()                                  # the strip faces up
    assert V2[T][..., 2].min() > -0.01                          # ... and joins the tops, not the underside


def test_a_real_hole_at_the_circle_and_a_step_stay_open():
    inner = _sheet(2.0, 4.3, 0.0)
    outer = _sheet(3.7, 6.0, 0.0, step=0.06)
    V, F = _join(inner, outer)
    th = np.arctan2(V[:, 1], V[:, 0])
    gap = (np.abs(th) < 0.3)[F].any(axis=1) & (np.hypot(V[F, 0], V[F, 1]).min(axis=1) > 3.9)   # the outer zone missing there
    V, F = V, F[~gap]
    V2, F2, rec = sm.stitch_zone_seams(V, F, np.zeros(3), np.array([0.0, 0.0, 1.0]), [4.0])
    T = F2[-rec["seams"][0]["triangles"]:]
    tc = np.arctan2(V2[T].mean(axis=1)[:, 1], V2[T].mean(axis=1)[:, 0])
    assert not (np.abs(tc) < 0.25).any()                        # nothing bridges the real hole
    # a cliff: the outer zone 1 m higher - not zipped (it would be a wall)
    V, F = _join(_sheet(2.0, 4.3, 0.0), _sheet(3.7, 6.0, 1.0, step=0.06))
    V2, F2, rec = sm.stitch_zone_seams(V, F, np.zeros(3), np.array([0.0, 0.0, 1.0]), [4.0])
    assert rec["seams"][0]["triangles"] == 0


def test_the_direct_surface_records_the_seams(monkeypatch):
    import pytest
    pytest.importorskip("open3d")
    monkeypatch.setattr(sm, "STITCH_ZONE_SEAMS", True)          # off by default since 12 Dec (opened rings on rough ground)
    V, F = _join(_sheet(0.5, 4.3, 0.0, step=0.1), _sheet(3.7, 13.0, 0.02, step=0.2), _sheet(11.7, 20.0, 0.05, step=0.3))
    V1, F1, rec = sm.direct_surface(V, F, np.array([0.0, 0.0, 1.5]), np.array([0.0, 0.0, 1.0]), 20.0, 20000)
    assert [s["radius_m"] for s in rec["zone_seams"]["seams"]] == [4.0, 12.0]
    assert all(s["triangles"] > 0 for s in rec["zone_seams"]["seams"])
