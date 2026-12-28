"""1.1.0: the full 3D model's normal map baked from the measured surface (rover_photogrammetry.ibr.normal_bake)."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from rover_photogrammetry.ibr import normal_bake as nb


def _disc_grid(R=20.0, n=60, z=lambda x, y: 0.0 * x):
    """A square grid in the viewer frame (x east, y up, z south), the ground 2 m under the pivot, with texture
    coordinates of an azimuthal map (straight down at the center, north up, east right) on 0.4 of the radius."""
    xs = np.linspace(-R, R, n)
    X, Z = np.meshgrid(xs, xs)
    Y = -2.0 + z(X, -Z)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            F += [[a, a + n, a + 1], [a + 1, a + n, a + n + 1]]
    F = np.array(F)
    d = V / np.linalg.norm(V, axis=1, keepdims=True)
    th = np.arccos(np.clip(-d[:, 1], -1, 1))
    ph = np.arctan2(d[:, 0], -d[:, 2])
    rho = 0.4 * th / (np.pi / 2)
    uv = np.stack([0.5 + rho * np.sin(ph), 0.5 - rho * np.cos(ph)], 1)
    return V, F, uv


def test_uv_raster_covers_the_layout():
    V, F, uv = _disc_grid()
    tri, bary = nb.uv_raster(uv, F, 128)
    assert (tri >= 0).sum() > 0.3 * 128 * 128
    assert tri[64, 64] >= 0 and tri[0, 0] == -1
    assert np.all(bary[tri >= 0] >= -1e-4)


def test_flat_ground_points_up_and_sky_points_back_down():
    V, F, uv = _disc_grid()
    res = nb.bake(V, F, uv, 128)
    rgb = res["rgb"].astype(float) / 127.5 - 1
    up = rgb[64, 64]
    assert up[2] > 0.99 and abs(up[0]) < 0.02 and abs(up[1]) < 0.02          # level ground: [0, 0, 1]
    assert res["kind"][64, 64] == 2
    # a sky texel near the rim, due north of the center: the dome's inward normal points down and south
    r = 64 - int(0.47 * 128)
    assert res["kind"][r, 64] == 3
    n = rgb[r, 64]
    assert n[2] < -0.5 and n[1] < 0.05


def test_measured_relief_comes_through():
    """A ridge in the measured surface the simplified sheet does not have: its slopes show in the normal map."""
    V, F, uv = _disc_grid(n=30)
    bump = lambda x, n: 0.3 * np.sin(x / 1.5)               # ripples along east, 0.3 m
    Vh, Fh, _ = _disc_grid(n=240, z=bump)
    res = nb.bake(V, F, uv, 160, hi=(Vh, Fh), max_offset_m=0.5)
    rgb = res["rgb"].astype(float) / 127.5 - 1
    meas = res["kind"] == 1
    assert res["record"]["measured_share"] > 0.9
    east = rgb[..., 0][meas]
    assert east.max() > 0.12 and east.min() < -0.12       # tilted both ways - the flat sheet alone would give 0
    assert np.allclose(np.linalg.norm(rgb[meas], axis=1), 1, atol=0.03)


def test_far_measured_surface_is_ignored():
    V, F, uv = _disc_grid(n=30)
    Vh, Fh, _ = _disc_grid(n=60, z=lambda x, n: 0 * x + 5.0)      # 5 m above the sheet: not the texel's surface
    res = nb.bake(V, F, uv, 96, hi=(Vh, Fh))
    assert res["record"]["measured_texels"] == 0
    assert (res["kind"] == 2).sum() == res["record"]["covered_texels"]
