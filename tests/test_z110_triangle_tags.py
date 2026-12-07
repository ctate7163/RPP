"""z110: triangle tags (measured / interpolated / invented) and the frozen-case hole metric, on a synthetic sheet."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "dev" / "triangle_tags"))
sys.path.insert(0, str(ROOT / "scripts" / "dev" / "crop_loop"))
import triangle_tags as TT  # noqa: E402
import crop_loop as cl  # noqa: E402


def _sheet(n=41, half=10.0, y=-2.0):
    xs = np.linspace(-half, half, n)
    X, Z = np.meshgrid(xs, xs)
    V = np.c_[X.ravel(), np.full(X.size, y), Z.ravel()]
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [(a, c, b), (b, c, d)]
    return V, np.array(F)


def test_tags_by_distance_to_the_points():
    V, F = _sheet()
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-10, 0, 400000), np.full(400000, -2.0), rng.uniform(-10, 10, 400000)]   # west half measured
    t = TT.tags_for(V, F, pts)
    c = V[F].mean(1)
    assert np.all(t["tag"][c[:, 0] < -0.5] == 0)
    assert np.all(t["tag"][c[:, 0] > 2.0] == 2)
    assert set(np.unique(t["tag"][(c[:, 0] > 0) & (c[:, 0] < 0.3)])) <= {0, 1}
    rep = TT.report(t)
    assert abs(sum(rep["all"].values()) - 1) < 1e-3 and rep["all"]["invented"] > 0.4


def test_scape_frame_east_up_south():
    mr = {"pivot_block_m": [1, 2, 3], "station": {"east_block": [1, 0, 0], "north_block": [0, 1, 0], "up_block": [0, 0, 1]}}
    p = TT.scape_frame(np.array([[2.0, 5.0, 1.0]]), mr)
    assert np.allclose(p, [[1.0, -2.0, -3.0]])


def test_hole_pixels_sees_a_hole_and_none_without():
    V, F = _sheet(n=21)
    c = V[F].mean(1)
    keep = ~((np.abs(c[:, 0] - 3) < 1) & (np.abs(c[:, 2]) < 1))
    tex = np.full((64, 64, 3), 128, np.uint8)
    uv = np.full((len(V), 2), 0.5)
    base = {"uv": uv, "tex": tex, "size": 64, "disc_radius_uv": 0.47, "record": {}, "label": "t", "shell": None}
    full = dict(base, V=V, F=F, in_disc=np.ones(len(F), bool))
    holed = dict(base, V=V, F=F[keep], in_disc=np.ones(int(keep.sum()), bool))
    eyes = ((0, 0, 0),)
    assert cl.hole_pixels(full, eyes=eyes, el=(-60, -12))["deg2_max"] == 0
    assert cl.hole_pixels(holed, eyes=eyes, el=(-60, -12))["deg2_max"] > 10
    loops = cl.boundary_loops(V, F[keep])
    assert len(loops) == 2
