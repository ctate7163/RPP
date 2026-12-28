"""1.1.2 z84: unsupported walls let down (station_mesh), steep slivers judged by samples (mesh), the viewer's hidden
list and the disc drawn with the station bar's name (web)."""
import json
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry.ibr import mesh as M
from rover_photogrammetry.ibr import station_mesh as SM
from rover_photogrammetry.ibr import web as W


def _grid(n=41, step=0.05):
    x = (np.arange(n) - n // 2) * step
    X, Y = np.meshgrid(x, x)
    V = np.stack([X.ravel() + 3.0, Y.ravel(), np.zeros(X.size)], 1)       # 3 m east of a pivot at the origin, z up
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    F = np.vstack([np.stack([a.ravel(), b.ravel(), c.ravel()], 1), np.stack([a.ravel(), c.ravel(), d.ravel()], 1)])
    return V, F, idx


def test_wall_without_points_is_let_down():
    V, F, idx = _grid()
    V[idx[18:23, 18:23].ravel(), 2] = 0.6                  # a 0.6 m post no point carries
    pts = np.array([v for i, v in enumerate(V) if i not in set(idx[16:25, 16:25].ravel())])   # the ground round it only
    pts[:, 2] = 0.0
    V2, rec = SM.relax_unsupported_walls(V, F, pts, [0, 0, 0], [0, 0, 1])
    assert rec["walls_before"] > 0
    assert rec["walls_after"] < rec["walls_before"] / 4
    assert V2[:, 2].max() < 0.2
    keep = np.ones(len(V), bool)
    keep[idx[16:25, 16:25].ravel()] = False
    assert np.allclose(V2[keep], V[keep])                  # the points' ground does not move


def test_wall_the_points_measure_stays():
    V, F, idx = _grid()
    V[idx[18:23, 18:23].ravel(), 2] = 0.6
    # points over the whole surface, the post's sides included (a seen rock face)
    w = np.random.default_rng(5).dirichlet([1, 1, 1], 200)
    pts = np.einsum("sk,tkd->tsd", w, V[F]).reshape(-1, 3)
    V2, rec = SM.relax_unsupported_walls(V, F, pts, [0, 0, 0], [0, 0, 1])
    assert rec["walls_before"] == 0 and np.allclose(V2, V)


def test_wall_guard_off_without_support():
    V, F, _ = _grid()
    V2, rec = SM.relax_unsupported_walls(V, F, None, [0, 0, 0], [0, 0, 1])
    assert rec == {"on": False} and V2 is V


def test_support_share_counts_samples_on_the_triangle():
    from scipy.spatial import cKDTree
    V = np.array([[3.0, 0, 0], [3.0, 0.02, 0.6], [3.02, 0, 0.6]])   # a 0.6 m sliver, standing
    F = np.array([[0, 1, 2]])
    only_foot = cKDTree(np.array([[3.0, 0.0, 0.0]]))
    assert M.support_share(V, F, only_foot, [0, 0, 0])[0] < M.SLIVER_SUPPORT_SHARE
    along = cKDTree(np.array([[3.0, 0.01, z] for z in np.linspace(0, 0.6, 40)]))
    assert M.support_share(V, F, along, [0, 0, 0])[0] >= M.SLIVER_SUPPORT_SHARE


def test_clean_arrays_drops_the_sliver_on_one_point():
    V, F, idx = _grid(21)
    pts = V.copy()
    k = len(V)
    # a needle on two ground points, facing the mast (not a rubber sheet): its centroid is 0.3 m up and its longest
    # edge 0.9 m, so the old centroid rule (distance less half the longest edge) let it through
    V = np.vstack([V, [[3.0, 0.025, 0.9]]])
    F = np.vstack([F, [[idx[10, 10], idx[11, 10], k]]])
    _, F2, rep = M.clean_arrays(V, F, [0, 0, 2.0], points=pts, radius_m=50.0, up=[0, 0, 1], component_fraction=0.0)
    sup = next(s for s in rep["steps"] if s["step"] == "support")
    assert sup["steep_long_unsupported"] == 1
    assert len(F2) == len(F) - 1


def test_hidden_labels_and_disc_site(tmp_path):
    (tmp_path / W.HIDDEN_FILE).write_text(json.dumps({"hidden": ["Sol1412_Z34", "Sol1618_Z34"]}))
    assert W.hidden_labels(tmp_path) == ["Sol1412_Z34", "Sol1618_Z34"]
    assert W.hidden_labels(tmp_path / "none") == []
    assert W.disc_site(["Mars 2020 Perseverance Rover", "Sol 1412 - Witch Hazel Hill", "x"]) == "Witch Hazel Hill"
    assert W.disc_site(["Sols 181-182 - Rochette"]) == "Rochette"
    assert W.disc_site(["nothing here"]) is None


def test_disc_drawn_again_with_the_bar_name(tmp_path):
    from rover_photogrammetry.ibr import nadir
    st = tmp_path / "Sol1412_Z34"
    st.mkdir()
    lines = ["Mars 2020 Perseverance Rover", "Sol 1412 - Witch Hazel Hill", "Image credit: NASA/JPL-Caltech/MSSS/ASU", "made by C. Tate"]
    mark = nadir.make_mark(1024, 512, lines, 20.0)
    nadir.write_texture(mark, st / "Sol1412_Z34_nadir_mark.png", size=256)
    rec = {"azimuth_of_column_0_deg": 0.0, "nadir_mark": {"lines": lines, "texture": "Sol1412_Z34_nadir_mark.png", "radius_deg": 20.0,
           "radius_m": 0.7, "depth_below_pivot_m": 1.9, "text_centre_azimuth_deg": 135.0}}
    (st / "ods.json").write_text(json.dumps(rec))
    web = tmp_path / "web"
    (web / "panos").mkdir(parents=True)
    gm = W.ground_mark(st, web, None, name="South Arm")
    assert gm["file"] == "panos/Sol1412_Z34_nadir_mark_south_arm.png" and (web / gm["file"]).is_file()
    assert W.ground_mark(st, web, None, name="Witch Hazel Hill")["file"] == "panos/Sol1412_Z34_nadir_mark.png"
    assert W.ground_mark(st, web, None)["file"] == "panos/Sol1412_Z34_nadir_mark.png"
