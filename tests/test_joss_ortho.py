"""1.1.5.dev32: the orthographic view of the JOSS figure 3 (Christian, 21 Dec 2026) and the RPV mesh transform."""
import json

import numpy as np

from rpp_studies.paper import joss_figures as J


def test_ortho_project_and_rays_agree_and_keep_one_scale():
    V = J.View((0.0, -40.0, 10.0), (0.0, 1.0, -0.3), (0, 0, 1), 3000.0, 400, 200, ortho=0.01)
    R, cosf = V.rays()
    assert np.allclose(cosf, 1.0)
    D = R[..., 3:]
    assert np.allclose(D, V.fwd, atol=1e-6)                      # parallel rays
    P = R[37, 211, :3] + 5.0 * R[37, 211, 3:]                     # a point on the ray of pixel (211, 37)
    u, v, z = V.project(P[None])
    assert abs(u[0] - 211.5) < 1e-3 and abs(v[0] - 37.5) < 1e-3
    # one meter across the view is the same number of pixels near and far
    for d in (5.0, 50.0):
        a = V.eye + d * V.fwd
        u1, _, _ = V.project(np.array([a, a + V.right]))
        assert abs((u1[1] - u1[0]) - 100.0) < 1e-6
    k2 = V.scaled(2)
    assert abs(k2.ortho - 0.005) < 1e-12


def test_ortho_view_meets_the_ground_where_asked():
    c0 = np.array([0.0, 0.0, 0.0])
    P = J.View(c0 + np.array([0.0, -60.0, 22.0]), (0.0, 66.0, -21.0), (0, 0, 1), 4000.0, 4000, 1430)
    cfg = dict(ortho_pitch_up_deg=3.0, ortho_top_m=46.0)
    O = J.ortho_view(P, c0, -2.0, cfg)
    assert O.ortho is not None and O.ortho > 0
    pitch_p = np.degrees(np.arcsin(-P.fwd[2])); pitch_o = np.degrees(np.arcsin(-O.fwd[2]))
    assert abs((pitch_p - pitch_o) - 3.0) < 1e-6
    top = O.eye + O.up * (O.H / 2) * O.ortho
    g = top + O.fwd * ((-2.0 - top[2]) / O.fwd[2])
    assert abs(np.hypot(g[0], g[1]) - 46.0) < 0.05


def test_rpv_mesh_is_moved_into_the_figure_block(tmp_path):
    from rpp.ibr.mesh import write_mesh
    rpv, base = tmp_path / "rpv", tmp_path / "blocks"
    (rpv / "Sol0461").mkdir(parents=True); (base / "single_sites" / "Sol0461").mkdir(parents=True)
    th = np.radians(30.0)
    Ra = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    pa, pb = np.array([10.0, 3.0, 8.0]), np.array([-2.0, 1.0, 0.5])
    V_enu = np.array([[0, 0, -2.0], [1, 0, -2.0], [0, 1, -2.0]])
    write_mesh(rpv / "Sol0461" / "mesh.ply", V_enu @ Ra.T + pa, np.array([[0, 1, 2]]))
    (rpv / "Sol0461" / "station.json").write_text(json.dumps({"R_block_from_enu": Ra.tolist(), "pivot_block_m": pa.tolist()}))
    (base / "single_sites" / "Sol0461" / "station.json").write_text(json.dumps({"R_block_from_enu": np.eye(3).tolist(),
                                                                               "pivot_block_m": pb.tolist()}))
    got = J._rpv_station_mesh(rpv, ("single_sites/Sol0461",), base, pb, 50.0)
    assert got is not None
    (V, F), info = got
    assert np.allclose(V, V_enu + pb, atol=1e-9)
    assert abs(info["rotation_between_blocks_deg"] - 30.0) < 1e-6


def test_soften_keeps_shape_and_type():
    a = (np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)
    b = J.soften(a, 0.8)
    assert b.shape == a.shape and b.dtype == np.uint8 and b.std() < a.std()
