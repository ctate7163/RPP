"""z98: a 0.99.20 ground plane (it ends with the mesh) catches no ray after the sky sphere is set; the model check
measures what the plane draws."""
import json
import types

import numpy as np

from rover_photogrammetry.ibr import model_check, raycast


def _scene(mesh_rim: bool):
    s = raycast.Scene.__new__(raycast.Scene)
    tilt = np.radians(14.9)                                      # Bell Island's plane: rises toward -x
    n = np.array([-np.sin(tilt), 0.0, np.cos(tilt)])
    s.plane = {"normal": n, "offset": -2.0, "centre": np.zeros(3), "up": np.array([0.0, 0.0, 1.0]),
               "radius_m": 75.0, "inner_m": 75.0, "mesh_rim": mesh_rim}
    s.sky = True
    return s


def _rays():
    el = np.radians(np.linspace(-10, 20, 31))                    # looking uphill (-x), below and above the horizon
    d = np.stack([-np.cos(el), np.zeros_like(el), np.sin(el)], 1)
    return np.zeros((len(d), 3)), d


def test_mesh_rim_plane_stays_closed_after_the_sky_sphere():
    s = _scene(True)
    s.set_sky_sphere(300.0)
    assert s.plane["radius_m"] == 75.0
    o, d = _rays()
    _, ok = s.plane_hits(o, d)
    assert not ok.any()


def test_old_plane_still_reaches_the_sphere_but_never_upward():
    s = _scene(False)
    s.set_sky_sphere(300.0)
    assert s.plane["radius_m"] == 300.0
    o, d = _rays()
    t, ok = s.plane_hits(o, d)
    assert not ok[d[:, 2] >= 0].any()                            # the uphill ring above the horizon: the old streaks


def test_watch_warns_when_the_plane_draws(tmp_path):
    (tmp_path / "ground_plane.json").write_text(json.dumps({"fit_radius_m": 200.0, "tilt_deg": 14.9, "rms_m": 6.7}))
    (tmp_path / "ods.json").write_text(json.dumps({"eyes": {"left": {"coverage": {"plane": 0.015}}},
                                                   "far_field": {"mesh_rim": {"rim_ground_share": 0.06}}}))
    rec = model_check.watch(tmp_path, "X")
    assert rec["beyond_mesh"]["plane_share"] == 0.015
    assert any("ground plane draws" in w for w in rec["warnings"])
    (tmp_path / "ods.json").write_text(json.dumps({"eyes": {"left": {"coverage": {"plane": 0.0}}}}))
    assert not any("ground plane" in w for w in model_check.watch(tmp_path, "X")["warnings"])
