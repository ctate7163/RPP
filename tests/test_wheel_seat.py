"""4 Dec 2026: the terrain held below the rover model's wheels (rover_photogrammetry.ibr.wheel_seat; rover_photogrammetry.ibr.mesh.seat_scene_wheels;
the station mesh's sheet) - the ground no longer shows through the bottom of the wheels in the renders."""
import json

import numpy as np
import pytest

# RMECH z 1.13338 is RNAV z 0: with this pose the block frame is RNAV turned upright (z up), the wheels' bottoms at z 0
POSE = {"R_block_from_rnav": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], "t_block_from_rnav": [0.0, 0.0, 0.0]}


def _grid(z, half=(1.6, 1.4), step=0.02):
    xs = np.arange(-half[0], half[0] + 1e-9, step)
    ys = np.arange(-half[1], half[1] + 1e-9, step)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))], axis=1)
    nx, ny = len(xs), len(ys)
    i = np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]
    i = i.ravel()
    F = np.concatenate([np.stack([i, i + ny, i + 1], 1), np.stack([i + 1, i + ny, i + ny + 1], 1)])
    return V, F


def _bottoms(pose):
    from rover_photogrammetry.ibr import wheel_seat
    from rover_photogrammetry.ibr.rover_deck import mech_to_block
    out = {}
    for g, s in wheel_seat.lower_surfaces(pose).items():
        i, j = np.unravel_index(np.argmax(np.where(np.isfinite(s["z"]), s["z"], -np.inf)), s["z"].shape)
        xy = s["lo"] + (np.array([i, j]) + 0.5) * wheel_seat.CELL_M
        out[g] = mech_to_block(np.array([[xy[0], xy[1], s["z"][i, j]]]), pose)[0]
    return out


def _available():
    from rover_photogrammetry.ibr import rover_model
    return rover_model.available()


def test_the_ground_inside_the_wheels_goes_down_onto_them():
    """A level ground 2 cm above the wheels' bottoms: the vertices inside the six wheels go down to 3 mm under the
    treads, the rest stays."""
    if not _available():
        pytest.skip("no rover model")
    from rover_photogrammetry.ibr import wheel_seat
    bot = _bottoms(POSE)
    assert sorted(bot) == ["LF", "LM", "LR", "RF", "RM", "RR"]
    z0 = float(np.mean([b[2] for b in bot.values()]))
    V, _ = _grid(z0 + 0.02)
    V2, rec = wheel_seat.seat_wheels(V, POSE)
    moved = np.any(np.abs(V2 - V) > 1e-9, axis=1)
    assert rec["vertices"] == int(moved.sum()) > 300
    assert sorted(rec["wheels"]) == ["LF", "LM", "LR", "RF", "RM", "RR"]
    for w in rec["wheels"].values():
        assert 20.0 < w["max_mm"] < 30.0
    assert np.all(V2[moved, 2] < V[moved, 2])                    # only down
    assert np.allclose(V2[moved, :2], V[moved, :2], atol=1e-9)   # straight down (the rover's z is the block's here)
    assert np.all(V2[moved, 2] >= z0 - 0.03)
    for b in bot.values():                                       # the ground was lifted under every wheel
        assert np.any(moved & (np.hypot(V[:, 0] - b[0], V[:, 1] - b[1]) < 0.03))
    V3, rec2 = wheel_seat.seat_wheels(V2, POSE)                  # nothing is inside a wheel any more
    assert rec2["vertices"] == 0 and np.allclose(V3, V2)
    far = np.hypot(V[:, 0], V[:, 1] - 0.0) < 0.3                 # under the belly: no wheel there
    assert not np.any(moved & far)


def test_a_vertex_deep_inside_a_wheel_is_left():
    """The ground 10 cm into a wheel is not the wheel's ground (the model's wheel is elsewhere): left, counted."""
    if not _available():
        pytest.skip("no rover model")
    from rover_photogrammetry.ibr import wheel_seat
    b = _bottoms(POSE)["LF"]
    V = np.array([b + [0.0, 0.0, 0.10], b + [0.0, 0.0, 0.01], b + [0.0, 0.0, -0.01]])
    V2, rec = wheel_seat.seat_wheels(V, POSE)
    assert np.allclose(V2[0], V[0]) and rec["left_deeper"] == 1
    assert V2[1, 2] == pytest.approx(b[2] - wheel_seat.BELOW_M, abs=2e-3)
    assert np.allclose(V2[2], V[2])                              # already below: untouched


def test_the_wheel_moves_of_the_rover_fit_count():
    """A wheel the rover fit lifted 2 cm: its ground is held 2 cm higher."""
    if not _available():
        pytest.skip("no rover model")
    from rover_photogrammetry.ibr import wheel_seat
    lifted = dict(POSE, moves={"LM": [0.0, 0.0, -0.02]})       # RMECH z is down
    b0, b1 = _bottoms(POSE)["LM"], _bottoms(lifted)["LM"]
    assert b1[2] - b0[2] == pytest.approx(0.02, abs=1e-6)
    V = np.array([b0 + [0.0, 0.0, 0.015]])
    assert wheel_seat.seat_wheels(V, POSE)[1]["vertices"] == 1
    assert wheel_seat.seat_wheels(V, lifted)[1]["vertices"] == 0


def test_the_scene_s_terrain_is_held_below_the_wheels_not_the_model(tmp_path):
    """load_scene's step: the terrain triangles' vertices move, the rover model's (the last triangles) never."""
    if not _available():
        pytest.skip("no rover model")
    from rover_photogrammetry.ibr import mesh as M
    bot = _bottoms(POSE)
    z0 = float(np.mean([b[2] for b in bot.values()]))
    Vt, Ft = _grid(z0 + 0.02)
    b = bot["RF"]                                                # a "model" triangle where the ground is lifted
    Vm = np.array([b + [0.0, 0.0, 0.01], b + [0.02, 0.0, 0.01], b + [0.0, 0.02, 0.01]])
    V = np.vstack([Vt, Vm])
    F = np.vstack([Ft, [[len(Vt), len(Vt) + 1, len(Vt) + 2]]])
    (tmp_path / "rover_deck.json").write_text(json.dumps(POSE), encoding="utf-8")
    (tmp_path / "mesh_report.json").write_text(json.dumps({"rover_triangles": [len(Ft), len(F)]}), encoding="utf-8")
    (V2, F2), rec = M.seat_scene_wheels(tmp_path, (V, F))
    assert F2 is F and rec["vertices"] > 300
    assert np.allclose(V2[len(Vt):], Vm)
    assert np.all(V2[:len(Vt), 2] <= Vt[:, 2] + 1e-12)
    (tmp_path / "rover_deck.json").unlink()
    (V3, _), rec3 = M.seat_scene_wheels(tmp_path, (V, F))   # no pose: as it was
    assert rec3 is None and np.allclose(V3, V)
