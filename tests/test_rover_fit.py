"""1.0.9: the rover placed on the station's own frames (rpp.ibr.rover_fit), the refined model, the wheel moves, and
the finishing pass making the rover part again when the rover's stamp changes."""
import json
from pathlib import Path

import numpy as np
import pytest


def _box(c=(0.0, 0.0, 0.0), s=(1.0, 0.6, 0.4)):
    """A closed box (V, F) - faces facing three ways, so a rigid motion is fully seen."""
    x, y, z = (np.array([-1, 1]) * s[i] / 2 + c[i] for i in range(3))
    V = np.array([[a, b, d] for a in x for b in y for d in z], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def _surface_points(V, F, n, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ti = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    return a[ti] + u[:, None] * (b - a)[ti] + v[:, None] * (c - a)[ti]


def test_the_rigid_fit_finds_the_model_s_placement_error():
    """The model placed 4 mm and 0.15 deg off the points: the fit moves it back, within the noise."""
    pytest.importorskip("open3d", exc_type=ImportError)
    from rpp.ibr import rover_fit as rf
    rng = np.random.default_rng(1)
    V, F = _box()
    a = np.radians(0.15)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    true = (V - V.mean(0)) @ R.T + V.mean(0) + np.array([0.004, -0.002, 0.001])
    Y = _surface_points(true, F, 3000, rng) + rng.normal(0, 0.0005, (3000, 3))
    fit = rf.fit_rigid(Y, V, F, prior_deg=1.0, prior_m=0.02)
    moved = (V - fit["c"]) @ fit["R"].T + fit["c"] + fit["t"]
    assert np.abs(moved - true).max() < 0.0007
    assert fit["after_mm"] < 0.6 < fit["before_mm"]
    pose = {"R_block_from_rnav": np.eye(3).tolist(), "t_block_from_rnav": [0.0, 0.0, 0.0]}
    p2 = rf.compose(pose, fit)                                   # the pose that puts the model there
    X = np.array([0.3, 0.2, -0.1])
    assert np.allclose(np.array(p2["R_block_from_rnav"]) @ X + p2["t_block_from_rnav"], (X - fit["c"]) @ fit["R"].T + fit["c"] + fit["t"])


def test_the_fiducials_hold_the_fit_where_the_body_is_wrong():
    """A body whose model is off on one face pulls the fit; the fiducials (planes that move with the model) hold it."""
    pytest.importorskip("open3d", exc_type=ImportError)
    from rpp.ibr import rover_fit as rf
    rng = np.random.default_rng(2)
    V, F = _box()
    real = V.copy()
    real[real[:, 0] > 0, 0] += 0.006                             # the real box is 6 mm longer than the model
    Y = _surface_points(real, F, 3000, rng)
    free = rf.fit_rigid(Y, V, F, prior_deg=1.0, prior_m=0.02)
    assert free["shift_mm"] > 1.0                                # the shape error moves the placement
    Q = np.array([[-0.5, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, -0.2], [0.0, 0.3, 0.0], [0.0, 0.0, 0.2]])
    N = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0], [0, 1.0, 0], [0, 0, 1.0]])
    held = rf.fit_rigid(Y, V, F, prior_deg=1.0, prior_m=0.02, planes=(Q, Q, N), plane_weight=2.0 * len(Y) / len(Q))
    assert held["shift_mm"] < 0.5 * free["shift_mm"]


def test_the_primary_frames_are_the_station_s_own_sol():
    from rpp.ibr.rover_fit import primary_frames
    st = {"station": "Sol0052_S003D2046", "sols": [52, 54, 64],
          "images": ["NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J02.png", "NRF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J02.png",
                     "NLF_0058_0672086934_000RAD_N0032046NCAM00603_0A00LLJ03.png", "FLF_0052_0671563995_536RAD_N0032046FHAZ02003_0M0195J01.png"]}
    want = st["images"][:2] + st["images"][3:]                  # 3 Dec 2026: and the front Hazcam frame of that sol
    assert primary_frames(st) == want
    st["station"] = "S003D2046"
    assert primary_frames(st) == want                            # the first sol


def test_hazcam_points_count_for_the_arm_and_wheels_not_the_body():
    from rpp.ibr import rover_fit as rf
    assert rf._is_hazcam("FLF_0052_x.png") and not rf._is_hazcam("NLF_0052_x.png")
    assert rf._hazcam_point({"frames": ["NLF_a.png", "FRF_b.png"], "res_px": {}})
    assert not rf._hazcam_point({"frames": ["NLF_a.png", "NRF_b.png"], "res_px": {}})


def test_the_wheels_and_their_moves():
    from rpp.ibr import rover_model as RM
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")
    V, F, P, meta = RM.load_with_parts(None)
    g = RM.wheel_groups(V, F, P, meta)
    assert sorted(g) == ["LF", "LM", "LR", "RF", "RM", "RR"]
    allf = np.concatenate(list(g.values()))
    assert len(allf) == len(np.unique(allf))                    # each face in one wheel at most
    pw = meta["parts"].index("wheels")
    assert set(np.flatnonzero(P == pw)) <= set(allf)            # every wheel face in a group
    cx = {k: V[F[v]].mean(axis=(0, 1)) for k, v in g.items()}
    assert cx["LF"][0] > cx["LM"][0] > cx["LR"][0] and cx["LF"][1] < 0 < cx["RF"][1]
    V2 = RM.apply_moves(V, F, P, meta, {"LF": [0.0, 0.0, 0.01]})
    moved = np.flatnonzero(np.any(V2 != V, axis=1))
    assert np.allclose(V2[moved] - V[moved], [0.0, 0.0, 0.01]) and set(moved) <= set(np.unique(F[g["LF"]]))
    pose = {"R_block_from_rnav": np.eye(3).tolist(), "t_block_from_rnav": [0.0, 0.0, 0.0]}
    a, fa = RM.model_in_block(pose, parts=("wheels",))
    b, fb = RM.model_in_block(dict(pose, moves={"LF": [0.0, 0.0, 0.01]}), parts=("wheels",))
    assert np.array_equal(fa, fb) and 0 < np.sum(np.any(a != b, axis=1)) < len(a)


def test_the_refined_model_is_taken_only_from_its_own_base(monkeypatch, tmp_path):
    from rpp.ibr import rover_model as RM
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")
    RM._cache.clear()
    assert "refined" not in RM.load_with_parts(None)[3]         # off by default (28 Nov: no gain measured)
    monkeypatch.setattr(RM, "ROVER_REFINED", True)
    RM._cache.clear()
    V, F, P, meta = RM.load_with_parts(None)
    if RM.REFINED_FILE.is_file():                               # 1.0.9: the file in the package is of the base before
        own = json.loads(str(np.load(RM.REFINED_FILE)["meta"])).get("base") == RM.base_key()   # the antenna's bracket tilted
        assert ("refined" in meta) == own
        if own:
            assert meta["refined"]["base"] == RM.base_key()
    bad = tmp_path / "refined.npz"
    np.savez(bad, vertices=V[:10], faces=F[:2], part=P[:2], meta=json.dumps({"base": "another"}))
    monkeypatch.setattr(RM, "REFINED_FILE", bad)
    RM._cache.clear()
    V2, F2, P2, meta2 = RM.load_with_parts(None)
    assert "refined" not in meta2 and len(F2) > 1000            # the base model
    monkeypatch.setattr(RM, "ROVER_REFINED", False)
    RM._cache.clear()
    assert len(RM.load_with_parts(None)[1]) == len(F2)
    RM._cache.clear()


def test_the_fit_keeps_the_label_placement_as_its_start(tmp_path):
    """The first fit keeps the mesh step's label fit as rover_deck_label.json; a fit made again starts from it; a new
    label fit (the mesh step made again) replaces it."""
    from rpp.ibr import rover_fit as rf
    pose = {"R_block_from_rnav": np.eye(3).tolist(), "t_block_from_rnav": [1.0, 2.0, 3.0], "frames": 22}
    (tmp_path / "rover_deck.json").write_text(json.dumps(pose))
    rec = rf.fit_station(None, tmp_path, frames=[])
    assert rec["result"].startswith("too few frames")
    assert json.loads((tmp_path / rf.LABEL_DECK_JSON).read_text())["t_block_from_rnav"] == [1.0, 2.0, 3.0]
    fitted = dict(pose, t_block_from_rnav=[1.01, 2.0, 3.0], fit={"by": "rpp.ibr.rover_fit"})
    (tmp_path / "rover_deck.json").write_text(json.dumps(fitted))
    rf.fit_station(None, tmp_path, frames=[])
    assert json.loads((tmp_path / rf.LABEL_DECK_JSON).read_text())["t_block_from_rnav"] == [1.0, 2.0, 3.0]
    (tmp_path / "rover_deck.json").write_text(json.dumps(dict(pose, t_block_from_rnav=[5.0, 2.0, 3.0])))
    rf.fit_station(None, tmp_path, frames=[])
    assert json.loads((tmp_path / rf.LABEL_DECK_JSON).read_text())["t_block_from_rnav"] == [5.0, 2.0, 3.0]


def test_a_rover_part_of_another_rover_stamp_is_made_again_rover_only(tmp_path):
    from rpp.ibr import single_sites as SS
    from rpp.ibr import station_mesh as SM
    from rpp.ibr.rover_fit import model_stamp
    base = tmp_path / "Sol0003"
    (base / "with_rover").mkdir(parents=True)
    cmds = [{"variant": v, "step": "ods", "argv": ["ods", "work", "--out", str(d), "--station-mesh"]}
            for v, d in (("masked", base), ("rover", base / "with_rover"))]
    run = {"label": "Sol0003", "out": str(base), "variants": ["masked", "rover"], "commands": cmds}
    for d, kinds in ((base, ("scape", "terrain")), (base / "with_rover", ("rover",))):
        for k in kinds:
            (d / f"Sol0003_{SM.PART[k]}.json").write_text(json.dumps({"model_code": SM.model_code()}))
    assert SS.stale_models(run) == ["rover"]                     # the terrain stands; the rover lacks its stamp
    (base / "with_rover" / "rover_deck.json").write_text(json.dumps({"R_block_from_rnav": np.eye(3).tolist(), "t_block_from_rnav": [0, 0, 0]}))
    fits, ran = [], []

    def fitter(argv, fh):
        fits.append(argv)
        (Path(argv[argv.index("--out") + 1]) / "rover_fit.json").write_text(json.dumps({"result": "placed on the frames", "points": 9}))
        return 0

    def runner(argv, fh):
        ran.append(argv)
        return 0
    codes = SS.model_again(run, ["rover"], runner=runner, fitter=fitter)
    assert codes == {"rover": 0} and fits == [["work", "--out", str(base / "with_rover")]] and len(ran) == 1
    rec = json.loads((base / "with_rover" / f"Sol0003_{SM.PART['rover']}.json").read_text())
    assert rec[SS.ROVER_STAMP_KEY] == model_stamp() and rec["rover_fit"]["result"] == "placed on the frames"
    assert SS.stale_models(run) == []
    # a Mastcam-Z version copies its rover: not placed, not stamped by itself
    from rpp.ibr.station_mesh import PART
    (tmp_path / "nav").mkdir()
    (tmp_path / "nav" / f"Sol0001_{PART['rover']}.json").write_text("{}")
    cmds[1]["argv"] = cmds[1]["argv"] + ["--rover-part-from", str(tmp_path / "nav")]
    fits.clear()
    SS.model_again(run, ["rover"], runner=runner, fitter=fitter)
    assert fits == []


def test_run_all_places_and_stamps_the_rover_around_its_panorama(tmp_path, monkeypatch):
    """place_rover: the fitter runs only where the mesh step left a rover pose, and only for a rover that is not copied."""
    from rpp.ibr import single_sites as SS
    calls = []
    monkeypatch.setattr(SS, "ROVER_FIT_RUNNER", lambda argv, fh: calls.append(argv) or 1)
    c = {"step": "ods", "argv": ["ods", "blk", "--out", str(tmp_path), "--station-mesh"]}
    assert SS._rover_places(c, "rover") and not SS._rover_places(c, "masked")
    from rpp.ibr.station_mesh import PART
    src = tmp_path / "navcam_with_rover"
    src.mkdir()
    copy = dict(c, argv=c["argv"] + ["--rover-part-from", str(src)])
    assert SS._rover_places(copy, "rover")                  # nothing to copy (Sol0369_Z34: its Sol0362 is not made)
    (src / f"Sol0001_{PART['rover']}.json").write_text("{}")
    assert not SS._rover_places(copy, "rover")              # the Navcam station's rover is copied
    assert SS.place_rover(c, tmp_path, None) is None and calls == []          # no rover pose: nothing to place
    (tmp_path / "rover_deck.json").write_text("{}")
    assert SS.place_rover(c, tmp_path, None) is None and calls == [["blk", "--out", str(tmp_path)]]   # failed: None


def test_on_the_rover_one_frame_colors_each_place(tmp_path, monkeypatch):
    """1.0.9: two frames see the rover's top, one from 3.5 m (value 100) and one from 2.5 m (value 200), the eye's
    ray midway: blended as terrain the place is their mean; on the rover the better-resolved frame takes it."""
    import cv2
    import pycolmap
    from rpp.ibr import ods as O
    from rpp.ibr.raycast import Scene
    Vg = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], float)
    Vb = np.array([[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], float)
    F2 = np.array([[0, 1, 2], [0, 2, 3]])
    sc = Scene((np.vstack([Vg, Vb]), np.vstack([F2, F2 + 4])))
    sc.rover_triangles = (2, 4)
    W = H = 200
    cam = pycolmap.Camera(model="PINHOLE", width=W, height=H, params=[100.0, 100.0, 100.0, 100.0])
    R = np.diag([1.0, -1.0, -1.0])
    srcs = []
    for i, (x, z, val) in enumerate(((-0.2, 4.0, 100), (0.2, 3.0, 200))):
        f = tmp_path / f"im{i}.png"
        cv2.imwrite(str(f), np.full((H, W, 3), val, np.uint8))
        m = tmp_path / f"m{i}.png"
        cv2.imwrite(str(m), np.zeros((H, W), np.uint8))          # all 'rover' pixels
        s = O.SourceImage(f.name, cam, R, np.array([x, 0.0, z]), f, None, 1.0)
        s.rover_mask_file = m
        srcs.append(s)
    o = np.array([[0.0, 0.0, 3.5]])
    d = np.array([[0.0, 0.0, -1.0]])
    monkeypatch.setattr(O, "ROVER_ONE_FRAME_POWER", None)
    blended = float(O.shade_rays(sc, srcs, o, d)["rgb"][0, 0])
    monkeypatch.setattr(O, "ROVER_ONE_FRAME_POWER", 64.0)
    one = O.shade_rays(sc, srcs, o, d)
    assert bool(one["rover"][0]) and 120 < blended < 180 and float(one["rgb"][0, 0]) > 199


def test_the_station_table(tmp_path):
    """1.0.9: one row per station from its records; a station made in an older block alignment is named."""
    from rpp.ibr.station_table import COLUMNS, write_table
    d = tmp_path / "Sol0474"
    (d / "with_rover").mkdir(parents=True)
    R = np.eye(3).tolist()
    imgs = ["NLF_0474_0709026308_550RAD_N0260850NCAM03474_0A0195J01.png", "NLF_0475_0709115687_388RAD_N0260850NCAM00501_0A0295J01.png"]
    (d / "station.json").write_text(json.dumps({"key": "S026D0850", "sols": [474, 475], "images": imgs, "pivot_block_m": [0.015, 0, 0], "R_block_from_enu": R}))
    (d / "ods.json").write_text(json.dumps({"station": {"pivot_block_m": [0, 0, 0], "R_block_from_enu": R}, "context_sources": ["a", "b"]}))
    (d / "step_ods.json").write_text(json.dumps({"argv": ["ods", "D:\\\\blocks\\\\rockytop"], "finished": "2026-11-22T13:39:22", "rpp": "1.0.6"}))
    (d / "with_rover" / "rover_fit.json").write_text(json.dumps({"result": "placed on the frames", "placement": {"shift_mm": 11.2}, "vf_check": {"median_mm_label": 4.2, "median_mm_fit": 1.0}}))
    (tmp_path / "model_checks.json").write_text(json.dumps({"Sol0474": {"terrain_mean": 1.08, "holes": 4e-05, "curtains": 0.007, "flags": ["curtains"]}}))
    (tmp_path / "not_a_station").mkdir()
    rows = write_table(tmp_path)
    assert len(rows) == 1 and set(rows[0]) == set(COLUMNS)
    r = rows[0]
    assert r["primary_frames"] == 1 and r["other_sol_frames"] == 1 and r["primary_sequences"] == "NCAM03474" and r["context_frames"] == 2
    assert r["frame_moved_mm"] == 15.0 and "older block alignment" in r["known_issues"] and r["quality"] == "check"
    assert r["block"] == "rockytop" and r["fiducials_fit_mm"] == 1.0 and (tmp_path / "stations.csv").is_file()


def _mast_frames(tilt_deg, n_az=8, els=(0.0, -35.0), d=(0.21, -0.06, 0.125)):
    """Camera centers and rotations of a head turning about an azimuth axis tilted ``tilt_deg`` from the world's z,
    the camera offset ``d`` (camera axes: x right, y down, z forward) from the point where the axes cross."""
    t = np.radians(tilt_deg)
    T = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])      # the mast tipped about x
    P = np.array([3.0, -2.0, 1.5])
    C, R = [], []
    for el in els:
        for k in range(n_az):
            az, e = 2 * np.pi * k / n_az, np.radians(el)
            fwd = np.array([np.sin(az) * np.cos(e), np.cos(az) * np.cos(e), np.sin(e)])
            right = np.array([np.cos(az), -np.sin(az), 0.0])
            down = np.cross(fwd, right)
            Rw = np.stack([right, down, fwd]) @ T.T                                     # world-to-camera
            R.append(Rw)
            C.append(P + Rw.T @ np.array(d))
    return P, T @ np.array([0, 0, 1.0]), np.array(C), np.array(R)


def test_the_pivot_is_on_the_mast_s_axis_on_a_slope():
    """Rule 2: the mast tipped 16 deg - the axis from the frames, the pivot moved along it (rule 1 moved it along
    the world's vertical and left it 17 mm off the axis)."""
    from rpp.ibr.station import ZCAM_HEIGHT_M, fit_pivot, mast_axis, mastcamz_height_pivot
    P, axis, C, R = _mast_frames(16.0)
    G = ["NL"] * len(C)
    a = mast_axis(R, [0, 0, 1.0])
    assert np.degrees(np.arccos(np.clip(a @ axis, -1.0, 1.0))) < 0.01   # an exact match can give 1 + 1e-16
    f = fit_pivot(C, R, G)
    assert np.linalg.norm(f["pivot"] - P) < 1e-6
    off = lambda Q: np.linalg.norm((Q - P) - ((Q - P) @ axis) * axis)                   # noqa: E731
    p2, rec = mastcamz_height_pivot(f["pivot"], C, R, G, a)
    assert off(p2) < 1e-4 and rec["elevation_axis_height_spread_m"] < 0.02
    p1, _ = mastcamz_height_pivot(f["pivot"], C, R, G, [0, 0, 1.0])
    assert off(p1) > 0.005
    assert abs(np.linalg.norm(p2 - P) - ZCAM_HEIGHT_M) < 0.03


def test_a_panorama_of_an_older_pivot_rule_is_rendered_again_not_made_whole(tmp_path):
    from rpp.ibr import single_sites as SS
    from rpp.ibr.station import PIVOT_RULE
    R = np.eye(3).tolist()
    run = {"label": "Sol0003", "out": str(tmp_path), "variants": ["masked"],
           "commands": [{"variant": "masked", "step": "ods", "argv": ["ods", "blk", "--out", str(tmp_path), "--station-mesh"]}]}
    (tmp_path / "ods.json").write_text(json.dumps({"station": {"pivot_block_m": [0, 0, 0], "R_block_from_enu": R, "pivot_fit": {}}}))
    # station.json of the new rule: its pivot 20 mm from the panorama's, the old rule's pivot where the panorama's is
    (tmp_path / "station.json").write_text(json.dumps({"pivot_block_m": [0.02, 0, 0], "R_block_from_enu": R,
                                                        "pivot_fit": {"rule": PIVOT_RULE, "pivot_rule1": [0.0005, 0, 0]}}))
    assert SS.station_moved(run) is None and "older rule" in SS.pivot_stale(run)
    ran = []
    codes = SS.model_again(run, ["masked"], runner=lambda argv, fh: ran.append(argv) or 0, whole=True)
    assert codes == {"masked": 0} and ran == [run["commands"][0]["argv"]]                # the command as it is
    (tmp_path / "ods.json").write_text(json.dumps({"station": {"pivot_block_m": [0.02, 0, 0], "R_block_from_enu": R, "pivot_fit": {"rule": PIVOT_RULE}}}))
    assert SS.pivot_stale(run) is None and SS.station_moved(run) is None
    # the block aligned again under the old rule's panorama: moved, like with like
    (tmp_path / "ods.json").write_text(json.dumps({"station": {"pivot_block_m": [0.015, 0, 0], "R_block_from_enu": R, "pivot_fit": {}}}))
    assert "(14 mm)" in SS.station_moved(run) or "(15 mm)" in SS.station_moved(run)


def test_a_quadrant_target_is_found_to_a_fraction_of_a_pixel():
    """The surveyed targets' detector: a blurred quadrant pattern centered at (60.3, 52.6), sought from 5 px away."""
    import cv2
    from rpp.ibr.rover_fit import detect_target
    yy, xx = np.mgrid[0:120, 0:120].astype(np.float32)
    cx, cy = 60.3, 52.6
    img = 60 + 140 * (((xx - cx) > 0) ^ ((yy - cy) > 0)).astype(np.float32)
    img = cv2.GaussianBlur(cv2.resize(cv2.resize(img, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST), (120, 120), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    hi = 60 + 140 * ((((np.mgrid[0:960, 0:960][1] + 0.5) / 8 - 0.5 - cx) > 0) ^ (((np.mgrid[0:960, 0:960][0] + 0.5) / 8 - 0.5 - cy) > 0)).astype(np.float32)
    img = cv2.GaussianBlur(cv2.resize(hi, (120, 120), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    got = detect_target(img, 64.0, 49.0, 1.0, 8.0)
    assert got is not None and abs(got[0] - cx) < 0.3 and abs(got[1] - cy) < 0.3
    assert detect_target(np.full((120, 120), 90, np.float32), 60, 60, 1.0, 8.0) is None        # a flat patch


def test_the_station_s_front_hazcam_frames_come_from_the_block(tmp_path):
    """4 Dec 2026: station.json lists Navcam frames only, so the remakes' rover fits had no Hazcam frame."""
    from rpp.ibr.rover_fit import station_hazcam_frames
    d = tmp_path / "colmap" / "images"
    d.mkdir(parents=True)
    for n in ("FLF_0474_0709026001_287RAD_N0260850FHAZ02008_0A1095J01.png",     # the station's: taken
              "FRF_0474_0709026001_287RAD_N0260850FHAZ02008_0A1095J01.png",
              "FLF_0477_0709296768_777RAD_N0261004FHAZ02008_0A00LLJ01.png",     # another sol
              "FLF_0474_0709000000_000RAD_N0260756FHAZ02008_0A1095J01.png",     # the same sol, another drive
              "RLF_0474_0709026001_287RAD_N0260850RHAZ02008_0A1095J01.png",     # a rear Hazcam
              "NLF_0474_0709026308_550RAD_N0260850NCAM03474_0A0195J01.png"):
        (d / n).write_bytes(b"")
    st = {"station": "Sol0474_S026D0850", "site": None, "drive": None, "sols": [474, 475]}
    got = station_hazcam_frames(tmp_path, st)
    assert got == ["FLF_0474_0709026001_287RAD_N0260850FHAZ02008_0A1095J01.png",
                   "FRF_0474_0709026001_287RAD_N0260850FHAZ02008_0A1095J01.png"]


def test_arm_joints_fit_both_sides_of_the_mask(monkeypatch):
    """1.1.4.dev19 (Christian, 14 Dec 2026, NLF_0502): the arm's joint fit also pulls the model out where the mask
    shows arm hardware the model does not cover; on a mask drawn with a known joint error the uncovered share falls."""
    import pycolmap
    from rpp.ibr import rover_fit as RF, rover_model as RM
    from rpp.ibr.rover_deck import mech_to_block
    if not (RM.available() and RM.arm_chain_available()):
        pytest.skip("no rover model")
    pose = {"R_block_from_rnav": np.eye(3).tolist(), "t_block_from_rnav": [0.0, 0.0, 0.0]}
    X0, _ = RF._arm_samples(2000)
    T = mech_to_block(X0, pose).mean(0)
    C = mech_to_block(np.array([[0.7, 0.45, -1.95]]), pose)[0]
    z = (T - C) / np.linalg.norm(T - C)
    x = np.cross(z, [0, 0, -1.0]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    cam = pycolmap.Camera(model="PINHOLE", width=640, height=480, params=[550, 550, 320, 240])
    f = RF.Frame("f0", R, -R @ C, cam, np.zeros((480, 640), np.float32))
    stow = np.asarray(RM.ARM_LABEL_STOW_DEG, float)
    fill = RF._ArmFill.__new__(RF._ArmFill)
    V0, F0, P0, meta = RM.load_with_parts(None)
    Fa = F0[RM.arm_group(F0, P0, meta)]
    vid, inv = np.unique(Fa, return_inverse=True)
    fill.pose, fill.stow, fill.Va, fill.Fa = pose, stow, V0[vid], inv.reshape(-1, 3).astype(np.int32)
    fill.links = RM.arm_vertex_links(fill.Va)
    Vo, Fo, _ = RF.model_block(pose, [p for p in meta["parts"] if p != "arm"])
    true = np.array([0.0, 1.5, -1.0, 0.0, 0.0])
    mask = RF._ArmFill._draw(f, Vo, Fo.astype(np.int32), 1.0, (480, 640)) | \
        RF._ArmFill._draw(f, mech_to_block(fill._posed_mech(true), pose), fill.Fa, 1.0, (480, 640))
    assert RF.ARM_FILL is False                    # off by default until the stations' overlays are checked
    monkeypatch.setattr(RF, "ARM_FILL", True)
    rec = RF.fit_arm_joints([f], {"f0": mask}, pose)
    assert rec["two_sided"] and rec["uncovered_share_before"] > 0
    assert rec["uncovered_share_after"] < 0.7 * rec["uncovered_share_before"] and rec["taken"]
