"""1.0.7: the full 3D model's shell from the finished panorama (rover_photogrammetry.ibr.shell) and the finishing pass."""
import json
from pathlib import Path

import numpy as np


def _depth(H=1024, W=2048, h=2.0, wall=None):
    """Level ground ``h`` m under the pivot out to 80 m, the sky above; ``wall`` = (az0, az1, top_el_deg, range_m)."""
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    az = (np.arange(W) + 0.5) / W * 360.0
    r = np.full((H, W), np.inf, np.float32)
    below = el < 0
    t = h / np.sin(np.radians(-el[below]))
    r[below] = np.where(t <= 80.0, t, np.inf)[:, None]
    if wall:
        a0, a1, top, d = wall
        m = (el[:, None] < top) & (az[None, :] >= a0) & (az[None, :] < a1)
        r = np.where(m, np.minimum(r, d), r)
    return r


def test_shell_of_level_ground_is_one_layer_and_colored_by_direction():
    from rover_photogrammetry.ibr import shell
    sh = shell.build_shell(_depth())
    rec = sh["record"]
    assert rec["version"] == shell.SHELL_VERSION and rec["triangles"] > 10000
    V = sh["V"].astype(float)
    assert np.isfinite(V).all() and np.linalg.norm(V, axis=1).max() <= shell.DOME_M * 1.001
    front = sh["layer"] == 0                                     # a front vertex is colored by its own direction
    r = np.linalg.norm(V[front], axis=1)
    el = np.degrees(np.arcsin(V[front][:, 1] / r))
    assert np.abs(el - sh["el"][front]).max() < 1e-3
    tm = shell.texture_map(5.0, rec["lowest_el_deg"], 8192, 4096)
    uv = shell.texture_uv(sh["el"], sh["az"], tm)
    assert uv[:, 1].min() >= 0 and uv[:, 1].max() <= 1 and uv[:, 0].min() >= 0 and uv[:, 0].max() <= 1.01
    assert tm["el_hi"] >= shell.TEX_MIN_HI_DEG and tm["rows"] <= shell.TEX_MAX_ROWS


def test_a_wall_gets_a_back_layer_behind_it_and_no_curtain():
    from rover_photogrammetry.ibr import shell
    sh = shell.build_shell(_depth(wall=(100.0, 140.0, 6.0, 25.0)))
    rec = sh["record"]
    assert rec["step_quads"] > 50 and rec["back_quads"] > rec["step_quads"]      # the skirt behind the wall
    V, F, layer = sh["V"].astype(float), sh["F"], sh["layer"]
    r = np.linalg.norm(V, axis=1)[F]
    ratio = r.max(axis=1) / r.min(axis=1)
    front = (layer[F] == 0).all(axis=1)
    near = r.min(axis=1) < 100.0
    assert (ratio[front & near] <= shell.STEP_RATIO * 1.05).all()                 # no front triangle spans the step
    back = (layer[F] == 1).any(axis=1)
    az = np.degrees(np.arctan2(V[:, 0], -V[:, 2])) % 360
    behind = back & (r.min(axis=1) > 60.0) & ((az[F] > 101) & (az[F] < 139)).all(axis=1)
    assert behind.sum() > 100                                                     # far surface behind the wall
    order = r.mean(axis=1)
    assert order[0] >= order[-1]                                                  # far to near


def test_texture_cut_follows_the_eye_and_the_folder_files(tmp_path):
    import cv2
    from rover_photogrammetry.ibr import shell
    H, W = 1024, 2048
    eye = np.zeros((H, W, 3), np.uint8)
    eye[..., 0] = (np.arange(H) * 255 // H)[:, None]             # the row in blue
    eye[..., 2] = (np.arange(W) * 255 // W)[None, :]             # the column in red
    cv2.imwrite(str(tmp_path / "S_ods_left.png"), eye)
    np.savez_compressed(tmp_path / "S_ods_centre_depth.npz", range=_depth(H, W, wall=(10.0, 40.0, 4.0, 30.0)))
    rec = shell.write_shell(tmp_path, "S")
    assert rec and (tmp_path / "S_station_scape_shell.npz").is_file() and (tmp_path / "S_station_scape_shell.jpg").is_file()
    assert shell.shell_current(tmp_path, "S") and shell.write_shell(tmp_path, "S")["triangles"] == rec["triangles"]
    tex = cv2.imread(str(tmp_path / "S_station_scape_shell.jpg"))
    z = np.load(tmp_path / "S_station_scape_shell.npz")
    V, uv, layer = z["V"].astype(float), z["uv"], z["layer"]
    i = np.flatnonzero((layer == 0) & (np.linalg.norm(V, axis=1) < 100))[::97]
    r = np.linalg.norm(V[i], axis=1)
    el = np.degrees(np.arcsin(V[i, 1] / r))
    az = np.degrees(np.arctan2(V[i, 0], -V[i, 2])) % 360
    x = np.clip((uv[i, 0] % 1.0) * tex.shape[1], 0, tex.shape[1] - 1).astype(int)
    y = np.clip(uv[i, 1] * tex.shape[0], 0, tex.shape[0] - 1).astype(int)
    got_row = tex[y, x, 0].astype(float) / 255 * H
    got_col = tex[y, x, 2].astype(float) / 255 * W
    assert np.median(np.abs(got_row - (90.0 - el) / 180.0 * H)) < 6
    d = np.abs(got_col - az / 360.0 * W)
    assert np.median(np.minimum(d, W - d)) < 12


def test_made_since_and_post_stamp(tmp_path):
    from rover_photogrammetry.ibr import single_sites as SS
    base = tmp_path / "Sol0001"
    (base / "with_rover").mkdir(parents=True)
    run = {"label": "Sol0001", "out": str(base), "variants": ["rover", "masked"], "commands": []}
    assert not SS.made_since(run, "1.0.6")
    for d, ver in ((base, "1.0.6"), (base / "with_rover", "1.0.6")):
        (d / "ods.json").write_text("{}")
        (d / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": ver, "finished": "2026-11-23T00:00:00"}))
    assert not SS.made_since(run, "1.0.6")                       # no full 3D terrain yet
    (base / "Sol0001_station_scape_terrain.npz").write_bytes(b"x")
    assert SS.made_since(run, "1.0.6") and not SS.made_since(run, "1.0.7") and not SS.post_current(run)
    calls = []

    def finish(labels):
        calls.append(list(labels))
        return "published"
    assert SS.finishing_pass([run], "1.0.6", finish, upload=True) == 0 and calls == [["Sol0001"]]
    assert SS.post_current(run)
    assert SS.finishing_pass([run], "1.0.6", finish, upload=True) == 0 and len(calls) == 1      # left alone the next time
    (base / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.6", "finished": "2026-11-24T00:00:00"}))
    assert not SS.post_current(run)                              # made again: finished again
    stop = tmp_path / "stop.txt"
    stop.write_text("x")
    assert SS.finishing_pass([run], "1.0.6", finish, upload=True, stop_file=stop) == 0 and len(calls) == 1
    stop.write_text("run")                                       # the file's text switches it
    assert SS.finishing_pass([run], "1.0.6", finish, upload=True, stop_file=stop) == 0 and len(calls) == 2


def test_finishing_pass_makes_a_stale_model_first(tmp_path, monkeypatch):
    """1.0.8: a station whose full 3D model is of other code gets the model alone (--station-mesh-only) before the post
    steps - also when its post steps are current; a model step that fails is not tried again by the same code."""
    from rover_photogrammetry.ibr import single_sites as SS
    from rover_photogrammetry.ibr import station_mesh as SM
    base = tmp_path / "Sol0002"
    (base / "with_rover").mkdir(parents=True)
    cmds = [{"variant": v, "step": "ods", "argv": ["ods", "work", "--out", str(d), "--station-mesh"]}
            for v, d in (("masked", base), ("rover", base / "with_rover"))]
    run = {"label": "Sol0002", "out": str(base), "variants": ["masked", "rover"], "commands": cmds}
    for d in (base, base / "with_rover"):
        (d / "ods.json").write_text("{}")
        (d / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.6", "finished": "2026-11-23T00:00:00"}))
    (base / "Sol0002_station_scape_terrain.npz").write_bytes(b"x")

    def stamp(code):
        for d, kinds in ((base, ("scape", "terrain")), (base / "with_rover", ("rover",))):
            for k in kinds:
                (d / f"Sol0002_{SM.PART[k]}.json").write_text(json.dumps({"model_code": code}))
    stamp("older")
    assert SS.stale_models(run) == ["masked", "rover"] and SS.model_wanted(run) == ["masked", "rover"]
    ran, calls = [], []

    def good(argv, fh):
        assert "--station-mesh-only" in argv and "--station-mesh" not in argv
        ran.append(argv[argv.index("--out") + 1])
        kinds = ("rover",) if argv[argv.index("--out") + 1].endswith("with_rover") else ("scape", "terrain")
        for k in kinds:
            (Path(argv[argv.index("--out") + 1]) / f"Sol0002_{SM.PART[k]}.json").write_text(json.dumps({"model_code": SM.model_code()}))
        return 0

    def finish(labels):
        calls.append((list(labels), list(ran)))                  # the model is there before the post steps
        return "published"
    assert SS.finishing_pass([run], "1.0.6", finish, upload=False, model_runner=good) == 0     # a trial without the upload
    assert not SS.post_current(run) and not SS.stale_models(run)
    assert ran == [str(base), str(base / "with_rover")] and calls == [(["Sol0002"], ran)]
    post = json.loads((base / "post.json").read_text())
    assert post["model_code"] == SM.model_code() and "model_tried" not in post and post["model"]["exit"] == {"masked": 0, "rover": 0}
    assert SS.finishing_pass([run], "1.0.6", finish, model_runner=good) == 0                   # the upload: the model stands
    assert len(ran) == 2 and len(calls) == 2
    calls.pop(0)
    assert SS.post_current(run) and not SS.stale_models(run)
    assert SS.finishing_pass([run], "1.0.6", finish, model_runner=good) == 0 and len(calls) == 1     # left alone
    stamp("older")                                               # the post steps current, the model of other code: again
    assert SS.finishing_pass([run], "1.0.6", finish, model_runner=lambda argv, fh: 1) == 1 and len(calls) == 2
    assert json.loads((base / "post.json").read_text())["model_tried"] == SS._tried_key(run)     # 1.0.9: with the rover stamp
    assert SS.stale_models(run) and not SS.model_wanted(run)     # the model of before stands; not tried at every pass
    assert SS.finishing_pass([run], "1.0.6", finish, model_runner=good) == 0 and len(calls) == 2
    monkeypatch.setattr(SM, "model_code", lambda: "newer")       # the code changes: tried again
    assert SS.model_wanted(run) == ["masked", "rover"]


def test_regain_textures(tmp_path):
    """1.0.8: the model made alone writes its 8-bit texture without the station's display gain; this puts it in."""
    import cv2
    from rover_photogrammetry.ibr import single_sites as SS
    a = np.full((8, 8, 3), 2000, np.uint16)
    a[0, 0] = 65535
    cv2.imwrite(str(tmp_path / "S_station_scape_terrain_16.png"), a)
    assert SS.regain_textures(tmp_path) == []                    # no display settings: gain 1, nothing touched
    (tmp_path / "post_display.json").write_text(json.dumps({"gain": 0.5}))
    assert SS.regain_textures(tmp_path) == ["S_station_scape_terrain.jpg"]
    half = cv2.imread(str(tmp_path / "S_station_scape_terrain.jpg"))
    (tmp_path / "post_display.json").write_text(json.dumps({"gain": 0.95}))
    SS.regain_textures(tmp_path)
    more = cv2.imread(str(tmp_path / "S_station_scape_terrain.jpg"))
    assert more[4, 4].mean() > half[4, 4].mean() + 10 and more[0, 0].min() >= 250 and half[0, 0].min() >= 250


def test_the_finishing_pass_ends_after_a_station_when_newer_code_waits(tmp_path):
    """1.0.8: after every station the pass asks whether a newer run file or a newer code bundle is there, and ends."""
    import os
    from rover_photogrammetry.ibr import single_sites as SS
    runs = []
    for lab in ("A", "B", "C"):
        base = tmp_path / lab
        base.mkdir()
        (base / "ods.json").write_text("{}")
        (base / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.6", "finished": "2026-11-23T00:00:00"}))
        (base / f"{lab}_station_scape_terrain.npz").write_bytes(b"x")
        runs.append({"label": lab, "out": str(base), "variants": ["masked"], "commands": []})
    b1, b2, nxt = tmp_path / "code_a.bundle", tmp_path / "code_b.bundle", tmp_path / "next.cmd"
    b1.write_bytes(b"1")
    os.utime(b1, (1000, 1000))
    pat = str(tmp_path / "code_*.bundle")
    assert SS.newer_code(nxt, pat, b1) is None and SS.newer_code() is None
    done = []

    def finish(labels):
        done.extend(labels)
        if labels == ["A"]:                                      # while A was made, a newer bundle came
            b2.write_bytes(b"2")
            os.utime(b2, (2000, 2000))
        return "published"
    check = lambda cur: (lambda: SS.newer_code(nxt, pat, cur))   # noqa: E731
    assert SS.finishing_pass(runs, "1.0.6", finish, stop_check=check(b1)) == 0 and done == ["A"]
    assert "newer" in SS.newer_code(nxt, pat, b1)
    assert SS.finishing_pass(runs, "1.0.6", finish, stop_check=check(b2)) == 0 and done == ["A", "B", "C"]
    nxt.write_text("x")
    assert "is there" in SS.newer_code(nxt, pat, b2)


def test_context_frames_are_the_blocks_own(tmp_path):
    """1.0.8: a context name or pattern without a frame in the block's images is left out of the station's plan."""
    from rover_photogrammetry.ibr import single_sites as SS
    d = tmp_path / "blk" / "colmap" / "images"
    d.mkdir(parents=True)
    (d / "NLF_0001_A.png").write_bytes(b"")
    assert SS.context_in_block(["NLF_0001_A.png", "NRF_0002_B.png", "N?F_0001_*.png"], tmp_path / "blk") == ["NLF_0001_A.png", "N?F_0001_*.png"]
    assert SS.context_in_block(["x.png"], tmp_path / "none") == ["x.png"]
    cfg = SS.load_config()
    assert len(cfg["stations"]["Sol0960"]["context"]) == 3
    assert not [c for c in cfg["stations"]["Sol0690_Z34"]["context"] if c[4:8] in ("0413", "0414", "0433")]


def test_the_finishing_pass_remakes_a_named_station_once(tmp_path):
    """1.0.8: --remake - the named station is made again by a normal run when the pass reaches it, once for this code."""
    from rover_photogrammetry.ibr import single_sites as SS
    runs = []
    for lab in ("A", "B"):
        base = tmp_path / lab
        base.mkdir()
        (base / "ods.json").write_text("{}")
        (base / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.6", "finished": "2026-11-23T00:00:00"}))
        (base / f"{lab}_station_scape_terrain.npz").write_bytes(b"x")
        runs.append({"label": lab, "out": str(base), "variants": ["masked"], "commands": []})
    order = []

    def remaker(r):
        order.append("remake " + r["label"])
        (Path(r["out"]) / "step_ods.json").write_text(json.dumps({"exit": 0, "rpp": "1.0.8", "finished": "2026-11-26T00:00:00"}))
        return 0
    finish = lambda labels: order.append("finish " + labels[0]) or "published"    # noqa: E731
    assert SS.finishing_pass(runs, "1.0.6", finish, remake=["B"], remaker=remaker) == 0
    assert order == ["finish A", "remake B", "finish B"]
    assert SS.finishing_pass(runs, "1.0.6", finish, remake=["B"], remaker=remaker) == 0 and len(order) == 3


def test_one_finishing_pass_of_an_instance_at_a_time_and_its_log(tmp_path, caplog):
    """1.0.8 (26 Nov 2026): a second pass of the same instance does nothing (exit 75); a station another run holds is
    said in the log and left; the pass says what it does in the log file."""
    import logging
    from rover_photogrammetry.ibr import single_sites as SS
    runs = []
    for lab in ("A", "B"):
        out = tmp_path / lab
        out.mkdir()
        (out / SS.STEP_OUTPUT["ods"]).write_text("{}")
        SS.step_record(out, "ods").write_text(json.dumps({"exit": 0, "finished": "t", "rpp": "1.0.6"}))
        (out / f"{lab}_station_scape_terrain.npz").write_bytes(b"x")
        runs.append({"label": lab, "out": str(out), "variants": ["masked"], "commands": []})
    done = []

    def finish(labels):
        done.extend(labels)
        return "ok"
    held = SS.FileLock(tmp_path / SS.PASS_LOCK.format(SS.INSTANCE["name"] or "run"))
    assert held.acquire(blocking=False)
    with caplog.at_level(logging.INFO, logger="rpp"):
        assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path) == SS.PASS_BUSY_EXIT and done == []
        held.release()
        station = SS.FileLock(tmp_path / "A" / SS.STATION_LOCK)
        assert station.acquire(blocking=False)
        assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path) == 0 and done == ["B"]
        station.release()
        assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path) == 0 and done == ["B", "A"]
    df = tmp_path / "done.txt"
    assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path, done_file=df) == 0 and df.is_file()     # nothing left
    (tmp_path / "A" / SS.POST_FILE).unlink()
    assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path, done_file=df) == 0 and not df.is_file()  # it had work
    assert SS.finishing_pass(runs, "1.0.6", finish, out_root=tmp_path, done_file=df) == 0 and df.is_file()
    text = caplog.text
    assert "another pass of this instance is running" in text and "A left for the next pass" in text and "left: A" in text
    assert "2 station(s) of 2 to finish - A B" in text and "B finished in" in text


def test_a_named_frame_is_taken_in_the_blocks_newer_product_version(tmp_path):
    """1.0.8 (26 Nov 2026): Van Zyl's remake from the freeze-3 block stopped at "not in the project" - the block
    holds ..._0A0195J02.png, the station list names ..._0A0195J01.png."""
    from rover_photogrammetry.sfm.dense import same_product
    from rover_photogrammetry.ibr.single_sites import context_in_block
    have = {"NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J02.png", "NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J03.png",
            "NRF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J01.png"}
    assert same_product("NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J01.png", have).endswith("J03.png")
    assert same_product("NRF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J01.png", have).endswith("J01.png")
    other = "NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A1195J01.png"          # another product, not a version
    assert same_product(other, have) == other
    im = tmp_path / "colmap" / "images"
    im.mkdir(parents=True)
    for n in have:
        (im / n).write_bytes(b"")
    got = context_in_block(["NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J01.png", other, "N?F_0052_*NCAM00303_*.png"], tmp_path)
    assert got == ["NLF_0052_0671564132_350RAD_N0032046NCAM00303_0A0195J03.png", "N?F_0052_*NCAM00303_*.png"]


def test_post_steps_are_due_again_when_another_run_rewrote_the_3d_files(tmp_path, monkeypatch):
    """1.0.9 (27 Nov 2026): the 1.0.6 run rewrote Van Zyl's full 3D file without the shell after 1.0.8 had finished it."""
    import os
    import time
    from rover_photogrammetry.ibr import single_sites as SS
    run = {"label": "A", "out": str(tmp_path), "variants": ["masked"]}
    monkeypatch.setattr(SS, "_ods_stamps", lambda r: ["masked:t:1.0.8"])
    g = tmp_path / "A_station_scape.glb"
    g.write_bytes(b"x")
    old = time.time() - 3600
    os.utime(g, (old, old))
    (tmp_path / SS.POST_FILE).write_text(json.dumps({"post": SS.POST_VERSION, "ods": ["masked:t:1.0.8"], "uploaded": True}))
    assert SS.post_current(run) and not SS.rewritten_since_post(run)
    later = time.time() + 3600
    os.utime(g, (later, later))
    assert SS.rewritten_since_post(run) == ["A_station_scape.glb"] and not SS.post_current(run)


def _disc_folder(tmp_path, S=1024, skyline_deg=5.0):
    """A full 3D terrain on the old disc (circle at ``skyline_deg``) whose texels say their direction (blue: angle
    from straight down, red: azimuth), a panorama that says the same, a wall to 20 deg at az 90 - 110 beyond 300 m."""
    import cv2
    from rover_photogrammetry.ibr.station_mesh import GUTTER_PX
    H, W = 1024, 2048
    rpx, fr, tk = S / 2.0 - GUTTER_PX - 2, 0.97, np.radians(90.0 + skyline_deg)
    yy, xx = np.mgrid[0:S, 0:S]
    dx, dy = xx + 0.5 - S / 2.0, S / 2.0 - (yy + 0.5)
    x = np.hypot(dx, dy) / rpx
    th = np.where(x <= fr, x / fr * tk, tk + (np.clip(x, fr, 1) - fr) / (1 - fr) * (np.pi - tk))
    az = np.degrees(np.arctan2(dx, dy)) % 360
    old = np.zeros((S, S, 3), np.uint8)
    old[..., 0] = np.clip(np.degrees(th) / 180 * 255, 0, 255)
    old[..., 2] = az / 360 * 255
    cv2.imwrite(str(tmp_path / "S_station_scape_terrain.jpg"), old, [cv2.IMWRITE_JPEG_QUALITY, 98])
    eye = np.zeros((H, W, 3), np.uint8)
    eye[..., 0] = (180.0 - (np.arange(H) + 0.5) / H * 180.0)[:, None] / 180 * 255   # angle from straight down
    eye[..., 2] = ((np.arange(W) + 0.5) / W * 255)[None, :]
    eye[..., 1] = 200                                            # the panorama is told apart by its green
    cv2.imwrite(str(tmp_path / "S_ods_left.png"), eye)
    r = _depth(H, W)
    np.savez_compressed(tmp_path / "S_ods_centre_depth.npz", range=r)
    # terrain vertices: rings to 18 m on level ground 2 m down
    ang = np.radians(np.arange(0, 360, 5.0))
    dist = np.array([1.0, 3.0, 6.0, 10.0, 18.0])
    D, A = np.meshgrid(dist, ang, indexing="ij")
    V = np.stack([D.ravel() * np.sin(A.ravel()), np.full(D.size, -2.0), -D.ravel() * np.cos(A.ravel())], 1)
    v = V / np.linalg.norm(V, axis=1)[:, None]
    tv = np.arccos(-v[:, 1])
    pv = np.arctan2(v[:, 0], -v[:, 2])
    rr = tv / tk * fr * rpx
    uv = np.stack([(S / 2 + rr * np.sin(pv)) / S, (S / 2 - rr * np.cos(pv)) / S], 1)
    F = np.array([[0, 1, 72]], np.int64)
    np.savez_compressed(tmp_path / "S_station_scape_terrain.npz", V=V.astype(np.float32), F=F, uv=uv.astype(np.float32))
    (tmp_path / "S_station_scape_terrain.json").write_text(json.dumps({"full": True, "skyline_deg": skyline_deg, "horizon_frac": fr,
                                                                       "center_above_pivot_m": 0.0, "texture_px": S}))
    return old, eye, V, uv, rpx, fr, tk


def test_the_shell_on_the_disc(tmp_path, monkeypatch):
    """1.0.9: the shell on the terrain's disc - the disc resampled with a higher circle, the terrain's coordinates
    moved with the picture, the shell's its directions; one texture in the file and in the page."""
    import cv2
    from rover_photogrammetry.ibr import shell
    old, eye, V, uv, rpx, fr, tk = _disc_folder(tmp_path)
    rec = shell.write_shell(tmp_path, "S")
    assert rec["texture_kind"] == "disc" and shell.shell_current(tmp_path, "S")
    t = rec["texture"]
    assert abs(t["old_skyline_deg"] - 5.0) < 1e-6 and t["skyline_deg"]["min"] >= shell.DISC_FLOOR_DEG - 1e-6
    assert t["texels_per_deg"]["median"] < t["texels_per_deg"]["old"]
    new = cv2.imread(str(tmp_path / "S_station_scape_disc.jpg"))
    S = new.shape[0]
    z = np.load(tmp_path / "S_station_scape_shell.npz")

    def at(img, q):
        x = np.clip((q[:, 0] * S).astype(int), 0, S - 1)
        y = np.clip((q[:, 1] * S).astype(int), 0, S - 1)
        return img[y, x].astype(float)
    # the terrain: the same picture at its moved coordinates (the old disc's, below its circle)
    a, b = at(old, uv), at(new, z["terrain_uv"])
    off_seam = np.abs(((np.degrees(np.arctan2(V[:, 0], -V[:, 2])) + 180) % 360) - 180) > 3   # (the red code wraps at az 0)
    assert np.median(np.abs(a - b)) < 4 and np.abs(a - b)[off_seam].max() < 12
    # the shell: its direction's color; the sky and the land beyond the depth from the panorama (green 200)
    sv = z["V"].astype(float)
    d = sv / np.linalg.norm(sv, axis=1)[:, None]
    el = np.degrees(np.arcsin(d[:, 1]))
    c = at(new, z["uv"])
    hi = el > 15
    assert hi.any() and np.median(c[hi, 1]) > 150
    th_deg = el + 90
    assert np.median(np.abs(c[hi, 0] - th_deg[hi] / 180 * 255)) < 6
    # the file and the page: one texture, no shell entry, the disc's skins
    assert shell.SHELL_IN_MODEL                                  # 1.1.0: by default the file has its shell again
    monkeypatch.setattr(shell, "SHELL_IN_MODEL", False)
    nos = shell.assemble_scape(tmp_path)                         # 1.0.9's default: no shell
    assert nos["shell"] is None and list(nos["parts"]) == ["terrain"]
    monkeypatch.setattr(shell, "SHELL_IN_MODEL", True)
    g = shell.assemble_scape(tmp_path)
    assert g["one_texture"]
    from rover_photogrammetry.ibr import web
    w = tmp_path / "web"
    (w / "panos").mkdir(parents=True)
    e = web.station_scape(tmp_path, w)
    assert "shell" not in e and e["file"].endswith("S_station_scape.glb")
    assert "normal" not in (e.get("skins") or {})                # 1.1.0: the terrain-coordinate normal map does not fit the disc


def test_the_disc_mapping_round_trip():
    from rover_photogrammetry.ibr import shell
    table = np.radians(90.0 + 12.0 + 5.0 * np.sin(np.linspace(0, 2 * np.pi, shell.DISC_KNEE_SAMPLES, endpoint=False)))
    th = np.radians(np.random.default_rng(1).uniform(0, 179, 5000))
    ph = np.random.default_rng(2).uniform(0, 2 * np.pi, 5000)
    r = shell.rho_of_theta(th, ph, 4000.0, table, 0.97)
    assert np.allclose(shell.theta_of_rho(r, ph, 4000.0, table, 0.97), th, atol=1e-9)


def test_a_station_whose_block_frame_moved_is_made_again(tmp_path):
    """1.0.9 (Sol1635, Sol0361, Sol0686): station.json against the station of the panorama."""
    from rover_photogrammetry.ibr.single_sites import station_moved
    R = np.eye(3).tolist()
    (tmp_path / "ods.json").write_text(json.dumps({"station": {"pivot_block_m": [0, 0, 0], "R_block_from_enu": R}}))
    (tmp_path / "station.json").write_text(json.dumps({"pivot_block_m": [0.001, 0, 0], "R_block_from_enu": R}))
    assert station_moved({"out": str(tmp_path)}) is None
    (tmp_path / "station.json").write_text(json.dumps({"pivot_block_m": [0.015, 0, 0], "R_block_from_enu": R}))
    assert "(15 mm)" in station_moved({"out": str(tmp_path)})     # Sol0474: under the old limit of 1 m
    (tmp_path / "station.json").write_text(json.dumps({"pivot_block_m": [30.0, 0, 0], "R_block_from_enu": R}))
    assert "30.0 m" in station_moved({"out": str(tmp_path)})


def test_the_shell_stands_at_the_far_field(tmp_path):
    """1.0.9: no surface - the panorama's far field distance, not the 3 km dome (the hills' scale in a headset)."""
    from rover_photogrammetry.ibr import shell
    H, W = 256, 512
    r = _depth(H, W)
    inv = np.full((64, 256), 1 / 300.0, np.float32)
    np.savez_compressed(tmp_path / "far_field.npz", inverse_radius_per_m=inv, el_top_deg=30.0, el_bottom_deg=-6.0)
    sh = shell.build_shell(r, far_m=shell.far_field_m(tmp_path))
    rad = np.linalg.norm(sh["V"], axis=1)
    assert rad.max() < 400 and np.isclose(np.percentile(rad, 99), 300, rtol=0.05)


def test_the_shell_keeps_within_its_share_of_the_model():
    """1.1.0 (Christian, 1 Dec 2026: "700k trianlges for the whole terrain from near to the horizon and sky mesh"): the
    near terrain gets MODEL_TRIANGLES less the shell's share; a shell over its share takes a coarser azimuth step."""
    from rover_photogrammetry.ibr import shell, station_mesh as SM
    assert SM.TARGET_TRIANGLES + SM.SHELL_TRIANGLES == SM.MODEL_TRIANGLES == 700_000
    H, W = 360, 720
    el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rng = np.full((H, W), np.inf, np.float32)
    below = el < 0
    rng[below] = (2.0 / np.sin(np.radians(-el[below])))[:, None]          # flat ground 2 m below the pivot
    rng[(el >= 0) & (el < 6)] = 500.0                                       # a far ridge
    full = shell.build_shell_within(rng, max_triangles=10 ** 9)
    assert full["record"]["az_step_deg"] == shell.AZ_STEP_DEG
    cap = len(full["F"]) // 2
    small = shell.build_shell_within(rng, max_triangles=cap)
    assert len(small["F"]) <= cap and small["record"]["az_step_deg"] >= 1.0 and 360.0 % small["record"]["az_step_deg"] < 1e-9
