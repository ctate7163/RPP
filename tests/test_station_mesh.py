import json
from pathlib import Path

import cv2
import numpy as np

from test_ibr import _ring_station


def _grid(n=120, half=12.0):
    x = np.linspace(-half, half, n)
    X, Y = np.meshgrid(x, x)
    V = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    i = np.arange(n - 1)
    a = (i[:, None] * n + i[None, :]).ravel()
    return V, np.r_[np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]]


def _box(c, s):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * np.asarray(s, float) / 2 + np.asarray(c, float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


def _scene(tmp_path):
    """The ring station's frames over a grid terrain with a rock 4 m north and a 'rover' box under the head."""
    from rover_photogrammetry.ibr import raycast as RC
    proj, rec, st, _ = _ring_station(tmp_path)
    P = np.asarray(st.pivot)
    Vg, Fg = _grid()
    Vr, Fr = _box(P + [0, 4, -P[2] + 0.4], [1.0, 1.0, 0.8])
    Vv, Fv = _box(P + [0.6, 0, -0.9], [0.8, 0.6, 0.3])
    V = np.vstack([Vg, Vr, Vv])
    F = np.vstack([Fg, Fr + len(Vg), Fv + len(Vg) + len(Vr)])
    sc = RC.Scene((V, F), plane={"normal": [0, 0, 1], "offset": 0.0, "centre": P, "up": [0, 0, 1], "radius_m": 100.0}, sky=True)
    sc.rover_triangles = (len(Fg) + len(Fr), len(F))
    return proj, rec, st, sc



def _surface(rec):
    """The terrain's record: the block mesh decimated directly (1.1.3, the default) or the height-map sheet."""
    return rec.get("direct") or rec["top_sheet"]

def test_terrain_texture_is_seen_from_above_the_pivot_and_hidden_faces_get_cells(tmp_path):
    """0.99.26 (Christian, 18 Nov 2026: "a simplified medium poly mesh of the 10m radius area to be textured ... projected
    onto the terrain largely from the perspective of the viewer so that the near terrain gets higher res"; "the texture
    projection center might be better a little above the pivot point without the rover"): the disc's texels are equal
    angles from 0.5 m above the pivot, the triangles behind the rock get cells outside the disc, every texel has a
    color, and a vertex's texture coordinates are its direction."""
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM
    proj, rec, st, sc = _scene(tmp_path)
    src = O.station_sources(proj, rec, st, scale=1.0)
    tp = SM.terrain_part(sc, src, st, size=1024, target=8000)
    r = tp["record"]
    carved = (r.get("top_sheet") or {}).get("seen_concave") or {}      # 1.0.8: the mesh's own triangles where it is
    assert r["triangles"] <= 8000 + carved.get("mesh_triangles", 0)   # seen past the sheet come on top of the target
    assert r["center_above_pivot_m"] == 0.0 and 70 < r["theta_max_deg"] < 88
    assert r["triangles_in_cells"] > 10 and r["hidden_from_center"] > 10 and r["disc_texels_colored"] > 0.6
    uv = tp["uv"]
    assert uv.min() >= 0 and uv.max() <= 1 and len(tp["V"]) == len(uv) and tp["F"].max() == len(uv) - 1
    C = np.asarray(st.pivot) + [0, 0, 0.5]
    north = tp["V"][:, 1] - C[1] > 3                                  # the terrain north of the pivot is in the top half
    disc = np.hypot(uv[:, 0] - 0.5, uv[:, 1] - 0.5) < 0.5
    assert (uv[north & disc, 1] < 0.5).all()
    tex = tp["texture"]
    assert tex.shape == (1024, 1024, 3) and np.isfinite(tex).all()
    # equal angle per texel: a texel near the pivot covers less ground than one 9 m out
    d = np.array([[0.0, 1.0, -C[2]], [0.0, 9.0, -C[2]]]) + C
    uvd = SM.disc_uv(d, C, 1024, 1024 / 2 - SM.GUTTER_PX - 2, np.radians(r["theta_max_deg"]), st.up, st.north, st.east)
    d2 = d + [0, 0.1, 0]
    uvd2 = SM.disc_uv(d2, C, 1024, 1024 / 2 - SM.GUTTER_PX - 2, np.radians(r["theta_max_deg"]), st.up, st.north, st.east)
    px_per_10cm = np.abs(uvd2[:, 1] - uvd[:, 1]) * 1024
    assert px_per_10cm[0] > 5 * px_per_10cm[1]


def test_rover_textured_where_seen_within_1m_and_the_glb(tmp_path):
    """The rover's triangles seen from within 1 m of the pivot get cells, the rest the gray strip; the two parts make one
    binary glTF the viewer reads (positions, texture coordinates, an unlit textured material each)."""
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM, rover_surface as RS
    proj, rec, st, sc = _scene(tmp_path)
    src = O.station_sources(proj, rec, st, scale=1.0)
    rp = SM.rover_part(sc, src, st, size=512)
    r = rp["record"]
    assert r["triangles"] == 12 and 0 < r["textured_triangles"] < 12 and r["viewpoints"] >= 60 and r["families"] == "N"
    for s in src[:2]:                                   # 0.99.27: a Mastcam-Z run - its frames first, the Navcams fill
        s.name = "Z" + s.name[1:]
    src[2].fill_only = True
    assert SM.rover_families(src) == "NZ"
    # 3 Dec 2026: a front Hazcam frame (fill-only at the station) colors the rover as a regular source
    import copy as _copy
    haz = _copy.copy(src[2])
    haz.name = "F" + haz.name[1:]
    haz.fill_only = True
    assert SM.rover_families(src + [haz]) == "NZF"
    assert haz in SM.rover_sources(src + [haz], "NZF")
    reg = SM._regular_for_rover([haz, src[0]], "F")
    assert reg[0] is not haz and reg[0].fill_only is False and haz.fill_only is True and reg[1] is src[0]
    to8 = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    tp = SM.terrain_part(sc, src, st, size=512, target=5000)
    (tmp_path / "st" / "with_rover").mkdir(parents=True)
    SM.write_part(tmp_path / "st", "S1", "terrain", tp, st, to8)
    SM.write_part(tmp_path / "st" / "with_rover", "S1", "rover", rp, st, to8)
    out = SM.assemble(tmp_path / "st")
    assert out["file"] == "S1_station_mesh.glb" and set(out["parts"]) == {"terrain", "rover"}
    doc, binary = RS.read_glb((tmp_path / "st" / out["file"]).read_bytes())
    assert [m["name"] for m in doc["meshes"]] == ["terrain", "rover"] and len(doc["images"]) == 2
    for m in doc["meshes"]:
        prim = m["primitives"][0]
        assert "TEXCOORD_0" in prim["attributes"]
        mat = doc["materials"][prim["material"]]
        assert "KHR_materials_unlit" in mat["extensions"] and doc["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] in (0, 1)
    assert "projection" not in doc["asset"]["extras"] and doc["asset"]["extras"]["station_mesh"]["view_radius_m"] == 1.0
    v = doc["bufferViews"][doc["images"][0]["bufferView"]]
    img = cv2.imdecode(np.frombuffer(binary[v["byteOffset"]:v["byteOffset"] + v["byteLength"]], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (512, 512, 3)
    acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert acc["max"][1] < 0 and -20.5 < acc["min"][0] and acc["max"][0] < 20.5     # y up: the ground below the eyes (20 m: 0.99.39)


def test_texture_on_render_processes_is_the_same(tmp_path):
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM
    from rover_photogrammetry.ibr.parallel import RenderPool
    proj, rec, st, sc = _scene(tmp_path)
    a = SM.terrain_part(sc, O.station_sources(proj, rec, st, scale=1.0), st, size=512, target=5000, rows_per_chunk=64)
    src = O.station_sources(proj, rec, st, scale=1.0)
    with RenderPool(sc, src, 2) as pool:
        b = SM.terrain_part(sc, src, st, pool=pool, size=512, target=5000, rows_per_chunk=64)
        assert pool.failed is None
    assert np.array_equal(a["texture"], b["texture"]) and np.array_equal(a["uv"], b["uv"])


def test_render_station_part_web_entry_and_plan(tmp_path, monkeypatch):
    """``rpp ods --station-mesh-only`` makes the part without a panorama; the published entry gets the fourth mode;
    single-sites asks every ods run for its part."""
    from rover_photogrammetry.ibr import ods as O, web, single_sites as SS
    proj, rec, st, sc = _scene(tmp_path)
    sc.rover_triangles = None
    from rover_photogrammetry.ibr import station_mesh as SM
    monkeypatch.setattr(SM, "TEXTURE_PX", 512)
    monkeypatch.setattr(SM, "TARGET_TRIANGLES", 5000)
    out = tmp_path / "Sol0091_S003D0010"
    out.mkdir()
    r = O.render_station(proj, rec, st, sc, out, width=256, scale=1.0, rows_per_chunk=64, station_mesh="only", workers=1)
    assert r["kind"] == "terrain" and (out / "Sol0091_S003D0010_station_mesh_terrain.jpg").is_file()
    assert not list(out.glob("*_ods_left.png"))
    from rover_photogrammetry.ibr import station_mesh as SM
    SM.assemble(out)
    pano = tmp_path / "panos"
    pano.mkdir()
    sm = web.station_mesh(out, tmp_path, pano)
    assert sm["file"] == "panos/Sol0091_S003D0010_station_mesh.glb" and sm["move_limit_m"] == 1.0 and (pano / "Sol0091_S003D0010_station_mesh.glb").is_file()
    # 0.99.39 (Christian, 19 Nov 2026: "the 3d terrain should go out to 20 m instead of 10 m"): the file's own fade
    assert SM.RADIUS_M == 40.0 and SM.FADE_M == (36.0, 40.0) and SM.SHELL_FROM_M == 35.0 and sm["fade_m"] == [36.0, 40.0]   # 1.1.0 (20 m, 18-20, 17 before)
    import json as _json
    rec_ = _json.loads((out / "Sol0091_S003D0010_station_mesh.json").read_text())
    rec_.pop("fade_m")
    (out / "Sol0091_S003D0010_station_mesh.json").write_text(_json.dumps(rec_))
    assert web.station_mesh(out, tmp_path, pano)["fade_m"] == [8.0, 10.0]      # a file of before 0.99.39: its 10 m mesh
    assert web.TERRAIN_3D == ("terrain3d", "3D terrain and rover")
    src = (SS.__file__)
    page = (__import__("pathlib").Path(src).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "showRover(sm, { normals: nmView, distance: dView," in page and "holdNearPivot" in page


def test_single_sites_skips_stations_whose_block_is_not_aligned(tmp_path, capsys):
    """0.99.28 (Christian, 18 Nov 2026: "The next ods should use the post freeze blocks. Skip an ods site if the block
    has not aligned yet")."""
    import argparse
    from rover_photogrammetry.ibr import single_sites as SS
    from rover_photogrammetry.waypoints.sites import load_site_table
    cfg = {"stations": {"A": {"work": "m_a", "station": "3_10"}, "B": {"work": "m_b", "station": "3_11"}}}
    cfgf = tmp_path / "ss.json"
    cfgf.write_text(json.dumps(cfg))
    (tmp_path / "m_a" / "colmap").mkdir(parents=True)
    (tmp_path / "m_a" / "colmap" / "run_done.json").write_text("{}")
    (tmp_path / "m_b" / "colmap").mkdir(parents=True)
    assert SS.block_aligned(tmp_path / "m_a") and not SS.block_aligned(tmp_path / "m_b")
    p = argparse.ArgumentParser()
    SS.add_parser(p.add_subparsers(dest="cmd"))
    a = p.parse_args(["single-sites", "--config", str(cfgf), "--root", str(tmp_path), "--dry-run", "A", "B"])
    assert SS.cmd_single_sites(a) == 0
    out = capsys.readouterr().out
    assert "B skipped - its block" in out and "1 station(s) to run, 1 skipped" in out and "A: " in out
    a = p.parse_args(["single-sites", "--config", str(cfgf), "--root", str(tmp_path), "--dry-run", "--any-block", "A", "B"])
    SS.cmd_single_sites(a)
    assert "skipped - its block" not in capsys.readouterr().out


def test_sol121_seitah_station_in_the_list():
    """0.99.30 (Christian, 18 Nov 2026: "Add the sol 121 location to the ods list. Use the eod images with the one mid
    drive imaging for context")."""
    import json
    from pathlib import Path
    from rover_photogrammetry.ibr import single_sites as SS
    cfg = json.loads((Path(SS.__file__).parents[1] / "data" / "single_sites.json").read_text(encoding="utf-8"))
    st = cfg["stations"]["Sol0116"]
    assert st["station"] == "4_1250" and len(st["frames"]["images"]) == 11 and all("N0041250" in n for n in st["frames"]["images"])
    assert len(st["context"]) == 2 and all("N0041206NCAM00310" in n for n in st["context"])
    run = SS.plan(cfg, "/tmp/root", labels=["Sol0116"])[0]
    ods = [c for c in run["commands"] if c["step"] == "ods"]
    assert ods and all("--context-images" in c["argv"] for c in ods) and run["work"].endswith("seitah_overlook_zcam")


def test_fifth_mode_surface_to_the_horizon_one_texture(tmp_path):
    """0.99.32 (Christian, 18 Nov 2026: "expanding the mesh to the horizon with a low poly mesh ... continuous from below
    the rover to infinity ... the horizon which lies on a circle about 90% of the max size of circle that will fit in the
    square. Beyond that horizon circle, the uv ... goes to the sky"; "The 3d model rover should be a separate mesh and
    texture from the terrain, but both can be bundled in the same glb file"; "Build this as a fifth viewing mode")."""
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM, rover_surface as RS, web
    proj, rec, st, sc = _scene(tmp_path)
    src = O.station_sources(proj, rec, st, scale=1.0)
    C = np.asarray(st.pivot) + [0, 0, 0.5]
    sh = SM.horizon_shell(sc, C, st.pivot, st.up, st.north, st.east, az_step_deg=2.0, step_deg=1.0)
    r = np.linalg.norm(sh["V"] - C, axis=1)
    assert np.isclose(r.max(), SM.DOME_M) and (r > 0.99 * SM.DOME_M).sum() > 100           # the sky, at the dome
    hd = np.hypot(*(sh["V"][:, :2] - np.asarray(st.pivot)[:2]).T)
    assert hd[sh["F"]].max(axis=1).min() >= SM.SHELL_FROM_M - 1e-3                           # nothing of it under the rover
    assert 94.9 < np.degrees(sh["knee"]) < 97.0                                              # flat ground: 5 deg above the horizontal at least (0.99.41; 10 before)
    first, last = sh["V"][sh["F"][:10]].reshape(-1, 3), sh["V"][sh["F"][-10:]].reshape(-1, 3)
    # the far rings first, the nearest (1.1.0: the shell from SHELL_FROM_M, 35 m - 17 m before) last
    assert np.linalg.norm(first - C, axis=1).min() > 0.99 * SM.DOME_M and np.linalg.norm(last - C, axis=1).min() < SM.SHELL_FROM_M + 1.0
    tp = SM.terrain_part(sc, src, st, size=1024, target=8000, full=True)
    rr = tp["record"]
    assert rr["full"] and rr["horizon_frac"] == 0.97 and rr["shell"]["triangles"] == len(tp["shell"]["F"]) and rr["fade_m"] == [36.0, 40.0]
    rpx = 1024 / 2 - SM.GUTTER_PX - 2
    rho = np.hypot(tp["shell"]["uv"][:, 0] - 0.5, tp["shell"]["uv"][:, 1] - 0.5) * 1024
    assert rho.max() <= rpx + 1e-3 and (rho > 0.97 * rpx + 1).any()                          # the sky beyond the 97 % circle
    ground = np.linalg.norm(tp["shell"]["V"] - C, axis=1) < 0.5 * SM.DOME_M
    assert rho[ground].max() <= 0.97 * rpx + 1e-3                                            # the terrain inside it
    rho_in = np.hypot(tp["uv"][:, 0] - 0.5, tp["uv"][:, 1] - 0.5) * 1024
    assert np.isfinite(tp["texture"]).all() and tp["texture"].shape == (1024, 1024, 3)
    # 0.99.41: the sky and the unused texels white; the ground not
    w = tp["white"]
    assert w.shape == (1024, 1024) and w.any() and not w[512, 512] and rr["white_texels"] == int(w.sum()) > 0
    assert not w[512, 1023]                                     # 0.99.51: the band about the disc takes its colors
    # the map and its inverse agree across the knee
    knee = (np.radians(rr["skyline_deg"] + 90.0), 0.97)
    rows, cols = np.array([100, 512, 900, 30]), np.array([512, 300, 700, 512])
    d, _ = SM.disc_dirs(rows, cols, 1024, rpx, np.pi, st.up, st.north, st.east, knee=knee)
    uv = SM.disc_uv(C + 5 * d, C, 1024, rpx, np.pi, st.up, st.north, st.east, knee=knee)
    assert np.allclose(uv[:, 0] * 1024, cols + 0.5, atol=1e-6) and np.allclose(uv[:, 1] * 1024, rows + 0.5, atol=1e-6)
    to8 = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    rp = SM.rover_part(sc, src, st, size=256)
    (tmp_path / "st" / "with_rover").mkdir(parents=True)
    SM.write_part(tmp_path / "st", "S1", "scape", tp, st, to8)
    SM.write_part(tmp_path / "st" / "with_rover", "S1", "rover", rp, st, to8)
    out = SM.assemble_scape(tmp_path / "st")
    assert out["file"] == "S1_station_scape.glb" and SM.assemble(tmp_path / "st") is None
    doc, _ = RS.read_glb((tmp_path / "st" / out["file"]).read_bytes())
    assert [m["name"] for m in doc["meshes"]] == ["terrain", "horizon", "rover"] and len(doc["images"]) == 2
    tex = [doc["materials"][m["primitives"][0]["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"] for m in doc["meshes"]]
    assert tex[0] == tex[1] != tex[2]                                 # terrain and horizon on one texture, the rover on its own
    assert doc["asset"]["extras"]["station_scape"]["fade_m"] == [36.0, 40.0]   # 1.1.0 (18-20 m from 0.99.39, 8-10 m before)
    pano = tmp_path / "panos"
    pano.mkdir()
    sc5 = web.station_scape(tmp_path / "st", tmp_path, pano)
    assert sc5["whole"] and sc5["file"] == "panos/S1_station_scape.glb" and sc5["dome_m"] == SM.DOME_M and web.SCAPE_3D[0] == "scape3d"
    # 0.99.33 (Christian, 18 Nov 2026: "Build a simple skid steering option. Call it a sixth mode. It will be ride along")
    assert sc5["parts"] == ["terrain", "rover"] and web.DRIVE_3D == ("drive3d", "Drive the rover (simulation)")
    dv = web.drive_settings()
    assert dv["track_m"] == 2.3 and dv["speed_m_s"] == 0.25 and dv["limit_m"] == 15.0 and len(dv["wheels_fwd_m"]) == 3
    assert abs(dv["pivot_fwd_right_m"][0] - 0.80) < 0.01 and abs(dv["pivot_fwd_right_m"][1] - 0.56) < 0.01      # the mast: ahead and right of the center
    import pathlib
    page = (pathlib.Path(web.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    for s in ("function driveStep", "(vr - vl) * DRIVE.speed / DRIVE.track", "length() <= 1.0", "rs.drive && rs.whole", "driveKeys"):
        assert s in page, s


def test_viewer_has_the_screen_eye_movement_the_fade_and_every_mesh():
    """0.99.32 (Christian: "Add the off pivot motion, swaying, and the cursor directed motion. Add fading at the end of
    the terrain mesh")."""
    import pathlib
    from rover_photogrammetry.ibr import single_sites as SS
    page = (pathlib.Path(SS.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    # 0.99.38 (Christian: "remove the swaying"): no sway; 0.99.39 (Christian: "the curser should move 5 cm")
    assert "SWAY_M" not in page and "swayGain" not in page
    for s in ("NECK_M = 0.15", "HOVER_M = 0.10", "half = 20.5", "limit: 15.0,", "'dcs color': 'decor. stretch'", "'raw color': 'original color'", "smoothstep(fade.x, fade.y, vR)", "NORMAL_FRAG", "skipRover", "O_PITCH_DEG = -30",
              "for (const me of doc.meshes)", "wholeScene", "m.userData.kind === 'rover'"):
        assert s in page, s
    assert "doc.meshes[0].primitives" not in page


def test_viewer_terrain_modes_rover_button_and_hidden_drive():
    """0.99.40 (Christian, 19 Nov 2026: "change the mode banner to be just for the terrain ... the rover is just visible
    or not ... Move drive mode to a steering wheel icon above the rover show/hide button. That is experimental and
    should be hidden ... The full 3d terrain model does not need the ods")."""
    import pathlib
    from rover_photogrammetry.ibr import single_sites as SS
    page = (pathlib.Path(SS.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    for s in ("['stereo', 'Stereo'], ['full', 'Full 3D']", "const MENU_TITLES = {station: 'Stations:', variant: 'View Mode:', view: 'Color:', eye: 'Eye:'};",
              "d.style.display = vs.some(q => q.key === 'drive3d')", 'id="driveBtn"',
              "stickTurn += Math.sign(x)", "Math.min(1, stickL + tt)), Math.max(-1, Math.min(1, stickR - tt))",
              "} else if (Math.abs(x) > STICK_DEAD) {", "$('driveBtn').onclick = driveToggle;",
              "if (isWhole(vr)) return null;", "if (!whole) {", "rk !== 'no-rover'", "roverOn = true, roverId = 0",
              "c.addEventListener('squeezestart', () => roverToggle());", "session.end(); return;",
              "grip: rover on / off   |   hold Y: leave VR", 'id="driveBeta"', "if (down && !bDone && now - bDown > HOLD_B_MS) { bDone = true; driveByHold(); }",
              "outlineWidth: 0.14, spacing: 0.12", "az, SKY_WORDS_EL_DEG, 40, 10.5", "const SKY_WORDS_EL_DEG = 10;", "const on = welcome.visible || infoPanel.visible;",
              "#title { font-weight: 600; margin-right: 6px; color: #fff; }", "#bar button#home, #compass button#faceO { color: #ff9500; }",
              "const MAP_ORANGE = '#ff9500';", "#nav button#roverBtn { color: #ff9500; }", "#nav button#roverBtn.on { color: #fff; border-color: #555; }",
              "noHorizon: true", "skipHorizon: isMain && !!rs.noHorizon",
              "function stereoOrFull()", "pick(p, to, 'standard');", "const DIST_FRAG", "canSwap(sm, skinUrl) ? swapSkin(skinUrl, shellUrl)", "sk[k] || /^normal/.test(k) || k === 'range log' || k === 'distance map'", "if (id !== swapId || rid !== roverId) { bmp.close(); return undefined; }",
              "B: stereo / full 3D"):
        assert s in page, s
    nav = page[page.index('<div id="nav">'):page.index('<div id="msg">')]
    assert nav.index('id="driveBtn"') < nav.index('id="roverBtn"') and "#nav button#driveBtn { position: absolute;" in page
    assert "lastRoverKey" not in page and "grip: rover on, off, 3D, 3D terrain" not in page
    drive = page[page.index("if (DRIVE.on) {                                              // 0.99.33"):page.index("const x = gp.axes.length >= 4")]
    assert "continue;" not in drive                               # in the drive the sticks still turn the view
    # 1.0.5 (Christian, 22 Nov 2026: "Move the beta icon to the right side of the drive mode button. Enter it by
    # holding B"): the label right of the wheel; B held starts the drive (keys and the right controller), a short
    # press is still stereo / full 3D; the stick's click no longer starts it
    assert "#driveBeta { position: absolute; left: calc(100% + 6px);" in page and "pressed(src, 3)" not in page
    assert "if (!bKey.done) stereoOrFull();" in page and "if (!down && bDown) { if (!bDone) stereoOrFull(); bDown = 0; }" in page
    assert "hold B: drive (beta)" in page and "stick click: drive" not in page
    # Christian, 22 Nov 2026: "From the viewer, let's remove or hide all sites that don't have full-3d models"
    assert "const with3d = panos.filter(p => p.welcome || variants(p).some(q => q.key === 'scape3d'));" in page
    assert "get('all') !== '1'" in page and "if (with3d.some(p => !p.welcome)) panos = with3d;" in page


def test_station_mesh_textures_kept_in_16_bits_and_retoned_as_the_panoramas(tmp_path):
    """0.99.40 (Christian, 19 Nov 2026: "the ...mesh_terrain.jpg and full 3D texture should be made projected as 16-bit
    images and converted to 8-bit the same way as the ods"): the 16-bit texture beside the .jpg, and the .jpg made
    again from it by the panoramas' conversion."""
    from types import SimpleNamespace as NS
    import cv2
    from rover_photogrammetry.ibr import station_mesh as SM
    from rover_photogrammetry.ibr.linear16 import tone_pipeline
    rng = np.random.default_rng(0)
    tex = (rng.random((64, 64, 3)) * 300.0).astype(np.float32)          # linear, 8-bit units
    k16 = 64.0 * 0.8
    to16 = lambda rgb: np.clip(np.rint(rgb * k16), 0, 65535).astype(np.uint16)                       # noqa: E731
    to8 = lambda rgb: np.clip(np.rint(tone_pipeline(np.clip(np.rint(rgb * k16), 0, 65535) / k16)), 0, 255).astype(np.uint8)   # noqa: E731
    part = {"texture": tex, "V": np.zeros((3, 3)), "F": np.array([[0, 1, 2]]), "uv": np.zeros((3, 2)), "record": {}}
    st = NS(pivot=(0, 0, 0), east=(1, 0, 0), up=(0, 0, 1), north=(0, 1, 0))
    rec = SM.write_part(tmp_path, "S", "terrain", part, st, to8, to16)
    f16 = tmp_path / "S_station_mesh_terrain_16.png"
    assert f16.is_file() and "S_station_mesh_terrain_16.png" in rec["files"]
    a = cv2.imread(str(f16), cv2.IMREAD_UNCHANGED)
    assert a.dtype == np.uint16 and np.array_equal(a[..., ::-1], to16(tex))
    before = cv2.imread(str(tmp_path / "S_station_mesh_terrain.jpg"))
    (tmp_path / "S_station_mesh_terrain.jpg").unlink()
    done = SM.retone_textures(tmp_path, lambda b: np.rint(tone_pipeline(b / k16)).astype(np.uint8))
    after = cv2.imread(str(tmp_path / "S_station_mesh_terrain.jpg"))
    assert done == ["S_station_mesh_terrain.jpg"] and np.abs(after.astype(int) - before.astype(int)).mean() < 1.0
    assert SM.write_part(tmp_path, "T", "scape", dict(part, shell=None), st, to8)["files"] == ["T_station_scape_terrain.npz", "T_station_scape_terrain.jpg"]
    import inspect
    from rover_photogrammetry.ibr import linear16
    assert "retone_textures(out" in inspect.getsource(linear16.retone)


def test_full_3d_texture_color_skins_and_their_listing(tmp_path):
    """0.99.41 (Christian, 19 Nov 2026: "The different color skins for the terrain should be visible in both modes.
    this means they should be rendered as in the full 3d projection too"): the skins of the 16-bit full 3D texture
    with the station's parameters, white kept white; web.station_scape lists them."""
    import cv2
    import json as _json
    from rover_photogrammetry.ibr import station_mesh as SM, web
    rng = np.random.default_rng(1)
    a = (rng.random((256, 256, 3)) * 9000 + 1000).astype(np.uint16)
    a[:20] = 65535                                                  # the white sky
    stem = "S_station_scape_terrain"
    cv2.imwrite(str(tmp_path / (stem + "_16.png")), a)
    cv2.imwrite(str(tmp_path / (stem + ".jpg")), (a // 257).astype(np.uint8))
    (tmp_path / (stem + ".json")).write_text(_json.dumps({"texels_per_deg": 10.0}))
    (tmp_path / "ods.json").write_text(_json.dumps({"linear16": {"exposure16": 1.0, "white_balance": [1.1, 1.0, 1.4]}}))
    lv = tmp_path / "tone_levels.json"
    lv.write_text(_json.dumps({"enhanced_gamma_stretch_s_levels": [150.0, 20.0, 200.0, 100.0], "enhanced_channel_levels_v4": [20.0, 20.0, 20.0, 200.0, 200.0, 200.0, 1.5],
                               "color_products_parameters_v2": {"white_linear_8bit_units": 255.0,
                                   "tone": {"base_median_log": -1.0, "base_compression": 0.5, "display_median": 0.3},
                                   "dcs": {"mean_bgr": [0.5, 0.5, 0.5], "matrix_bgr": np.eye(3).tolist()}}}))
    got = SM.write_skins(tmp_path, lv)
    assert set(got) == {"enhanced local", "raw color", "dcs color"}          # 4 Dec 2026: no enhanced tone
    for f in got.values():
        v = cv2.imread(str(tmp_path / f))
        assert v.shape == (256, 256, 3) and v[:12].min() >= 245 and v[40:].std() > 1      # white stays white (JPEG)
    (tmp_path / "S_station_scape.glb").write_bytes(b"glTF")
    (tmp_path / "S_station_scape.json").write_text(_json.dumps({"triangles": 3, "fade_m": [18, 20]}))
    pano = tmp_path / "panos"
    pano.mkdir()
    sc = web.station_scape(tmp_path, tmp_path, pano)
    assert sc["skins"]["dcs color"] == "panos/S_station_scape_terrain_dcs.jpg" and (pano / "S_station_scape_terrain_dcs.jpg").is_file()
    lv.write_text("{}")                                             # no parameters yet: the original color only
    assert set(SM.write_skins(tmp_path, lv)) == {"raw color"}


def test_sky_texels_keep_the_far_hills():
    """0.99.42: the far texels are the sky and the hills beyond the mesh - only the bright ones joined to the zenith
    are sky."""
    from rover_photogrammetry.ibr import station_mesh as SM
    S, rpx, knee = 512, 250.0, (np.radians(95.0), 0.97)
    ax = np.arange(S) + 0.5 - S / 2
    rho = np.hypot(ax[None, :], ax[:, None])
    in_disc = rho <= rpx
    far = in_disc & (rho > 200)
    rgb = np.full((S, S, 3), 60.0, np.float32)                     # the ground
    rgb[far] = 240.0                                               # the sky ...
    hill = far & (rho < 215) & (ax[None, :] > 0)                   # ... and a dark hill on the east half, beyond the mesh
    rgb[hill] = 70.0
    have = in_disc.copy()
    have[far & ~hill & (ax[:, None] > 150)] = False                # a part of the sky no frame colored
    sky = SM.sky_texels(rgb, far, have, in_disc, S, rpx, knee)
    assert not sky[hill].any() and not sky[in_disc & ~far].any()
    assert sky[far & ~hill].mean() > 0.999
    assert "surfState.drive !== !!(sm.drive && sm.whole)" in (__import__("pathlib").Path(SM.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")


def test_zcam_companions_follow_their_navcam_station_and_block_cameras(tmp_path, monkeypatch):
    """0.99.43 (Christian, 19 Nov 2026: "for stations with Z34 present ... render those z34 versions right after the ncam
    versions" - "for every site from which we have a z34 360"; "the whole block depth should use all the ecams, low to
    high res and fuse them together in one mesh")."""
    import copy
    from rover_photogrammetry.ibr import single_sites as SS
    cfg = copy.deepcopy(SS.load_config())
    lab = "Sol0461"
    z = [f"ZL0_0466_07083{i:05d}_000RAD_N0260630ZCAM08500_0340LMJ01.png" for i in range(40)]
    z += [f"ZL0_0470_07090{i:05d}_000RAD_N0260630ZCAM08501_0340LMJ01.png" for i in range(10)]      # too few: no 360
    z += [f"ZL0_0466_07083{i:05d}_000RAD_N0260850ZCAM08500_1100LMJ01.png" for i in range(50)]      # 110 mm: not 34
    monkeypatch.setattr(SS, "block_aligned", lambda w: "pico" not in str(w))
    pairs = SS.zcam_companions(cfg, tmp_path, names_of=lambda work: z if "rockytop" in str(work) else [])
    assert "Sol1308" in cfg["_zcam_pending"]            # 0.99.44: its Mastcam-Z block is not aligned yet
    zlab = "Sol0466_Z34"
    assert pairs[lab] == zlab and pairs["Sol0686"] == "Sol0690_Z34"           # the config's own pair
    assert "Sol0474" not in pairs
    st = cfg["stations"][zlab]
    assert SS.is_zcam_station(st) and st["work"].endswith("rockytop_zcam") and st["ods_args"][:4] == ["--cameras", "Z", "--sols", "466"]
    assert "N?F_*_N0260630NCAM*.png" in st["context"] and SS.viewer_name(st, zlab).endswith("(zcam)")
    oa = st["ods_args"]                                            # 0.99.46: the 34 mm frames of that sol named, both eyes
    assert oa[oa.index("--images") + 1:] == sorted(n for n in z if n.startswith("ZL0_0466") and "_0340" in n)
    runs = SS.plan(cfg, tmp_path, labels=[lab, "Sol0474"], companions=pairs, block_cameras="NF", terrain="block")
    assert [r["label"] for r in runs] == [lab, zlab, "Sol0474"]
    assert not any(c["step"] == "depthmaps" for c in runs[1]["commands"])
    zods = next(c["argv"] for c in runs[1]["commands"] if c["step"] == "ods")
    assert "--images" in zods and "--sols" in zods
    dense = next(c["argv"] for c in runs[0]["commands"] if c["step"] == "dense")
    mesh = next(c["argv"] for c in runs[0]["commands"] if c["step"] == "mesh")
    assert dense[dense.index("--block-cameras") + 1] == "NF" and "--block-images" not in dense      # --terrain block: not the named set
    assert mesh[mesh.index("--points") + 1].endswith(str(__import__("pathlib").Path("colmap") / "dense_block_FN" / "fused.ply"))
    plain = SS.plan(cfg, tmp_path, labels=[lab])
    d0 = next(c["argv"] for c in plain[0]["commands"] if c["step"] == "dense")
    assert "--block-cameras" not in d0 and "--block-name" in d0                                     # the config's own, unchanged


def test_zcam_360_over_two_sols_uses_both(tmp_path, monkeypatch):
    """0.99.47 (Christian, 19 Nov 2026: "For both examples, use both sols so that it has a full 360" - Rochette 181 and
    182, Wildcat Ridge 518 and 530; "Add sol 72 to the site list")."""
    import copy
    from rover_photogrammetry.ibr import single_sites as SS
    cfg = copy.deepcopy(SS.load_config())
    assert cfg["zcam_sols"]["S007D0000"] == [181, 182] and cfg["zcam_sols"]["S026D1222"] == [518, 530]
    z = []
    for sol, n in ((181, 47), (182, 48)):
        z += [f"Z{e}0_{sol:04d}_06830{i:05d}_000RAD_N0070000ZCAM08{sol:03d}_0340LMJ01.png" for i in range(n) for e in "LR"]
    for sol, n in ((518, 63), (520, 12), (530, 47)):
        z += [f"Z{e}0_{sol:04d}_07300{i:05d}_000RAD_N0261222ZCAM08{sol:03d}_0340LMJ01.png" for i in range(n) for e in "LR"]
    monkeypatch.setattr(SS, "block_aligned", lambda w: True)
    pairs = SS.zcam_companions(cfg, tmp_path, names_of=lambda work: z)
    ro, wi = pairs["Sol0180"], pairs["Sol0502"]
    assert ro == "Sol0181_Z34" and wi == "Sol0518_Z34"
    for lab, sols, n in ((ro, ["181", "182"], 2 * 95), (wi, ["518", "530"], 2 * 110)):
        oa = cfg["stations"][lab]["ods_args"]
        assert oa[oa.index("--sols") + 1:oa.index("--zcam-scale")] == sols
        imgs = oa[oa.index("--images") + 1:]
        assert len(imgs) == n and sorted({x[4:8] for x in imgs}) == [s.zfill(4) for s in sols]   # sol 520 left out
    st = cfg["stations"]["Sol0072"]
    assert st["station"] == "3_2346" and len(st["frames"]["images"]) == 10
    labs = SS.sol_order(list(cfg["stations"]))
    assert labs.index("Sol0072") < labs.index("Sol0073")


def test_skip_done_leaves_out_stations_already_made(tmp_path):
    """0.99.47 (Christian, 19 Nov 2026: "recolor_rpv.bat should skip sites already processed"): any code version."""
    import json
    from rover_photogrammetry.ibr import single_sites as SS
    run = {"label": "Sol0009", "out": str(tmp_path / "Sol0009"), "variants": ["rover", "masked"],
           "commands": [{"step": "ods", "variant": "rover", "argv": []}]}
    assert not SS.station_done(run)
    code = SS.code_key()
    for sub in ("with_rover", ""):
        d = tmp_path / "Sol0009" / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "step_ods.json").write_text(json.dumps({"key": "old", "exit": 0, "code": code, "finished": "2026-11-19T18:24:54"}))
    assert not SS.station_done(run)                                # no ods.json in the folders yet
    for sub in ("with_rover", ""):
        (tmp_path / "Sol0009" / sub / "ods.json").write_text("{}")
    assert SS.station_done(run)
    (tmp_path / "Sol0009" / "step_ods.json").write_text(json.dumps({"key": "x", "exit": 0, "code": "other"}))
    assert not SS.station_done(run)                                # 0.99.51: made by other code: made again
    (tmp_path / "Sol0009" / "step_ods.json").write_text(json.dumps({"key": "x", "exit": 1, "code": code}))
    assert not SS.station_done(run)                                # the masked one failed: made again


def test_wait_for_blocks_runs_what_comes_in_and_stops(tmp_path, monkeypatch):
    """0.99.44 (Christian, 19 Nov 2026: "run only on aligned blocks. Skip a bock if it doesn't exist and come back to it
    later. When there are no more stations to run, then stop")."""
    from types import SimpleNamespace as NS
    from rover_photogrammetry.ibr import single_sites as SS
    calls = []

    def one(a):
        calls.append(set(a._skip))
        n = len(calls)
        a._ran = ["A"] if n == 1 else ["B"] if n == 3 else []
        a._late = ["B"] if n < 3 else []
        return 0
    monkeypatch.setattr(SS, "_single_sites_pass", one)
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = SS.cmd_single_sites(NS(wait_for_blocks=36.0, poll_min=15.0, dry_run=False, any_block=False))
    assert out == 0 and calls == [set(), {"A"}, {"A"}]
    calls.clear()
    monkeypatch.setattr(SS, "_single_sites_pass", lambda a: (calls.append(1), setattr(a, "_ran", []), setattr(a, "_late", ["B"]), 0)[-1])
    assert SS.cmd_single_sites(NS(wait_for_blocks=0.0, poll_min=15.0, dry_run=False, any_block=False)) == 0 and len(calls) == 1


def test_stations_in_sol_order_butler_z34_and_rose_river_falls():
    """0.99.46 (Christian, 19 Nov 2026: "put the single sites in sol order. add Sol0011_S003D0000 and a _Z34 for every
    z34 360"; "use rose river falls instead")."""
    from rover_photogrammetry.ibr import single_sites as SS
    cfg = SS.load_config()
    runs = SS.plan(cfg, "/r", labels=None)
    labs = [r["label"] for r in runs]
    sols = [int(l[3:7]) for l in labs]
    assert sols == sorted(sols) and labs[0] == "Sol0009"
    runs = SS.plan(cfg, "/r", labels=SS.sol_order(list(cfg["stations"])), companions={"Sol0009": "Sol0011_Z34"})
    labs = [r["label"] for r in runs]
    assert labs[:2] == ["Sol0009", "Sol0011_Z34"]
    z = next(c["argv"] for c in runs[1]["commands"] if c["step"] == "ods")
    # 1.1.4.dev12 (Christian, 12 Dec 2026: "make sure zcam uses all the zcam images"): every Mastcam-Z frame at the
    # place, any sol or zoom
    assert z[z.index("--images") + 1] == "Z?0_*" and "--sols" not in z
    assert not any(c["step"] == "depthmaps" for c in runs[1]["commands"])
    assert cfg["stations"]["Sol0449"]["work"] == "mars2020_sol_0449_rose_river_falls_zcam"
    import json as _json
    from rover_photogrammetry.waypoints.sites import load_site_table
    g = load_site_table().get("groups") or _json.loads((__import__("pathlib").Path(SS.__file__).resolve().parents[1] / "data" / "sites.json").read_text())["groups"]
    assert "rose_river_falls" in g["zcam_consensus"] and "knob_mountain_large" not in g["zcam_consensus"]


def test_fusion_is_reused_after_a_restart(tmp_path):
    """0.99.47 (Christian, 19 Nov 2026: "Will it need to redo that if I stop it?"): the fused cloud of unchanged stereo
    maps and options is not made again (a new fused.ply made the station's mesh, maps and panoramas again)."""
    import os
    from types import SimpleNamespace as NS
    from rover_photogrammetry import cli
    from rover_photogrammetry.sfm.dense import STEREO_RECORD
    ws = tmp_path / "dense_block_FN"
    (ws / "stereo").mkdir(parents=True)
    (ws / "stereo" / STEREO_RECORD).write_text('{"options": {}}')
    a = NS(keep_rover=False)
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # no cloud
    (ws / "fused.ply").write_bytes(b"ply\n" + b"0" * 100)
    (ws / "mppp_dense_run.json").write_text('{"steps": {"stereo": {}, "fusion": {"points": 5}}}')
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # 0.99.51: a cloud without its record: fused again
    cli._fusion_record(ws, {}, {}, 0, a, write=True)
    assert cli._fusion_cached(ws, {}, {}, 0, a)
    assert not cli._fusion_cached(ws, {}, {"min_num_pixels": 3}, 0, a)   # other fusion options
    (ws / "stereo" / STEREO_RECORD).write_text('{"options": {"x": 1}}')
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # other stereo maps
    (ws / "stereo" / STEREO_RECORD).write_text('{"options": {}}')
    os.utime(ws / "fused.ply", (1, 1))
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # not the file that fusion wrote



def test_fusion_key_is_the_dense_code(tmp_path, monkeypatch):
    """1.0 (the 0.99.52 note: "The fusion is redone on every code change, because the record carries code_key ...
    limit the fusion's key to sfm/dense.py"): a change to the station steps' code does not fuse again; the clouds of
    0.99.51 to 0.99.53 (their record holds the station code key) and of 0.99.52's dense.py are kept for a single
    fusion - 1.0's loose fusion is 0.99.52's; a two-pass fusion (rpp dense --two-pass-fusion) fuses them again."""
    import json
    from types import SimpleNamespace as NS
    from rover_photogrammetry import cli
    from rover_photogrammetry.ibr import single_sites as SS
    from rover_photogrammetry.sfm.dense import STEREO_RECORD
    ws = tmp_path / "dense_block_FN"
    (ws / "stereo").mkdir(parents=True)
    (ws / "stereo" / STEREO_RECORD).write_text('{"options": {}}')
    (ws / "fused.ply").write_bytes(b"ply\n" + b"0" * 100)
    a = NS(keep_rover=False)
    cli._fusion_record(ws, {}, {}, 0, a, write=True)
    rec = json.loads((ws / cli.FUSION_RECORD).read_text())
    assert rec["code"] == cli.fusion_code() != SS.code_key()
    assert cli.fusion_code() != cli.DENSE_CODE_0P99                  # 1.0's dense.py has more in it
    for old in cli.LOOSE_FUSION_CODES:                               # a record written by 0.99.51 to 0.99.53
        (ws / cli.FUSION_RECORD).write_text(json.dumps(dict(rec, code=old)))
        assert cli._fusion_cached(ws, {}, {}, 0, a), old             # the same single fusion: kept
        a2 = NS(keep_rover=False, _fusion_strict={"min_num_pixels": 4})
        assert not cli._fusion_cached(ws, {}, {}, 0, a2), old        # the two-pass fusion: fused again
    (ws / cli.FUSION_RECORD).write_text(json.dumps(dict(rec, code="ffffffffffffffff")))
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # another code
    (ws / cli.FUSION_RECORD).write_text(json.dumps(dict(rec, code="0123456789abcdef")))
    assert not cli._fusion_cached(ws, {}, {}, 0, a)                 # a cloud of some other dense.py


def test_a_station_takes_the_block_of_its_own_site(tmp_path):
    """1.2.1.dev11 (Sol1155_Z48, 22 Dec 2026): two blocks hold the station's Mastcam-Z frames; the other one comes first in the alphabet,
    here with more of them.  Without a block of its own site that has the frames: the one with the most, as before."""
    import json
    from rover_photogrammetry.ibr import single_sites as SS
    z = [f"Z{e}0_1155_07694680{k:02d}_818RAD_N0522644ZCAM09193_0480LMA01.png" for k in range(4) for e in "LR"]
    def block(name, names):
        (tmp_path / name / "colmap").mkdir(parents=True)
        (tmp_path / name / "colmap" / "project.json").write_text(json.dumps({"images": [{"name": n} for n in names]}))
    block("mars2020_sol_0009_rover_deck_zcam", z)
    block("mars2020_sol_1145_overlook_mountain_zcam", z[:6])
    block("mars2020_sol_1451_bell_island", ["NLF_1451_0800000000_000RAD_N0600000NCAM00301_0A0295J01.png"])
    st = {"site": "overlook_mountain", "work": "mars2020_sol_1150_overlook_mountain_zcam", "station": "52_2644",
          "ods_args": ["--cameras", "Z", "--sols", "1155"]}
    assert SS.block_folder(st, tmp_path).name == "mars2020_sol_1145_overlook_mountain_zcam"
    assert SS.block_folder(dict(st, site="bell_island"), tmp_path).name == "mars2020_sol_0009_rover_deck_zcam"      # its own has none
    assert SS.block_folder({k: v for k, v in st.items() if k != "site"}, tmp_path).name == "mars2020_sol_0009_rover_deck_zcam"
    shipped = SS.load_config(None)["stations"]
    assert {shipped[k]["work"] for k in ("Sol1154", "Sol1155_Z48")} == {"mars2020_sol_1145_overlook_mountain_zcam"}


def test_freeze3_root_block_order_busy_and_recolor(tmp_path):
    """0.99.50 (Christian, 20 Nov 2026: "always runs rockytop first and then goes to the end of the mission and runs in
    reverse chronological order skipping any that has ran on v0p99 or newer"; "Add a flag for --recolor"; "run
    rockytop and others in parallel with the present rpv_products")."""
    import json, os, time
    from pathlib import Path
    from rover_photogrammetry.ibr import single_sites as SS
    root = tmp_path / "rover_blocks_f3"
    for b, names in (("mars2020_sol_0460_rockytop_zcam", ["NLF_0461_0707868000_000RAD_N0260630NCAM03461_0A0195J01.png",
                                                         "NRF_0461_0707868000_000RAD_N0260630NCAM03461_0A0195J01.png",
                                                         "ZL0_0484_0709000000_000RAD_N0261004ZCAM08484_0340LMJ01.png"]),
                     ("mars2020_sol_0072_chal_rocks_large_zcam", ["NLF_0461_0707868000_000RAD_N0260630NCAM00301_0A0295J01.png"])):
        (root / b / "colmap").mkdir(parents=True)
        (root / b / "colmap" / "project.json").write_text(json.dumps({"images": [{"name": n} for n in names]}))
        (root / b / "colmap" / "run_done.json").write_text("{}")
    st = {"site": "rockytop", "station": "26_630"}
    assert SS.block_folder(st, root).name == "mars2020_sol_0460_rockytop_zcam"     # no ..._rockytop Navcam block here
    assert SS.block_folder({"site": "rockytop", "station": "99_1"}, root).name == "mars2020_sol_0460_rockytop"   # no frames
    w = str(root / "mars2020_sol_0460_rockytop_zcam")
    runs = [{"label": lab, "work": wk, "out": str(tmp_path / "out" / lab), "variants": ["rover", "masked"], "commands": []}
            for lab, wk in (("Sol0009", "x/mars2020_sol_0001_butler_landing_zcam"), ("Sol0461", w),
                            ("Sol1955", "x/b"), ("Sol0477", w), ("Sol0484_S026D1004_Z34", w),
                            ("Sol0670", "x/c"), ("Sol0670_Z34", "x/c"))]
    order = [r["label"] for r in SS.run_order(runs, {"Sol0477": "Sol0484_S026D1004_Z34",
                                                     "Sol0670": "Sol0670_Z34"},
                                              first=["rockytop"], reverse=True)]
    assert order == ["Sol0461", "Sol0477", "Sol0484_S026D1004_Z34", "Sol1955",
                     "Sol0670", "Sol0670_Z34", "Sol0009"]
    order = [r["label"] for r in SS.run_order(runs, {"Sol0477": "Sol0484_S026D1004_Z34", "Sol0670": "Sol0670_Z34"},
                                              first=["rockytop", "oeb"], reverse=True)]     # 1.0.3: in the order given
    assert order == ["Sol0461", "Sol0477", "Sol0484_S026D1004_Z34", "Sol0009", "Sol1955", "Sol0670", "Sol0670_Z34"]
    assert SS._made_by_0p99({"rpp": "0.99.50"}) and not SS._made_by_0p99({"rpp": "0.98.31"})
    assert SS._made_by_0p99({"finished": "2026-11-19T18:24:54"}) and not SS._made_by_0p99({"finished": "2026-11-10T01:00:00"})
    r = runs[1]
    assert not SS.busy_elsewhere(r)
    Path(r["out"]).mkdir(parents=True)
    (Path(r["out"]) / "single_site_log.txt").write_text("rendering")
    assert SS.busy_elsewhere(r) and not SS.busy_elsewhere(r, mine={r["label"]})
    old = time.time() - SS.BUSY_S - 60
    os.utime(Path(r["out"]) / "single_site_log.txt", (old, old))
    assert not SS.busy_elsewhere(r)
    assert not SS.has_16bit(r)
    for sub in ("with_rover", ""):
        (Path(r["out"]) / sub).mkdir(parents=True, exist_ok=True)
        (Path(r["out"]) / sub / "Sol0461_ods_right_16.png").write_bytes(b"x")
    assert SS.has_16bit(r)
    assert not SS.freeze_alive(root)
    (root / "mppp_pipeline").mkdir()
    import datetime
    hb = datetime.datetime.now().isoformat(timespec="seconds")
    (root / "mppp_pipeline" / "freeze_status.json").write_text(json.dumps({"state": "running", "heartbeat": hb}))
    assert SS.freeze_alive(root)
    (root / "mppp_pipeline" / "freeze_status.json").write_text(json.dumps({"state": "done", "heartbeat": hb}))
    assert not SS.freeze_alive(root)


def test_small_hidden_patches_keep_the_disc_and_borders_take_their_colors():
    """0.99.51 (Christian, 20 Nov 2026: "could you warp the UV a little so that slightly occluded spots are included in
    the main texture as opposed to being put in the corners? Only larger and more continuous back faces should go to
    the corners"; borders "a neutral color with its surroundings so that jpg compress blurring does not bleed")."""
    import numpy as np
    from rover_photogrammetry.ibr import station_mesh as SM
    n = 6                                                       # a 6 x 6 grid of 0.1 m squares, 72 triangles
    xs, ys = np.meshgrid(np.arange(n + 1) * 0.1, np.arange(n + 1) * 0.1)
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    vid = lambda i, j: j * (n + 1) + i
    F = np.array([t for j in range(n) for i in range(n) for t in ((vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)),
                                                                  (vid(i, j), vid(i + 1, j + 1), vid(i, j + 1)))])
    area = np.full(len(F), 0.005)
    uv = V[:, :2] * 100.0                                       # the disc's coordinates: x, y in cm
    vis = np.ones(len(F), bool)
    mid = [k for k, (a, b, c) in enumerate(F) if all(0.2 - 1e-9 <= V[x, 0] <= 0.3 + 1e-9 and 0.2 - 1e-9 <= V[x, 1] <= 0.3 + 1e-9 for x in (a, b, c))]
    assert len(mid) == 2
    vis[mid] = False                                            # a small hidden square: 0.01 m2 > WARP_MAX_M2 at 0.005 each?
    uv2, vis2, rec = SM.warp_small_patches(V, F, uv.copy(), vis, area, max_m2=0.02)
    assert vis2.all() and rec["warped_patches"] == 1 and rec["warped_triangles"] == 2 and rec["inner_vertices"] == 0
    big = np.ones(len(F), bool)                                 # a 4 x 4 block hidden, 32 triangles = 0.16 m2: cells
    blk = [k for k, (a, b, c) in enumerate(F) if all(0.1 - 1e-9 <= V[x, 0] <= 0.5 + 1e-9 and 0.1 - 1e-9 <= V[x, 1] <= 0.5 + 1e-9 for x in (a, b, c))]
    big[blk] = False
    uv3, vis3, rec3 = SM.warp_small_patches(V, F, uv.copy(), big, area, max_m2=0.02)
    assert not vis3[blk].any() and rec3["warped_patches"] == 0
    uv4, vis4, rec4 = SM.warp_small_patches(V, F, uv.copy() * 0 + uv, big, area, max_m2=1.0)   # a large limit: warped,
    assert vis4.all() and rec4["inner_vertices"] == 9                                          # 3 x 3 inner vertices
    inner = [vid(i, j) for i in (2, 3, 4) for j in (2, 3, 4)]
    assert np.allclose(uv4[inner], uv[inner], atol=1e-6)        # harmonic on a regular grid: the plane itself
    rgb = np.zeros((64, 64, 3), np.float32)
    used = np.zeros((64, 64), bool)
    used[20:40, 20:40] = True
    rgb[used] = (100, 150, 200)
    far, k = SM.border_fill(rgb, used, border_px=8)
    assert k > 0 and np.allclose(rgb[18, 30], (100, 150, 200)) and far[0, 0] and not far[15, 30]


def test_unpublish_and_no_navcam(tmp_path):
    """0.99.51 (Christian, 20 Nov 2026: "Sol0362 should be taken down until it is regenerated"; its Navcam
    frames are no 360: only its Mastcam-Z version is made)."""
    import json
    from rover_photogrammetry.ibr import single_sites as SS
    (tmp_path / "panos.json").write_text(json.dumps({"panos": [{"id": "welcome"}, {"id": "Sol0362"}, {"id": "Sol0086"}]}))
    r = SS.unpublish(tmp_path, ["sol0362_s011d0108", "Sol9999_S000D0000"])
    assert r["removed"] == ["Sol0362"] and r["left"] == 2
    assert [p["id"] for p in json.loads((tmp_path / "panos.json").read_text())["panos"]] == ["welcome", "Sol0086"]
    cfg = SS.load_config()
    assert not cfg["stations"]["Sol0362"].get("no_navcam")        # 17 Dec 2026: made again for Sol0369_Z34's rover
    cfg["stations"]["Sol0362"]["no_navcam"] = True                # the rule itself still holds
    runs = SS.plan(cfg, tmp_path, labels=["Sol0362", "Sol0086"],
                   companions={"Sol0362": "Sol0086"})
    assert [r_["label"] for r_ in runs] == ["Sol0086"]


def test_two_runs_take_turns_by_station_locks(tmp_path):
    """0.99.53 (Christian, 20 Nov 2026: "relax the conflict control so that I can run more than one rpv products at once
    as long as they are not working on the same sites at the same time"): a station another process holds is skipped
    and named for later; the lock is the OS's, let go when its holder ends."""
    import subprocess, sys
    from pathlib import Path
    from rover_photogrammetry.ibr import single_sites as SS
    base = tmp_path / "Sol0009"
    base.mkdir()
    holder = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.path.insert(0, %r); "
                               "from rover_photogrammetry.ibr.single_sites import FileLock; l = FileLock(%r); l.acquire(); "
                               "print('held', flush=True); time.sleep(30)" % (str(Path(SS.__file__).parents[2]), str(base / SS.STATION_LOCK))],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        runs = [{"label": "Sol0009", "out": str(base), "work": str(tmp_path / "b"), "note": "",
                 "variants": ["masked"], "commands": []}]
        SS.run_all(runs, tmp_path)
        assert SS.BUSY_SKIPPED == ["Sol0009"]
        assert not SS.FileLock(base / SS.STATION_LOCK).acquire(blocking=False)
    finally:
        holder.kill(); holder.wait()
    lk = SS.FileLock(base / SS.STATION_LOCK)
    assert lk.acquire(blocking=False)                                  # the holder is gone: free again
    lk.release()
    SS.run_all(runs, tmp_path)
    assert SS.BUSY_SKIPPED == []


def _box_mesh(side=0.3, n=6):
    """A closed box of side ``side`` m, each face an n x n grid of quads (two triangles each), outward normals; the
    vertices repeated per face (as the rover model repeats them along its hard edges)."""
    V, F, N = [], [], []
    h = side / 2.0
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u, v = [(axis + 1) % 3, (axis + 2) % 3]
            base = len(V)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[axis] = sign * h
                    p[u] = -h + side * i / n
                    p[v] = -h + side * j / n
                    V.append(p)
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    b, c, d = a + 1, a + (n + 1), a + (n + 1) + 1
                    F += [[a, c, b], [b, c, d]]
                    nn = np.zeros(3)
                    nn[axis] = sign
                    N += [nn, nn]
    return np.asarray(V), np.asarray(F), np.asarray(N)


def test_rover_texture_charts_are_whole_faces_and_map_texels_to_their_triangles():
    """1.0 (Christian, 20 Nov 2026: "the mesh_rover texture should also have larger texture islands if possible"):
    the triangles of a flat face share one chart; a chart's corners map back to the triangles' vertices exactly; every
    chart texel's point lies on its triangle's plane; the charts do not overlap."""
    from rover_photogrammetry.ibr import station_mesh as SM
    V, F, N = _box_mesh()
    areas = np.full(len(F), 0.5 * (0.3 / 6) ** 2)
    cells = SM.layout_charts(V, F, N, areas, 256, reserved=[(0, 0, 4, 64)])
    assert cells["charts"] == 6 and len(cells["pos"]) == 6                  # one per face (432 triangles)
    assert len(np.unique(cells["chart_of"])) == 6
    S = 256
    for t in range(len(F)):                                                  # the corners map back exactly
        q = np.concatenate([cells["uv"][t] * S, np.ones((3, 1))], axis=1)
        assert np.allclose(q @ cells["tri_A"][t].T, V[F[t]], atol=1e-9)
    tm = cells["tri_map"]
    yy, xx = np.nonzero(tm >= 0)
    tt = tm[yy, xx]
    X = np.einsum("nij,nj->ni", cells["tri_A"][tt], np.stack([xx + 0.5, yy + 0.5, np.ones(len(xx))], 1))
    d = ((X - V[F[tt, 0]]) * N[tt]).sum(1)
    assert np.abs(d).max() < 1e-9                                            # on the triangle's own plane
    assert not (tm[0:64, 0:4] >= 0).any()                                    # the gray strip is left free
    occ = np.zeros((S, S), int)
    for (x, y), (w, h) in zip(cells["pos"], cells["wh"]):
        occ[y:y + h, x:x + w] += 1
    assert occ.max() == 1                                                    # the charts' rectangles do not overlap
    one = SM.layout_charts(V, F, N, areas, 256, max_deg=0.0)                 # the angle decides: within a face, 0 deg still joins
    assert one["charts"] == 6
    each = SM.layout_charts(V, F, N, areas, 256, max_m=0.01)                 # charts no larger than a triangle: one each
    assert each["charts"] == len(F)
    assert cells["texel_m"] < each["texel_m"]                                # fewer gutters: finer texels in the same square


def test_a_chart_that_folds_over_itself_is_split():
    from rover_photogrammetry.ibr import station_mesh as SM
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0.05], [-1, 0.5, 0]], float)
    F = np.array([[0, 1, 2], [1, 2, 3], [0, 2, 4]])
    n_b = np.cross(V[2] - V[1], V[3] - V[1])
    n_b = n_b / np.linalg.norm(n_b) * np.sign(n_b[2])
    N = np.array([[0, 0, 1.0], n_b, [0, 0, 1.0]])
    ch = SM.triangle_charts(V, F, N, np.array([0.5, 0.3, 0.5]), max_m=5.0)
    assert len(ch) == 3                                                      # the fold over the first triangle: split
    V2 = V.copy()
    V2[3] = [1.0, 1.0, 0.05]                                                 # the same, not folded: one chart
    n2 = np.cross(V2[2] - V2[1], V2[3] - V2[1])
    N2 = np.array([[0, 0, 1.0], n2 / np.linalg.norm(n2) * np.sign(n2[2]), [0, 0, 1.0]])
    assert len(SM.triangle_charts(V2, F, N2, np.array([0.5, 0.3, 0.5]), max_m=5.0)) == 1


def test_belva_crater_from_sol_770_and_the_sol_784_context(monkeypatch):
    """1.0 (Christian, 20 Nov 2026): "belva crater large should not include anything before sol 770"; the Sol 784
    station's context (sol 784 NCAM00301, sol 797 NCAM03795 and NCAM02797, both eyes) and, for its Z34 version only,
    the ZCAM08826 frames."""
    from rover_photogrammetry.ibr import single_sites as SS
    from rover_photogrammetry.waypoints.sites import load_site_table
    site = load_site_table()["sites"]["belva_crater_large"]
    assert site["sols"] == [[770, 821]] and site["settings"].get("NEARBY_FROM_FIRST_SOL") is True
    cfg = SS.load_config()
    st = cfg["stations"]["Sol0784"]
    assert len(st["context"]) == 6 and {n[:3] for n in st["context"]} == {"NLF", "NRF"}
    assert any("NCAM03795" in n for n in st["context"]) and any("NCAM02797" in n for n in st["context"])
    names = [f"ZL0_0789_07369{i:05d}_803RAD_N0390926ZCAM08808_0340LMA01.png" for i in range(40)] + \
            ["ZL0_0805_0738401589_803RAD_N0391170ZCAM08826_0340LMA03.png"]
    monkeypatch.setattr(SS, "block_aligned", lambda w: True)
    one = {"stations": {"Sol0784": st}}
    pairs = SS.zcam_companions(one, "/blocks", names_of=lambda w: names)
    z = one["stations"][pairs["Sol0784"]]
    assert pairs["Sol0784"] == "Sol0789_Z34" and "Z?0_*ZCAM08826_034*.png" in z["context"]
    assert "ZCAM08826" not in str(SS.plan(cfg, "/blocks", labels=["Sol0784"], steps=("ods",))[0]["commands"])


def test_station_names_are_the_sol_alone(tmp_path):
    """1.0 (Christian, 20 Nov 2026: "let's shorten the rpv_process site names to just the Sol numbers"): Sol0052 and
    Sol0789_Z34; the old names still name them (single-sites, --unpublish), a config of old names is read with the new,
    the viewer lists a station once - by its new name - and places it on the map from its station.json."""
    import json
    from rover_photogrammetry.ibr import single_sites as SS
    from rover_photogrammetry.ibr import web
    assert SS.short_label("Sol0052_S003D2046") == "Sol0052" and SS.short_label("Sol0011_S003D0000_Z34") == "Sol0011_Z34"
    assert SS.short_label("Sol0052") == "Sol0052" and SS.short_label("welcome") == "welcome"
    cfg = SS.load_config()
    assert all(not __import__("re").search(r"_S\d{3}D\d{4}", k) for k in cfg["stations"])
    assert cfg["stations"]["Sol0052"]["old_label"] == "Sol0052_S003D2046"
    assert SS.station_code_of(cfg["stations"]["Sol0052"], "Sol0052") == "S003D2046"
    for name in ("Sol0052_S003D2046", "S003D2046", "Sol0052"):
        assert [r["label"] for r in SS.plan(cfg, tmp_path, labels=[name], steps=("ods",))] == ["Sol0052"]
    old = {"stations": {"Sol0052_S003D2046": {"site": "x", "station": "3_2046"},
                        "Sol0100_S001D0001": {"site": "x", "station": "1_1"}, "Sol0100_S001D0002": {"site": "x", "station": "1_2"}}}
    (tmp_path / "old.json").write_text(json.dumps(old))
    c2 = SS.load_config(tmp_path / "old.json")
    assert sorted(c2["stations"]) == ["Sol0052", "Sol0100_S001D0001", "Sol0100_S001D0002"]    # two of one sol: kept long
    # the viewer: Sol0052 published while Sol0052_S003D2046 is listed - one entry; the map from station.json
    out = tmp_path / "out" / "Sol0052"
    out.mkdir(parents=True)
    import cv2
    import numpy as np
    cv2.imwrite(str(out / "Sol0052_360_3DTD.jpg"), np.zeros((64, 64, 3), np.uint8))
    (out / "station.json").write_text(json.dumps({"key": "S003D2046", "label": "Sol0052_S003D2046"}))
    assert web.station_code_in(out) == "S003D2046"
    w = tmp_path / "web"
    w.mkdir()
    (w / "panos.json").write_text(json.dumps({"panos": [{"id": "Sol0052_S003D2046", "variants": [{"key": "masked", "views": {"standard": "a.jpg"}}]}]}))
    doc = web.publish(tmp_path / "out", w, width=64)
    ids = [p["id"] for p in doc["panos"]]
    assert "Sol0052" in ids and "Sol0052_S003D2046" not in ids
    entry = next(p for p in doc["panos"] if p["id"] == "Sol0052")
    assert entry.get("map")


def test_charts_take_a_triangle_without_area():
    """1.0 (Van Zyl, 20 Nov 2026: "ods: the station mesh's part was not made (OverflowError: int too big to convert)"):
    a triangle of no area (its normal 0 or NaN) gets a chart like any other - the layout's sizes stay finite."""
    from rover_photogrammetry.ibr import station_mesh as SM
    V, F, N = _box_mesh()
    V = np.vstack([V, [[0.0, 0.0, 0.0]] * 3])
    F = np.vstack([F, [[len(V) - 3, len(V) - 2, len(V) - 1]]])               # three times the same point
    N = np.vstack([N, [[np.nan, np.nan, np.nan]]])
    areas = np.r_[np.full(len(F) - 1, 0.5 * (0.3 / 6) ** 2), 0.0]
    cells = SM.layout_charts(V, F, N, areas, 256)
    assert np.isfinite(cells["uv"]).all() and cells["charts"] >= 7 and (cells["wh"] < 256).all()


def test_full_3d_sky_ends_at_one_skyline():
    """1.0 (Van Zyl: "the van zyl sky looks really bad here too"): in the fifth mode's texture the white sky ends at one
    skyline per azimuth - a white hole in the hills is filled from them, a hill patch standing alone in the sky is white."""
    from rover_photogrammetry.ibr import station_mesh as SM
    size, rpx = 400, 200.0
    knee = (np.radians(100.0), 0.8)                                  # the knee at 10 deg above the horizon
    yy, xx = np.mgrid[0:size, 0:size]
    rho = np.hypot(xx + 0.5 - size / 2, size / 2 - (yy + 0.5))
    rho2 = (rho ** 2).astype(np.float32)
    in_disc = rho < rpx
    r_h = float(SM._rho_of_theta(np.array([np.pi / 2]), rpx, np.pi, knee)[0])
    r_4 = float(SM._rho_of_theta(np.array([np.pi / 2 + np.radians(4.0)]), rpx, np.pi, knee)[0])
    far = in_disc & (rho > r_h)
    hill = far & (rho <= r_4)
    sky = far & ~hill
    hole = hill & (np.abs(xx - 347) < 2) & (np.abs(yy - 200) < 2)
    sky0 = sky | hole                                                # a white hole in the hills
    lone = far & (np.abs(xx - 200) < 3) & (yy > 10) & (yy < 25)
    sky0 &= ~lone                                                    # a patch taken for hill, alone in the sky
    rgb = np.where(hill[..., None], 80.0, 220.0).astype(np.float32) * np.ones((1, 1, 3), np.float32)
    have = in_disc.copy()
    out = SM.one_skyline(rgb, sky0, far, have, in_disc, rho2, size, rpx, knee)
    assert not out[hole].any() and rgb[hole].max() < 120                          # filled from the hills
    assert out[lone].all()                                                         # white now
    assert not (out & ~far).any()                                                  # the mesh is never sky
    assert hole.any() and lone.any()


def test_a_block_in_another_root(tmp_path, monkeypatch):
    """1.0 ("Sol0052 should run from RPP_RPV_ROOT=D:\\rover_blocks_f3 the same as Sol0784"): a block aligned only in
    another root is found through RPP_BLOCK_ROOTS; a folder of the same name without a project (a lock file alone) is not it."""
    from rover_photogrammetry.ibr import single_sites as SS
    f3, old = tmp_path / "f3", tmp_path / "old"
    (f3 / "mars2020_sol_0015_van_zyl_overlook_huge" / "colmap").mkdir(parents=True)   # a lock file's folder only
    vz = old / "mars2020_sol_0015_van_zyl_overlook_huge" / "colmap"
    vz.mkdir(parents=True)
    (vz / "project.json").write_text('{"images": []}')
    st = {"site": "van_zyl_overlook_huge", "station": "3_2046"}
    monkeypatch.delenv("RPP_BLOCK_ROOTS", raising=False)
    assert SS.block_folder(st, f3) == f3 / "mars2020_sol_0015_van_zyl_overlook_huge"
    monkeypatch.setenv("RPP_BLOCK_ROOTS", str(old))
    assert SS.block_folder(st, f3) == old / "mars2020_sol_0015_van_zyl_overlook_huge"


def test_the_sky_keeps_its_hills_and_is_smooth_above_the_skyline():
    """1.0.1 (Christian, 21 Nov 2026: "use the panoramas own sky instead of white. Make sure that artifacts above the sky
    line are smoothed out"): far texels below the skyline's circle keep their colors (a bright hazy hill is not sky),
    above it they are the far texels' smooth mean - a frame's edge is gone."""
    from rover_photogrammetry.ibr import station_mesh as M
    S, rpx = 512, 250.0
    knee = (np.pi / 2 + np.radians(5.0), 0.9)
    yy, xx = np.mgrid[:S, :S]
    rho = np.hypot(xx + 0.5 - S / 2, S / 2 - (yy + 0.5))
    r_h = float(M._rho_of_theta(np.array([np.pi / 2]), rpx, np.pi, knee)[0])          # the horizon
    r_k = knee[1] * rpx
    far = (rho > r_h) & (rho <= rpx)
    rgb = np.full((S, S, 3), 100.0, np.float32)
    rgb[far] = 200.0
    hill = far & (rho < r_h + 0.3 * (r_k - r_h)) & (xx > S / 2)                       # a bright hill, low
    rgb[hill] = 230.0
    edge = far & (rho > r_k + 2) & (xx < S / 2)                                       # a frame's edge in the sky: a step
    rgb[edge] = 160.0
    n = M.smooth_sky(rgb, far, S, rpx, knee)
    assert n > 0 and np.allclose(rgb[hill], 230.0) and np.allclose(rgb[~far], 100.0)
    up = far & (rho > r_k + 4)
    row = rgb[int(S / 2 - r_k - 8), :, 0]                                             # a row high in the sky, across the step
    seg = row[S // 2 - 20:S // 2 + 20]
    assert float(np.abs(np.diff(seg)).max()) < 6.0 and 160.0 < float(seg.min()) and float(seg.max()) < 200.5   # a ramp


def test_a_sheet_under_the_surface_takes_the_disc_and_bright_sky_keeps_its_hue():
    """1.0.2: (a) a level sheet 0.1 m under another is "under a sheet", open ground is not; (b) the standard 8-bit view
    rolls a bright sky off through its own color - no channel order changes, nothing changes below the knee, and far
    above the knee it is white."""
    from rover_photogrammetry.ibr import station_mesh as M
    from rover_photogrammetry.ibr.linear16 import tone_pipeline, PIPELINE_KNEE
    q = lambda z, s: np.array([[-s, -s, z], [s, -s, z], [s, s, z], [-s, s, z]], float)     # noqa: E731
    V = np.concatenate([q(0.0, 1.0), q(-0.1, 3.0)])
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    rc = M._raycaster(V, F)
    up = (0.0, 0.0, 1.0)
    got = M.under_a_sheet(rc, np.array([[0.2, 0.1, -0.1], [2.5, 2.5, -0.1], [0.2, 0.1, 0.0]]), up)
    assert got.tolist() == [True, False, False]
    sky = np.array([[235.0, 232.0, 248.0], [250.0, 240.0, 270.0], [100.0, 90.0, 80.0], [600.0, 500.0, 700.0]], np.float32)
    out = tone_pipeline(sky)
    assert np.allclose(out[2], sky[2])                                         # no channel above the knee: unchanged
    assert (np.argsort(out[0]) == np.argsort(sky[0])).all() and (np.argsort(out[1]) == np.argsort(sky[1])).all()
    assert out[0].max() <= 255 and out[0].max() - out[0].min() < sky[0].max() - sky[0].min()      # paler, same hue
    assert (out[3] > 253).all() and PIPELINE_KNEE == 170.0                     # far above: white (1.1.0: knee 170)
    ramp = np.stack([np.linspace(200, 400, 201)] * 3, axis=-1).astype(np.float32) * np.array([0.95, 0.9, 1.0], np.float32)
    o = tone_pipeline(ramp)
    assert (np.diff(o.max(axis=-1)) >= -1e-3).all() and float(np.abs(np.diff(o, axis=0)).max()) < 2.0    # no step


def test_the_full_3d_sky_is_the_panoramas_above_the_skyline():
    """1.0.2 (Christian, 21 Nov 2026: "fix the streaks in the full-3d. it isn't an issue in the ods"): pano_sky reads an
    eye along a direction (row 0 the zenith, column 0 at azimuth0 east of north), and smooth_sky puts the panorama's
    sky on the far texels above the skyline's circle - streaks in the texture's own sky are gone, the hills below stay."""
    from rover_photogrammetry.ibr import station_mesh as M
    up, north, east = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    H, W = 180, 360
    pano = np.zeros((H, W, 3), np.float32)
    pano[..., 0] = (np.arange(W) + 0.5)[None, :]                     # red: the azimuth in degrees (azimuth0 = 0)
    pano[..., 1] = (90.0 - (np.arange(H) + 0.5))[:, None] + 100.0    # green: the elevation + 100
    pano[..., 2] = 50.0
    d = np.array([[np.sin(np.radians(90.0)) * np.cos(np.radians(30.0)), np.cos(np.radians(90.0)) * np.cos(np.radians(30.0)), np.sin(np.radians(30.0))],
                  [np.sin(np.radians(200.0)) * np.cos(np.radians(60.0)), np.cos(np.radians(200.0)) * np.cos(np.radians(60.0)), np.sin(np.radians(60.0))]])
    c = M.pano_sky(pano, 0.0, d, up, north, east)
    assert np.allclose(c[:, 0], [90.0, 200.0], atol=0.6) and np.allclose(c[:, 1], [130.0, 160.0], atol=0.6)
    assert np.allclose(M.pano_sky(pano, 40.0, d[:1], up, north, east)[0, 0], 50.0, atol=0.6)       # azimuth0 = 40
    S, rpx = 512, 250.0
    knee = (np.pi / 2 + np.radians(5.0), 0.9)
    yy, xx = np.mgrid[:S, :S]
    rho = np.hypot(xx + 0.5 - S / 2, S / 2 - (yy + 0.5))
    r_h = float(M._rho_of_theta(np.array([np.pi / 2]), rpx, np.pi, knee)[0])
    far = (rho > r_h) & (rho <= rpx)
    rgb = np.full((S, S, 3), 80.0, np.float32)
    rgb[far] = 200.0
    rgb[far & (((np.degrees(np.arctan2(xx - S / 2, S / 2 - yy)) // 20) % 2) == 0)] = 150.0       # streaks to the zenith
    hill = far & (rho < r_h + 0.3 * (knee[1] * rpx - r_h))
    before = rgb[hill].copy()
    flat = np.full((H, W, 3), 210.0, np.float32)
    n = M.smooth_sky(rgb, far, S, rpx, knee, pano=(flat, 0.0), frame=(up, north, east))
    high = far & (rho > knee[1] * rpx + 2)
    assert n > 0 and np.allclose(rgb[high], 210.0, atol=0.5) and np.allclose(rgb[hill], before)


def test_the_viewers_terrain_is_one_sheet_with_smaller_triangles_near_the_rover(monkeypatch):
    """1.0.5 (Christian, 21 and 22 Nov 2026, Van Zyl: "the same rocks in van zyl have holes"; "There are still some
    holes though"): top_sheet makes one sheet of a mesh of several - a ground with a crack in it, a second sheet under
    the crack and an unsewn box on it: one height per place (the top), the crack raised to its rim, no rim inside the
    sheet, and smaller triangles near the pivot than far from it."""
    from rover_photogrammetry.ibr import station_mesh as SM
    Vg, Fg = _grid(n=241, half=12.0)                                  # 0.1 m cells, z = 0
    c = Vg[Fg].mean(axis=1)
    Fg = Fg[~((np.abs(c[:, 0] - 3.05) < 0.05) & (np.abs(c[:, 1]) < 2.0))]        # a crack 10 cm wide, 4 m long
    Vg = Vg + [0.02, 0.0, 0.0]                                        # (from x = 3.02 to 3.12)
    Vu, Fu = _grid(n=25, half=12.0)
    Vu = Vu - [0, 0, 0.2]                                             # the sheet beneath (the fill's underlay)
    Vb, Fb = _box([0.0, 5.0, 0.3], [1.0, 1.0, 0.6])                   # a rock, not sewn to the ground
    rng = np.random.default_rng(0)
    Vg = Vg + np.c_[np.zeros((len(Vg), 2)), 0.01 * rng.standard_normal(len(Vg))]   # rough ground: nothing simplifies away
    V = np.vstack([Vg, Vu, Vb])
    F = np.vstack([Fg, Fu + len(Vg), Fb + len(Vg) + len(Vu)])
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    monkeypatch.setattr(SM, "TOP_CARVE_SEEN", False)                   # the sheet itself (1.0.8's carving: test_carve_seen)
    monkeypatch.setattr(SM, "TOP_ROCK_P95_MM", 1e6)                    # (the box's walls on a 5 cm grid: no limit here)
    Vt, Ft, rec = SM.top_sheet(V, F, P, up, 10.0, 40000, step_m=0.05)
    assert rec["no_surface"] == 0 and rec["pits_raised"] > 50 and 30000 < len(Ft) <= 40000
    # Christian, 22 Nov 2026: "The simplification should simplify iteratively, reducing polygon count by ~50% repairing
    # the mesh, then repeat until target poly count is met. Make sure not to simply the rocks in front of the rover too
    # much": passes of a half each, the sheet repaired after every one, and the rocks by the rover held to the grid
    ps = rec["passes"]
    assert len(ps) >= 3 and all(0.45 < q["to"] / q["from"] < 0.56 for q in ps[:-1]) and ps[-1]["to"] == len(Ft)
    assert all({"removed", "folded", "folds_dropped", "holes_closed"} <= set(q) for q in ps)
    assert (SM.triangle_normals(Vt, Ft)[0] @ up > 0).all()            # no triangle folded over
    nr = rec["near_rocks"]
    assert nr["places"] > 100 and nr["within_m"] == 6.0 and nr["p95_mm"] < 60 and nr["triangles"] == len(Ft)
    monkeypatch.setattr(SM, "TOP_ROCK_P95_MM", 1e-3)                   # a limit the rocks cannot meet: more triangles,
    _, F2, rec2 = SM.top_sheet(V, F, P, up, 10.0, 40000, step_m=0.05)  # twice at most
    assert 40000 * 1.3 * 1.3 * 0.9 < len(F2) <= 40000 * 1.3 * 1.3 and rec2["near_rocks"]["p95_mm"] <= nr["p95_mm"]
    rc = SM._raycaster(Vt, Ft)
    xy = rng.uniform(-9, 9, (4000, 2))
    xy = xy[np.hypot(xy[:, 0], xy[:, 1]) < 9]
    o = np.c_[xy, np.full(len(xy), 50.0)]
    t, _ = SM._cast(rc, o, np.broadcast_to(-up, o.shape))
    z = 50.0 - t
    box = (np.abs(xy[:, 0]) < 0.4) & (np.abs(xy[:, 1] - 5.0) < 0.4)
    crack = (np.abs(xy[:, 0] - 3.07) < 0.04) & (np.abs(xy[:, 1]) < 1.8)
    away = (np.abs(xy[:, 0]) > 0.7) | (np.abs(xy[:, 1] - 5.0) > 0.7)
    assert np.isfinite(z).all() and np.abs(z[box] - 0.6).max() < 0.02 and np.abs(z[away]).max() < 0.06
    assert crack.sum() >= 2 and z[crack].min() > -0.06                # not the sheet 0.2 m beneath
    t2, _ = SM._cast(rc, np.c_[xy, z + 0.05], np.broadcast_to(-up, o.shape))     # nothing under the sheet: one height
    t3, _ = SM._cast(rc, np.c_[xy, z - 0.02], np.broadcast_to(-up, o.shape))
    assert np.isfinite(t2).all() and not np.isfinite(t3[away]).any()
    E = np.sort(np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    rim = np.unique(E, axis=0)[cnt == 1]
    assert np.hypot(*(Vt[rim].mean(axis=1)[:, :2]).T).min() > 9.5      # the only rim is the sheet's edge
    cen = Vt[Ft].mean(axis=1)
    edge = np.linalg.norm(Vt[Ft] - np.roll(Vt[Ft], 1, axis=1), axis=2).max(axis=1)
    rr = np.hypot(cen[:, 0], cen[:, 1])
    assert np.median(edge[rr < 3]) < 0.75 * np.median(edge[rr > 7])
    Xw = SM._range_warp(Vt, P)
    assert np.abs(SM._range_warp(Xw, P, back=True) - Vt).max() < 1e-9


def test_hidden_cells_take_colors_grown_in_from_their_seen_edges():
    """1.0.5 (Van Zyl: flat, jagged shards on the ground behind rocks): the vertices of hidden triangles take the
    harmonic interpolation of the seen ones' colors, and a cell's texels no frame colored are interpolated between
    its corners - a ramp, not one flat color; the texels a frame colored stay."""
    from rover_photogrammetry.ibr import station_mesh as SM
    n = 6                                                             # a strip of 5 quads along x; the ends are seen
    V = np.array([[i, j, 0.0] for i in range(n) for j in range(2)], float)
    F = np.array([t for i in range(n - 1) for t in ([2 * i, 2 * i + 2, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 1])])
    vis = np.zeros(len(F), bool)
    vis[[0, 1, len(F) - 2, len(F) - 1]] = True
    col = np.zeros((len(V), 3))
    col[V[:, 0] >= n - 2] = 100.0                                     # the far end's seen vertices
    got = SM.grown_vertex_colors(F, vis, col, default=(50.0, 50.0, 50.0))
    mid = got[(V[:, 0] == 2) | (V[:, 0] == 3)][:, 0]
    assert (got[V[:, 0] <= 1] == 0).all() and (got[V[:, 0] >= n - 2] == 100).all()
    assert 20 < mid.min() < mid.max() < 80 and got[V[:, 0] == 2][:, 0].mean() < got[V[:, 0] == 3][:, 0].mean()
    lone = SM.grown_vertex_colors(np.array([[0, 1, 2]]), np.array([False]), np.zeros((3, 3)), default=(7.0, 8.0, 9.0))
    assert np.allclose(lone, [7.0, 8.0, 9.0], atol=1e-3)              # a patch that touches nothing seen: the default
    size = 64
    rgb = np.zeros((size, size, 3), np.float32)
    have = np.zeros((size, size), bool)
    have[10:12, 10:14] = True
    rgb[10:12, 10:14] = 5.0
    cells = {"pos": np.array([[8, 8]]), "wh": np.array([[40, 30]]),
             "uv": np.array([[[12.0, 12.0], [44.0, 12.0], [12.0, 34.0]]]) / size}
    k = SM.grow_cells(rgb, have, cells, np.array([[[0.0] * 3, [200.0] * 3, [0.0] * 3]]))
    assert k == 40 * 30 - 8 and (rgb[10:12, 10:14] == 5.0).all()
    row = rgb[13, 12:44, 0]
    assert (np.diff(row) >= -1e-4).all() and row[-1] - row[0] > 150   # a ramp along the edge to the bright corner
    assert rgb[9, 9, 0] < 5 and np.isfinite(rgb).all()                # the gutter: the nearest of the triangle


def test_cells_that_do_not_fit_are_given_up_from_far_to_near(tmp_path, monkeypatch):
    """1.0.5: a site of many hidden triangles - more cells than fit beside the disc - is not a failure: only those
    nearer the mast get cells, the others take the disc."""
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM
    proj, rec, st, sc = _scene(tmp_path)
    src = O.station_sources(proj, rec, st, scale=1.0)
    real = SM.layout_charts                                   # 4 Dec 2026: the hidden triangles share charts
    seen = []

    def tight(V, F, normals, areas, size, **kw):
        seen.append(len(areas))
        if len(seen) < 3:
            raise RuntimeError("station mesh: the charts do not fit the texture")
        return real(V, F, normals, areas, size, **kw)
    monkeypatch.setattr(SM, "layout_charts", tight)
    tp = SM.terrain_part(sc, src, st, size=512, target=5000)
    assert tp["record"]["cell_radius_m"] == 5.0 and seen[0] >= seen[1] >= seen[2]
    assert _surface(tp["record"])["triangles"] <= 5000 + ((_surface(tp["record"]).get("seen_concave") or {}).get("mesh_triangles", 0)) and tp["record"]["under_a_sheet"] == 0
    assert "grown" in tp["record"]["cell_fill"] or tp["record"]["triangles_in_cells"] == 0


def test_the_full_3d_model_is_made_again_alone_when_only_its_code_changed(tmp_path, monkeypatch):
    """1.0.5: the model's parts carry the hash of the module that makes them; a station whose panoramas stand and
    whose model is of other code is not done, and the hash of the mesh / panorama code no longer takes the model's
    module in - with a table of code that makes the same products as an earlier key."""
    from rover_photogrammetry.ibr import ods as O, single_sites as SS, station_mesh as SM
    proj, rec, st, sc = _scene(tmp_path)
    sc.rover_triangles = None
    monkeypatch.setattr(SM, "TEXTURE_PX", 512)
    monkeypatch.setattr(SM, "TARGET_TRIANGLES", 5000)
    out = tmp_path / "Sol0091"
    out.mkdir()
    O.render_station(proj, rec, st, sc, out, width=256, scale=1.0, rows_per_chunk=64, station_mesh="only", workers=1, prefix="Sol0091")
    part = json.loads((out / "Sol0091_station_scape_terrain.json").read_text())
    assert part["model_code"] == SM.model_code() and _surface(part)["triangles"] <= 5000 + ((_surface(part).get("seen_concave") or {}).get("mesh_triangles", 0))
    assert not SS.model_stale(out, "masked") and SS.model_stale(out, "rover")
    monkeypatch.setattr(SM, "model_code", lambda: "another")
    assert SS.model_stale(out, "masked")
    assert "station_mesh.py" in SS.NOT_IN_CODE_KEY
    monkeypatch.setattr(SS, "SAME_PRODUCTS", {SS.code_hash(): "an-earlier-key"})
    assert SS.code_key() == "an-earlier-key"
    monkeypatch.setattr(SS, "SAME_PRODUCTS", {})
    assert SS.code_key() == SS.code_hash()
    run = {"out": str(out), "variants": ["masked"], "commands": [{"variant": "masked", "step": "ods", "argv": ["ods", "x", "--station-mesh"]}]}
    (out / "ods.json").write_text("{}")
    SS._CODE_CACHE.clear()
    (out / "step_ods.json").write_text(json.dumps({"exit": 0, "code": SS.code_key()}))
    assert not SS.station_done(run)                                   # the model is of other code
    monkeypatch.undo()
    SS._CODE_CACHE.clear()
    (out / "step_ods.json").write_text(json.dumps({"exit": 0, "code": SS.code_key()}))
    assert SS.station_done(run)
    SS._CODE_CACHE.clear()


def test_single_sites_makes_the_model_alone_when_the_panoramas_stand(tmp_path, monkeypatch):
    """1.0.5: a station whose steps are up to date and whose full 3D model is of other code gets
    ``rpp ods ... --station-mesh-only`` for each variant - no mesh, no maps, no panorama - and the panoramas' step
    records are left as they are."""
    from pathlib import Path
    from rover_photogrammetry.ibr import single_sites as S, station_mesh as SM
    work = tmp_path / "blk"
    (work / "colmap" / "dense_S1").mkdir(parents=True)
    (work / "colmap" / "dense_S1" / "fused.ply").write_bytes(b"x")
    cfg = {"stations": {"S1": {"station": "1_2", "work": str(work)}}, "variants": ["rover", "masked"]}
    ran = []

    def fake(argv, fh):
        only = "--station-mesh-only" in argv
        ran.append((argv[0], "--rover" in argv, only))
        if argv[0] in S.STEP_OUTPUT:
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            if not only:
                (out / S.STEP_OUTPUT[argv[0]]).write_text("{}")
            if argv[0] == "ods" and (only or "--station-mesh" in argv):
                for kind in (("rover",) if "--rover" in argv else ("scape", "terrain")):
                    (out / f"S1_{SM.PART[kind]}.json").write_text(json.dumps({"model_code": SM.model_code()}))
        return 0
    monkeypatch.setattr(S, "_run", fake)
    out = tmp_path / "o"
    assert S.run_all(S.plan(cfg, tmp_path, out, station_mesh=True), out) == 0 and len(ran) == 6
    ran.clear()
    assert S.run_all(S.plan(cfg, tmp_path, out, station_mesh=True), out) == 0 and ran == [("dense", False, False)]
    before = {v: S.step_record(out / "S1" / v, "ods").read_text() for v in ("with_rover", "")}
    monkeypatch.setattr(SM, "model_code", lambda: "the code of a later version")
    ran.clear()
    assert S.run_all(S.plan(cfg, tmp_path, out, station_mesh=True), out) == 0
    assert ran == [("dense", False, False), ("ods", True, True), ("ods", False, True)]
    assert before == {v: S.step_record(out / "S1" / v, "ods").read_text() for v in ("with_rover", "")}
    assert "model" in (out / "single_sites_summary.md").read_text()
    ran.clear()
    assert S.run_all(S.plan(cfg, tmp_path, out, station_mesh=True), out) == 0 and ran == [("dense", False, False)]


def test_1p0p5_stands_on_the_panoramas_of_1p0p4():
    """1.0.5 changed the full 3D model alone: its mesh / panorama code carries the key of 1.0.4's records.  A change
    to that code under this version number fails here - give the next version its own key, or its entry in
    SAME_PRODUCTS when its meshes, maps and panoramas are truly the same."""
    import rover_photogrammetry
    from rover_photogrammetry.ibr import single_sites as SS
    if rover_photogrammetry.__version__ == "1.0.5":
        assert SS.code_key() == "9360937dcbf555b7" and SS.code_hash() != SS.code_key()


class _SlopeScene:
    """A ground that falls away to the south (20 deg) out to 40 m from the mast axis, nothing beyond it: a ray that
    misses it meets the far surface ``far_m`` away (label far) or, with ``far_m`` None, nothing."""
    def __init__(self, C, far_m):
        self.C, self.far_m = np.asarray(C, float), far_m
        self.n = np.array([0.0, -np.tan(np.radians(20.0)), 1.0])
        self.n /= np.linalg.norm(self.n)
        self.p0 = self.C - [0.0, 0.0, 2.0]

    def cast(self, O, D):
        from rover_photogrammetry.ibr.raycast import LABEL_FAR, LABEL_MESH, LABEL_NONE, SKY_RANGE_M
        den = D @ self.n
        t = ((self.p0 - O) @ self.n) / np.where(np.abs(den) > 1e-12, den, 1e-12)
        X = O + t[:, None] * D
        hit = (t > 0) & (den < 0) & (np.hypot(X[:, 0] - self.C[0], X[:, 1] - self.C[1]) <= 40.0)
        if self.far_m is None:
            return {"t": np.where(hit, t, np.inf), "label": np.where(hit, LABEL_MESH, LABEL_NONE)}
        return {"t": np.where(hit, t, min(self.far_m, SKY_RANGE_M)), "label": np.where(hit, LABEL_MESH, LABEL_FAR)}


def test_the_horizon_shell_has_no_gap_where_the_ground_falls_away_nor_at_the_zenith():
    """1.0.5 (Christian, 22 Nov 2026, in the headset: "a black semi circle behind skinner ridge and the others"): the
    shell began at the angle of 17 m on LEVEL ground at every azimuth; downhill the ground at that angle is far beyond
    the near terrain's end and the band between had no triangle.  And a far surface close overhead (105 m at Skinner
    Ridge) put the last ring within 17 m of the axis: no sky in a wedge at the zenith.  Every direction whose surface
    is beyond the near terrain now meets the shell."""
    from rover_photogrammetry.ibr import station_mesh as SM
    up, north, east = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    C = np.array([0.0, 0.0, 2.0])
    for far_m in (100.0, None):
        sc = _SlopeScene(C, far_m)
        sh = SM.horizon_shell(sc, C, C, up, north, east)
        rc = SM._raycaster(sh["V"], sh["F"])
        az, el = np.meshgrid(np.radians(np.arange(0.25, 360.0, 2.0)), np.radians(np.r_[np.arange(-45.0, 0.0, 0.5), 30.0, 60.0, 85.0, 89.5]))
        az, el = az.ravel(), el.ravel()
        D = np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
        O = np.broadcast_to(C, D.shape).copy()
        true = sc.cast(O, D)
        X = O + np.where(np.isfinite(true["t"]), np.minimum(true["t"], 1e5), 1e5)[:, None] * D
        beyond = np.hypot(X[:, 0], X[:, 1]) >= SM.SHELL_FROM_M + 1.0          # the near terrain does not cover it
        t, _ = SM._cast(rc, O, D)
        assert beyond.sum() > 2000 and np.isfinite(t[beyond]).all(), (far_m, int((~np.isfinite(t[beyond])).sum()))
        south = beyond & (np.abs(np.degrees(az) - 180.0) < 20) & (np.degrees(el) < -21.0)
        assert south.sum() > 20                                               # the band that was black
        assert np.isfinite(t[np.degrees(el) > 80]).all()                      # ... and the zenith
        hd = np.hypot(*(sh["V"][:, :2] - C[:2]).T)
        ground = np.linalg.norm(sh["V"] - C, axis=1) < 60.0
        # still nothing of the ground under the rover (a quad's other triangle); downhill the ring at SHELL_FROM_M's
        # angle lands a little nearer - 1.5 m at 17 m before, the same 9 % of 35 m since 1.1.0 (33.2 m on this slope)
        assert hd[sh["F"]][ground[sh["F"]].all(axis=1)].max(axis=1).min() >= 0.91 * SM.SHELL_FROM_M


def test_the_full_3d_sky_is_a_model_of_the_panoramas_sky():
    """1.0.5 (Christian, 22 Nov 2026, Rockytop in the headset: "the top pole has artifacts in the sky"): above the
    skyline's circle the texture takes a model of the panorama's sky - one color per elevation (the median over the
    azimuths, outliers and empty pixels out), the panorama's own color along the circle fading into it - so a dark
    patch by the zenith and an oval of another color are not carried into the model."""
    from rover_photogrammetry.ibr import station_mesh as M
    H, W = 360, 720
    el = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    pano = np.zeros((H, W, 3), np.float32)
    pano[:] = (200.0 + 0.5 * el)[:, None, None] * np.array([1.0, 0.95, 0.9], np.float32)      # brighter to the zenith
    yy, xx = np.mgrid[:H, :W]
    blob = (xx - 60) ** 2 / 50.0 ** 2 + (yy - 40) ** 2 / 25.0 ** 2 < 1                         # a dark red patch at 70 deg
    pano[blob] = (90.0, 10.0, 5.0)
    pano[:6] = 0.0                                                                             # nothing at the pole
    oval = (xx - 400) ** 2 / 120.0 ** 2 + (yy - 120) ** 2 / 20.0 ** 2 < 1                      # another color low in the sky
    pano[oval] *= np.array([0.93, 0.88, 0.95], np.float32)
    m = M.sky_model(pano, 20.0)
    assert m.shape == (180, 360, 3)
    clean = (200.0 + 0.5 * (90.0 - (np.arange(180) + 0.5)))[:, None, None] * np.array([1.0, 0.95, 0.9])
    assert np.abs(m[:45] - clean[:45]).max() < 3.0                    # the patch and the empty pole are gone
    assert np.ptp(m[:30], axis=1).max() < 1.0 and np.ptp(m[:45], axis=1).max() < 4.0   # one color per elevation up there
    assert np.abs(m[:70] - clean[:70]).max() < 26.0                   # the oval: the panorama's color at the circle, fading - no edge
    assert np.abs(np.diff(m[:70], axis=1)).max() < 1.0 and np.abs(np.diff(m[:70], axis=0)).max() < 4.0
    # smooth_sky uses it: the far texels above the circle carry the model, not the patch
    up, north, east = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    S, rpx = 512, 250.0
    knee = (np.pi / 2 + np.radians(20.0), 0.9)
    yy, xx = np.mgrid[:S, :S]
    rho = np.hypot(xx + 0.5 - S / 2, S / 2 - (yy + 0.5))
    far = (rho > float(M._rho_of_theta(np.array([np.pi / 2]), rpx, np.pi, knee)[0])) & (rho <= rpx)
    rgb = np.full((S, S, 3), 80.0, np.float32)
    assert M.smooth_sky(rgb, far, S, rpx, knee, pano=(pano, 0.0), frame=(up, north, east)) > 0
    high = far & (rho > knee[1] * rpx + 3)
    assert rgb[high][:, 0].min() > 195.0 and (rgb[high][:, 1] > 0.9 * rgb[high][:, 0]).all()   # no dark red texel
    rgb2 = np.full((S, S, 3), 80.0, np.float32)
    M.SKY_MODEL = False
    try:
        M.smooth_sky(rgb2, far, S, rpx, knee, pano=(pano, 0.0), frame=(up, north, east))
    finally:
        M.SKY_MODEL = True
    assert rgb2[high][:, 0].min() < 120.0                             # (the panorama's own pixels: the patch is there)


def _patch(x0, x1, y0, y1, z, step=0.05):
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    X, Y = np.meshgrid(xs, ys)
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
    ny, nx = X.shape
    i, j = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (i * nx + j).ravel()
    return V, np.r_[np.c_[a, a + 1, a + nx], np.c_[a + 1, a + nx + 1, a + nx]]


def test_a_floater_on_a_post_is_lowered_and_a_ledge_and_a_boulders_overhang_stay(monkeypatch):
    """1.0.5 (Christian, 22 Nov 2026, Wildcat Ridge: "a bad floater attached to the ground in front of the rover"): a
    sheet in the air on a thin post goes down to the ground under it, the post with it; an outcrop's ledge (held by the
    hill along its back), a boulder's overhang (smaller than the boulder) and a slab with the ground inside it (the
    mast does not see that ground) stay as they are."""
    from rover_photogrammetry.ibr import station_mesh as SM
    monkeypatch.setattr(SM, "TOP_ROCK_P95_MM", 1e6)
    Vg, Fg = _grid(n=241, half=12.0)                                  # the ground, z = 0, with ...
    Vg[Vg[:, 0] <= -5.0 + 1e-9, 2] = 1.0                              # ... a hill 1 m high west of x = -5 (one sheet)
    Vg[(np.abs(Vg[:, 0]) <= 0.5 + 1e-9) & (np.abs(Vg[:, 1] - 6.5) <= 0.5 + 1e-9), 2] = 0.9      # ... and a boulder 1 m x 1 m
    Vg[(np.abs(Vg[:, 0] - 5.5) < 1e-6) & (np.abs(Vg[:, 1]) < 1e-6), 2] = 1.47                   # ... and a spike 1.47 m high:
    parts = [(Vg, Fg)]                                                # the post of ...
    parts.append(_patch(4.0, 7.0, -0.5, 0.5, 1.5))                    # ... the floater: 3 m x 1 m, 1.5 m up
    parts.append(_patch(-5.0, -4.2, -9.0, -5.0, 1.0))                 # the hill's ledge, 0.8 m out over the ground
    parts.append(_patch(0.5, 0.9, 6.0, 7.0, 0.9))                     # the boulder's overhang, 0.4 m
    parts.append(_box([-2.0, -8.0, 0.25], [2.0, 2.0, 0.5]))           # a slab with the ground under it, walled in
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(np.asarray(f) + n)
        n += len(v)
    V, F = np.vstack(V), np.vstack(F)
    P, up = np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 1.0])
    Vt, Ft, rec = SM.top_sheet(V, F, P, up, 11.5, 60000, step_m=0.05)
    fl = rec["floaters"]
    assert fl["pieces"] == 1 and 2.5 < fl["m2"] < 3.6 and fl["largest"][0]["held"] < 0.05 and fl["largest"][0]["seen_under"] > 0.8
    assert fl["pieces_kept"] >= 3 and fl["posts_lowered"] >= 1
    rc = SM._raycaster(Vt, Ft)

    def height(x, y):
        t, _ = SM._cast(rc, np.array([[x, y, 50.0]]), np.array([[0.0, 0.0, -1.0]]))
        return 50.0 - float(t[0]) - P[2] + P[2]
    assert max(abs(height(x, y)) for x in (4.3, 5.0, 5.5, 6.0, 6.7) for y in (-0.3, 0.0, 0.3)) < 0.08     # the floater and its post: gone
    assert min(height(x, -7.0) for x in (-8.0, -6.0, -4.9, -4.5)) > 0.9                                   # the ledge stays ...
    assert min(height(x, 6.5) for x in (0.0, 0.3, 0.6, 0.8)) > 0.8                                        # ... the boulder's overhang ...
    assert height(-2.0, -8.0) > 0.42                                                                      # ... and the slab
    monkeypatch.setattr(SM, "TOP_FLOATERS", False)                    # without the rule: the floater is a wall 1.5 m high
    V0, F0, rec0 = SM.top_sheet(V, F, P, up, 11.5, 60000, step_m=0.05)
    rc = SM._raycaster(V0, F0)
    assert "floaters" not in rec0 and height(5.0, 0.0) > 1.4


def test_the_rover_is_textured_where_the_frames_see_it_even_where_their_masks_miss_it(tmp_path, monkeypatch):
    """1.0.5 (Christian, 22 Nov 2026: the rover model has more gray surfaces than it should - "Texture every surface
    that the ncams see"): a rover triangle a frame of the station sees is textured even when no viewpoint within 1 m
    sees it, and a texel the frames see but whose rover masks call it terrain (a strut, a rim the mask misses) is
    colored in a second pass without the masks - not left gray."""
    from rover_photogrammetry.ibr import ods as O, station_mesh as SM
    proj, rec, st, sc = _scene(tmp_path)
    src = O.station_sources(proj, rec, st, scale=1.0)
    base = SM.rover_part(sc, src, st, size=256)["record"]
    assert base["frames"] == len(src) and base["seen_by_frames"] > 0
    for s in src:                                       # masks that miss half the rover's pixels, each missed one
        yy, xx = np.mgrid[0:s.H, 0:s.W]                 # next to a hardware pixel (a checkerboard)
        s.model_rover = (yy + xx) % 2 == 0
    monkeypatch.setattr(SM, "ROVER_UNMASKED_PASS", False)
    r0 = SM.rover_part(sc, src, st, size=256)["record"]
    monkeypatch.setattr(SM, "ROVER_UNMASKED_PASS", True)
    r1 = SM.rover_part(sc, src, st, size=256)["record"]
    assert r0["texels_colored_without_rover_mask"] == 0
    assert r1["texels_colored_without_rover_mask"] > 0 and r1["texels_colored"] > r0["texels_colored"]
    # 1.1.3 (Christian, 9 Dec 2026, the arm fix): the second pass asks the mask too - a pixel within ROVER_NEAR_PX of
    # hardware - so masks that see no rover at all color nothing more (before: the masks were not asked)
    for s in src:
        s.model_rover = np.zeros((s.H, s.W), bool)
    r2 = SM.rover_part(sc, src, st, size=256)["record"]
    assert r2["texels_colored_without_rover_mask"] == 0
    assert O.SURFACE_CHECK is True                     # (the second pass leaves the panoramas' check as it was)
    for s in src:
        s.model_rover = None
    s0 = src[0]
    s0.context = True                                   # a frame of another place never colors the rover
    assert SM.rover_sources(src, "N") == src[1:]
    s0.context = False
    # viewpoints that see nothing (50 m under the ground): what is textured is what the frames see
    monkeypatch.setattr(SM, "viewpoints", lambda pivot, *a, **k: np.asarray(pivot, float)[None] + [[0.0, 0.0, -50.0]])
    r2 = SM.rover_part(sc, src, st, size=256)["record"]
    assert r2["textured_triangles"] == r2["seen_by_frames"] == r2["seen_by_frames_only"] > 0


def test_the_terrain_is_held_under_the_mast_skyline():
    """1.0.6 (Christian, 22 Nov 2026: "the white fill behind Skinner's crest"): where the panorama shows sky, nothing
    solid lies along the ray.  A ridge 15 m north whose top the mesh carries on behind the crest, 0.6 m above the line
    where the panorama sees sky: the crest stays, the top behind it goes under the skyline's ray; the other azimuths,
    and anything within 3 m, are not touched."""
    from rover_photogrammetry.ibr import station_mesh as SM
    H, W = 900, 1800
    el = 90.0 - (np.arange(H)[:, None] + 0.5) / H * 180.0
    az = (np.arange(W)[None, :] + 0.5) / W * 360.0
    P = np.array([0.0, 0.0, 2.0]); up, north, east = np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
    crest_el = np.degrees(np.arctan2(3.0 - 2.0, 15.0))           # the crest: 3 m high at 15 m north, seen from 2 m
    sky_line = np.where(np.abs(((az + 180) % 360) - 180) < 30, crest_el, -3.0)    # the ridge within 30 deg of north
    pano = np.where((el > sky_line)[..., None], np.array([230.0, 200.0, 190.0]), np.array([120.0, 70.0, 50.0])).astype(np.float32)
    sk = SM.pano_skyline(pano)
    assert sk is not None and abs(float(sk[0]) - crest_el) < 0.5 and abs(float(sk[W // 2])) < 4.0
    c = SM.SkyCeiling(sk, 0.0, P, up, north, east)
    Vg, Fg = _grid(n=241, half=24.0)                              # 0.2 m cells
    Vg = Vg.copy()
    y = Vg[:, 1]
    ridge = (y >= 15.0) & (np.abs(Vg[:, 0]) < 6.0)
    Vg[ridge, 2] = 3.0 + 0.04 * (y[ridge] - 15.0) * 15.0          # the top rises behind the crest (0.6 m over 1 m...)
    Vg[(np.abs(Vg[:, 0]) < 0.3) & (np.abs(y - 1.5) < 0.3), 2] = 4.0   # a mast-like post at 1.5 m: left alone
    Vt, Ft, rec = SM.top_sheet(Vg, Fg, P, up, 20.0, 60000, step_m=0.1, ceiling=c)
    sc = rec["sky_ceiling"]
    assert sc["m2"] > 5.0 and sc["behind_the_crest_m2"] > 0.8 * sc["m2"] and sc["lowered_by_m_max"] < 4.0
    rc = SM._raycaster(Vt, Ft)

    def h(x, yy):
        t, _ = SM._cast(rc, np.array([[x, yy, 50.0]]), np.array([[0.0, 0.0, -1.0]]))
        return 50.0 - float(t[0])
    assert abs(h(0.0, 15.05) - 3.0) < 0.1                         # the crest stays
    r = 18.0
    assert h(0.0, r) < 2.0 + r * np.tan(np.radians(crest_el))      # behind it: under the skyline's ray ...
    assert h(0.0, r) > 2.0 + r * np.tan(np.radians(crest_el - 1.0))  # ... by a fraction of a degree
    assert h(0.0, 1.5) > 3.5                                      # nearer than 3 m: not touched
    assert abs(h(-10.0, -10.0)) < 0.05                            # other azimuths: as they were


def test_a_mastcam_z_version_takes_the_navcam_runs_rover(tmp_path):
    """1.0.6 (Christian, 22 Nov 2026: "The z34 full 3d should use the ncam rover texture"): the planned rover step of a
    Mastcam-Z version names its Navcam station's with_rover folder, and copy_part brings that part in under its own
    prefix."""
    import json as _json
    from rover_photogrammetry.ibr import single_sites as SS, station_mesh as SM
    cfg = SS.load_config()
    for z, n in (("Sol0011_Z34", "Sol0009"), ("Sol0690_Z34", "Sol0686")):
        r = SS.plan(cfg, tmp_path, labels=[z], station_mesh=True)[0]
        a = next(c["argv"] for c in r["commands"] if c["step"] == "ods" and c["variant"] == "rover")
        assert a[a.index("--rover-part-from") + 1].endswith(str(__import__("pathlib").Path(n) / "with_rover"))
        m = next(c["argv"] for c in r["commands"] if c["step"] == "ods" and c["variant"] == "masked")
        assert "--rover-part-from" not in m
    src, dst = tmp_path / "nav", tmp_path / "z"
    src.mkdir(); dst.mkdir()
    for ext, data in ((".npz", b"npz"), (".jpg", b"jpg"), ("_16.png", b"png")):
        (src / f"Sol0009_rover_station_mesh_rover{ext}").write_bytes(data)
    (src / "Sol0009_rover_station_mesh_rover.json").write_text(_json.dumps({"kind": "rover", "model_code": "m", "files": [
        "Sol0009_rover_station_mesh_rover.npz", "Sol0009_rover_station_mesh_rover.jpg", "Sol0009_rover_station_mesh_rover_16.png"]}))
    rec = SM.copy_part(src, dst, "Sol0011_Z34", "rover")
    assert rec["files"] == ["Sol0011_Z34_station_mesh_rover.npz", "Sol0011_Z34_station_mesh_rover.jpg", "Sol0011_Z34_station_mesh_rover_16.png"]
    assert (dst / "Sol0011_Z34_station_mesh_rover.jpg").read_bytes() == b"jpg" and rec["model_code"] == "m"
    assert SM.copy_part(tmp_path / "none", dst, "x") is None


def test_the_viewer_keeps_the_old_station_until_the_new_one_is_up():
    """1.0.6 (Christian, 22 Nov 2026): no black screen between stations - the old surfaces are dropped only once the new
    ones are made; the neighbors' 3D files are fetched ahead."""
    from pathlib import Path
    from rover_photogrammetry.ibr import single_sites as SS
    page = (Path(SS.__file__).resolve().parents[1] / "viewer" / "index.html").read_text(encoding="utf-8")
    i = page.index("async function showRover(")
    body = page[i:page.index("async function loadSurface(")]
    assert body.index("dropRover();                                                 // 1.0.6") > body.index("await loadSurface(")
    assert "const buf = await fetchGlb(" in page and "prefetchNeighbors();" in page and "GLB_CACHE = 6" in page


def test_single_sites_runs_a_named_mastcam_z_version(tmp_path, capsys, monkeypatch):
    """1.0.9 (30 Nov 2026): a Mastcam-Z version is not in the config - it comes from its block; named alone
    ("Sol1968_Z34") it was "not in the config" and the run ended with exit 2."""
    import argparse
    from rover_photogrammetry.ibr import single_sites as SS
    cfg = {"stations": {"A": {"work": "m_a", "station": "3_10"}}}
    cfgf = tmp_path / "ss.json"
    cfgf.write_text(json.dumps(cfg))
    (tmp_path / "m_a" / "colmap").mkdir(parents=True)
    (tmp_path / "m_a" / "colmap" / "run_done.json").write_text("{}")
    asked = []

    def companions(c, root, names_of=None):
        asked.append(1)
        c["stations"]["Sol0001_Z34"] = {"work": "m_a", "station": "3_10", "derived_from": "A"}
        return {"A": "Sol0001_Z34"}

    monkeypatch.setattr(SS, "zcam_companions", companions)
    p = argparse.ArgumentParser()
    SS.add_parser(p.add_subparsers(dest="cmd"))
    a = p.parse_args(["single-sites", "--config", str(cfgf), "--root", str(tmp_path), "--dry-run", "Sol0001_Z34"])
    assert SS.cmd_single_sites(a) == 0 and asked == [1]
    out = capsys.readouterr().out
    assert "Sol0001_Z34: " in out and "\nA: " not in out
    a = p.parse_args(["single-sites", "--config", str(cfgf), "--root", str(tmp_path), "--dry-run", "A"])
    assert SS.cmd_single_sites(a) == 0 and asked == [1]         # the stations of the config named: as before


def test_a_run_of_named_stations_takes_no_others(tmp_path, capsys, monkeypatch):
    """1.2.1.dev19 (25 Dec 2026): "A C_Z34" also made (and would have published) B_Z34, the Mastcam-Z version of A's block, because
    one named station came from its block.  A run of the whole list still takes every version, right after its Navcam station."""
    import argparse
    from rover_photogrammetry.ibr import single_sites as SS
    cfgf = tmp_path / "ss.json"
    cfgf.write_text(json.dumps({"stations": {k: {"work": f"m_{k}", "station": f"3_{n}"} for n, k in enumerate(("Sol0001", "Sol0002"), 10)}}))
    for k in ("Sol0001", "Sol0002"):
        (tmp_path / f"m_{k}" / "colmap").mkdir(parents=True)
        (tmp_path / f"m_{k}" / "colmap" / "run_done.json").write_text("{}")

    def companions(c, root, names_of=None):
        for k in ("Sol0001", "Sol0002"):
            c["stations"][f"{k}_Z34"] = dict(c["stations"][k], derived_from=k)
        return {k: f"{k}_Z34" for k in ("Sol0001", "Sol0002")}

    monkeypatch.setattr(SS, "zcam_companions", companions)
    p = argparse.ArgumentParser()
    SS.add_parser(p.add_subparsers(dest="cmd"))

    def runs(*named):
        assert SS.cmd_single_sites(p.parse_args(["single-sites", "--config", str(cfgf), "--root", str(tmp_path), "--dry-run", *named])) == 0
        out = capsys.readouterr().out
        return [ln.split(":")[0] for ln in out.splitlines() if ln.startswith("Sol0")]

    assert runs("Sol0001", "Sol0002_Z34") == ["Sol0001", "Sol0002_Z34"]
    assert runs("Sol0002_Z34", "Sol0001", "Sol0002") == ["Sol0001", "Sol0002", "Sol0002_Z34"]
    assert runs() == runs("--all") == ["Sol0001", "Sol0001_Z34", "Sol0002", "Sol0002_Z34"]


def test_wait_align_skips_stations_until_their_block_is_aligned_again(tmp_path):
    """1.0.9 (Christian, 30 Nov 2026: "Skip the stations being aligned and come back to them later")."""
    import os
    from rover_photogrammetry.ibr import single_sites as SS
    w = tmp_path / "mars2020_sol_0072_chal_rocks_large_zcam"
    (w / "colmap").mkdir(parents=True)
    done = w / "colmap" / "run_done.json"
    done.write_text("{}")
    os.utime(done, (1000, 1000))
    other = tmp_path / "mars2020_sol_0072_chal_rocks_large"
    runs = [{"label": "Sol0361", "work": str(w)}, {"label": "X", "work": str(other)}]
    f = tmp_path / "aligning.txt"
    assert SS.waiting_for_align(runs, f) == []                       # no file: nothing waits
    f.write_text("# blocks\nafter: 1970-01-01T00:30:00+00:00\nchal_rocks_large_zcam\n")
    os.utime(f, (5000, 5000))
    assert [r["label"] for r, _ in SS.waiting_for_align(runs, f)] == ["Sol0361"]     # aligned before: waits
    os.utime(done, (9000, 9000))
    assert SS.waiting_for_align(runs, f) == []                       # aligned since: made


def test_rover_texture_rolls_off_its_highlights():
    """1.1.0: the rover texture's own highlight roll-off (station_mesh.rover_rolloff) - the deck no longer clips."""
    from rover_photogrammetry.ibr.linear16 import tone_levels
    from rover_photogrammetry.ibr.station_mesh import rover_rolloff

    def to8(rgb):
        return np.clip(np.rint(tone_levels(np.clip(rgb, 0, None), 5.0, 160.0)), 0, 255).astype(np.uint8)
    r = rover_rolloff(to8)
    vals = [100.0, 240.0, 900.0, 2000.0, 5000.0]
    x = np.array([[[v, 0.95 * v, 0.85 * v]] for v in vals], np.float32)
    a, b = to8(x)[:, 0, 1].astype(int), r(x)[:, 0, 1].astype(int)
    assert a[0] == b[0] and a[1] == b[1]                          # below the knee: as the terrain's conversion
    assert a[2] >= 252 and a[3] >= 252 and b[2] < b[3] < b[4] < 254   # above it: spread out, not clipped
    rgb = r(x)[:, 0].astype(float)
    assert np.all(rgb[2:, 0] >= rgb[2:, 1]) and np.all(rgb[2:, 1] >= rgb[2:, 2])   # the hue's order kept
    g = np.linspace(0, 9000, 2001, dtype=np.float32)
    o = r(np.repeat(g[:, None], 3, 1).reshape(-1, 1, 3)).reshape(-1, 3)[:, 1].astype(int)
    assert np.all(np.diff(o) >= 0)


def test_full_3d_without_its_shell_has_the_panorama_behind_it():
    """1.1.0: a full 3D file without a horizon part shows the station's panorama behind it (no black sky)."""
    html = (Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "else if (rs.whole) loadBackdrop();" in html and "async function loadBackdrop()" in html
    assert "if (surfState && !wholeScene) loadBackdrop();" in html


def test_unseen_disc_ground_takes_the_panoramas_pixel_not_a_smear():
    """1.1.0 (Christian, 2 Dec 2026, Sol1965: "Why is this region blurry with a sharp line?"): disc texels no frame
    colored take the panorama's pixel in their direction from C (pano_fill), so push_pull no longer smears them."""
    from rover_photogrammetry.ibr import station_mesh as M
    up, north, east = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    H, W = 180, 360
    pano = np.zeros((H, W, 3), np.float32)
    pano[..., 0] = (np.arange(W) + 0.5)[None, :]                     # red: the azimuth
    pano[..., 1] = (90.0 - (np.arange(H) + 0.5))[:, None] + 100.0    # green: the elevation + 100
    pano[..., 2] = 50.0
    S, rpx = 256, 120.0
    rgb = np.zeros((S, S, 3), np.float32)
    have = np.zeros((S, S), bool)
    gap = np.zeros((S, S), bool)
    gap[100:110, 160:170] = True                                    # a patch of ground below the horizon
    n = M.pano_fill(rgb, have, gap, S, rpx, np.pi, None, (pano, 0.0), (up, north, east))
    assert n == 100 and have[gap].all() and not have[~gap].any()
    ys, xs = np.nonzero(gap)
    d, _ = M.disc_dirs(ys, xs, S, rpx, np.pi, up, north, east)
    el = np.degrees(np.arcsin(d[:, 2]))
    az = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360.0
    assert np.allclose(rgb[ys, xs, 1], el + 100.0, atol=1.0) and np.allclose(rgb[ys, xs, 0], az, atol=1.0)
    assert (el < 0).all()                                           # below the horizon: ground, filled all the same


def test_rover_highlights_end_in_white():
    """1.1.0 (Christian, 2 Dec 2026, Sol0052: "Please make that white if it is saturated"): the top of the rover's
    roll-off fades a bluish highlight to white; below ROVER_WHITE_FROM the hue is as before."""
    from rover_photogrammetry.ibr.linear16 import tone_levels
    from rover_photogrammetry.ibr.station_mesh import rover_rolloff

    def to8(rgb):
        return np.clip(np.rint(tone_levels(np.clip(rgb, 0, None), 5.0, 160.0)), 0, 255).astype(np.uint8)
    x = np.array([[[0.75 * v, 0.8 * v, v]] for v in (300.0, 40000.0)], np.float32)     # bluish, like the deck
    a = rover_rolloff(to8, white_from=1.0)(x)[:, 0].astype(int)
    b = rover_rolloff(to8)(x)[:, 0].astype(int)
    assert a[1, 2] - a[1, 0] >= 3                                   # without the fade: still blue at the top
    assert abs(int(b[1, 2]) - int(b[1, 0])) <= 1                    # with it: white
    assert abs(int(b[0, 2]) - int(a[0, 2])) <= 1 and abs(int(b[0, 0]) - int(a[0, 0])) <= 1   # lower: unchanged


def test_a_channel_cut_at_the_16bit_top_counts_as_saturated(tmp_path):
    """1.1.0 (Sol0052's deck frames): a pixel whose blue channel the white balance carried to 65535 is white and
    down-weighted, though the detector's .sat.png does not mark it."""
    import cv2
    from rover_photogrammetry.ibr.ods import SourceImage

    class Cam:
        width, height = 8, 6
    img = np.full((6, 8, 3), 20000, np.uint16)
    img[2, 3] = (65535, 51000, 48000)                              # B, G, R as cv2 writes them: blue cut
    f = tmp_path / "a.png"
    cv2.imwrite(str(f), img)
    satf = tmp_path / "a.sat.png"
    cv2.imwrite(str(satf), np.zeros((6, 8), np.uint8))
    s = SourceImage("a", Cam(), np.eye(3), np.zeros(3), f, None, 1.0)
    s.linear_file, s.sat_file = f, satf
    rgb = s.rgb()
    assert np.allclose(rgb[2, 3], 65535 / 64.0)                     # white at the top
    assert np.allclose(rgb[0, 0], 20000 / 64.0)
    assert s._sat is not None and s._sat[2, 3] > 0.05


def test_wall_gate_drops_steep_walls_no_fused_point_holds():
    """3 Dec 2026 (Christian: spike-like triangles not in the MVS cloud must not be added by later steps): a wall
    with no fused points on it is made degenerate in the scene; a wall the points hold, the level ground, near
    triangles (within WALL_FROM_M) and the rover model's range stay."""
    from rover_photogrammetry.ibr import mesh as M
    V = np.array([[10, -1, 0], [12, -1, 0], [12, 1, 0], [10, 1, 0],          # level ground 10-12 m out
                  [20, -1, 0], [20, 1, 0], [20, 1, 3], [20, -1, 3],          # a wall 20 m out, no points on it
                  [-20, -1, 0], [-20, 1, 0], [-20, 1, 3], [-20, -1, 3],      # a wall 20 m out, points on it
                  [3, -1, 0], [3, 1, 0], [3, 1, 2], [3, -1, 2]], float)     # a near wall (3 m)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [8, 9, 10], [8, 10, 11], [12, 13, 14], [12, 14, 15]])
    g = np.linspace(0, 1, 30)
    pts = np.array([[-20, -1 + 2 * a, 3 * b] for a in g for b in g] + [[10 + 2 * a, -1 + 2 * b, 0] for a in g for b in g])
    idx = M.wall_candidates(V, F, (0, 0, 0), (0, 0, 1))
    assert set(idx.tolist()) == {2, 3, 4, 5}                                    # the far walls only
    share = M.wall_support(V, F, idx, pts, (0, 0, 0))
    assert share[:2].max() < M.WALL_SUPPORT_SHARE <= share[2:].min()
    assert M.wall_candidates(V, F, (0, 0, 0), (0, 0, 1), skip=(2, 4)).tolist() == [4, 5]


def test_load_support_reads_a_windows_colmap_ply(tmp_path):
    """3 Dec 2026: COLMAP on Windows ends the PLY header lines with \\r\\n; load_support must find the header's end
    (it read the whole cloud one "line" at a time before) and crop the vertices about the mast axis."""
    import json
    from rover_photogrammetry.ibr import station_mesh as SM
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a = np.zeros(1000, dt)
    a["x"] = np.linspace(-100, 100, 1000)
    a["z"] = 1.0
    a["red"] = 10                                                # a \n byte value (10) inside the binary data
    head = ("ply\r\nformat binary_little_endian 1.0\r\nelement vertex 1000\r\n" + "".join(
        f"property {'float' if k[0] in 'xyzn' else 'uchar'} {k}\r\n" for k in dt.names) + "end_header\r\n").encode()
    pf = tmp_path / "fused.ply"
    pf.write_bytes(head + a.tobytes())
    (tmp_path / "mesh_report.json").write_text(json.dumps({"points_file": str(pf)}), encoding="utf-8")
    old = SM.SUPPORT_READ_CHUNK
    SM.SUPPORT_READ_CHUNK = 300                                  # several chunks
    try:
        X = SM.load_support(tmp_path, (0, 0, 0), (0, 0, 1), 41.0)
    finally:
        SM.SUPPORT_READ_CHUNK = old
    assert X is not None and len(X) == int((np.abs(a["x"]) <= 41.0).sum()) and np.allclose(X[:, 2], 1.0)


def test_slope_cones_are_round_and_holes_in_measured_ground_stay_down():
    """3 Dec 2026 (Sol0477's needles): a synthetic hole in flat measured ground keeps the ground's height although a
    high measured cell stands far off along a diagonal (the square cones lifted it 1 m), the bounds and the peaks'
    envelope change the synthetic cells only, and a hole in a measured crest is cut no deeper than its floor."""
    from rover_photogrammetry.ibr import station_mesh as SM
    g = 0.05
    n = 260
    H = np.full((n, n), 0.5, np.float32)
    ok = np.ones((n, n), bool)
    synth = np.zeros((n, n), bool)
    H[230:236, 230:236] = 6.0                      # a measured bench 6 m up, about 9 m off along the diagonal
    synth[60, 60] = True                           # a single unsupported cell in the measured ground
    out, rec = SM.slope_limit_synthetic(H.copy(), synth, ok, g)
    assert abs(float(out[60, 60]) - 0.5) < 0.1, out[60, 60]
    assert np.array_equal(out[~synth], H[~synth])  # the measured cells are not touched
    # a hole in a measured crest (high ground on a strip, low ground 1.5 m away): no deeper than its floor
    H2 = np.full((n, n), 0.0, np.float32)
    H2[:, 100:140] = 2.0
    s2 = np.zeros((n, n), bool)
    s2[120, 120] = True
    H2[120, 120] = 2.0
    out2, _ = SM.slope_limit_synthetic(H2.copy(), s2, ok, g)
    assert float(out2[120, 120]) > 1.8, out2[120, 120]
    # the old square cones lift the hole in the ground (the regression this guards)
    old = SM.SYNTH_CONE_EUCLID, SM.SYNTH_CROSSED_KEEP
    try:
        SM.SYNTH_CONE_EUCLID, SM.SYNTH_CROSSED_KEEP = False, False
        H3 = np.full((n, n), 0.5, np.float32)
        H3[230:236, 230:236] = 9.0
        out3, _ = SM.slope_limit_synthetic(H3.copy(), synth, ok, g)
        out4 = None
        SM.SYNTH_CONE_EUCLID, SM.SYNTH_CROSSED_KEEP = True, True
        out4, _ = SM.slope_limit_synthetic(H3.copy(), synth, ok, g)
        assert float(out4[60, 60]) <= float(out3[60, 60]) + 1e-6
    finally:
        SM.SYNTH_CONE_EUCLID, SM.SYNTH_CROSSED_KEEP = old


def test_support_grows_only_at_heights_its_neighbors_allow():
    """3 Dec 2026: beyond 10 m a supported cell lends its support to cells near it only at a height between the
    supported cells around (the tops of walls next to measured ground stay unsupported)."""
    from rover_photogrammetry.ibr import station_mesh as SM
    g, R = 0.05, 20.0
    n = int(2 * R / g) + 1
    H = np.zeros((n, n), np.float32)
    ok = np.ones((n, n), bool)
    i0 = n // 2
    j = i0 + int(15.0 / g)                         # 15 m out along +e1
    H[i0, j + 1] = 3.0                             # a wall top beside the measured cell
    H[i0, j - 1] = 0.02                            # ground beside it
    P = np.zeros(3)
    u, e1, e2 = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    pts = np.array([[15.0, 0.0, 0.0]])            # one fused point at the ground, in cell (i0, j)
    sup = SM.support_grid(pts, H, ok, P, u, e1, e2, R, g)
    assert sup[i0, j] and sup[i0, j - 1]
    assert not sup[i0, j + 1]
