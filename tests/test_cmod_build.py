"""1.1.3: ``rpp cmod build`` - RPP's camera model for one product as a CAHVOR(E) text file (rover_photogrammetry.cmod_build), from the
label alone and without pycolmap."""
import json
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry import calib
from rover_photogrammetry import cmod_build as CB
from rover_photogrammetry.cmod import PixelCamera, compare_cameras, fit_to_colmap

ROOT = Path(__file__).resolve().parents[1]
ZNAME = "ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG"
NNAME = "NLF_0464_0708136209_896RAD_N0260694NCAM00301_0A0295J01.IMG"          # downsampled x4: 1280 x 960
R_REF = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])      # a camera looking along the frame's x
C_REF = np.array([0.93, 0.55, -1.98])


def _label(colmap_model, params, w, h, kind, focus=None, T=None, first=(1, 1), index=(26, 630, 36), mtype=2):
    """A label whose own camera model is the given COLMAP camera, placed at C_REF looking along R_REF."""
    cm, _ = fit_to_colmap(colmap_model, params, w, h, kind, mtype)
    world = cm.in_frame(R_REF.T, C_REF)
    g = dict(world.to_label_dict(14), REFERENCE_COORD_SYSTEM_NAME="ROVER_NAV_FRAME", REFERENCE_COORD_SYSTEM_INDEX=list(index))
    lab = {"IMAGE": {"LINE_SAMPLES": w, "LINES": h, "FIRST_LINE": first[1], "FIRST_LINE_SAMPLE": first[0]},
           "GEOMETRIC_CAMERA_MODEL": g, "INSTRUMENT_STATE_PARMS": {}}
    if focus is not None:
        lab["INSTRUMENT_STATE_PARMS"]["FOCUS_POSITION_COUNT"] = focus
    if T is not None:
        lab["INSTRUMENT_STATE_PARMS"].update(INSTRUMENT_TEMPERATURE_NAME=["NAVCAM_LEFT_CAL", "NAVCAM_RIGHT_CAL"],
                                             INSTRUMENT_TEMPERATURE=[T, T])
    return lab


def _zcam_label(focus=1128.0, name=ZNAME):
    zm = calib.load_zcam(34)
    model, p, _ = calib.zcam_camera_at(zm, "ZL034", focus, "backlash")
    return _label(model, p, 1648, 1200, "CAHVOR", focus=focus), (model, p)


def test_a_label_that_carries_rpps_own_model_comes_back_unchanged():
    label, (model, p) = _zcam_label()
    res = CB.build(label, ZNAME)
    assert res["kind"] == "CAHVOR" and res["fit"]["rms_px"] < 0.05
    d = res["label_difference"]
    assert d["rms_px"] < 0.05 and d["rotation_deg"] * 60 < 0.05                 # same camera: nothing to turn, nothing left
    m = res["model"]
    assert np.allclose(m.C, C_REF) and np.allclose(m.A / np.linalg.norm(m.A), R_REF[2], atol=2e-5)
    assert res["reference"] == {"name": "ROVER_NAV_FRAME", "index": [26, 630, 36], "solution_id": None}
    assert res["camera"]["inputs"] == {"sol": 464, "zoom_mm": 34, "focus_position_count": 1128.0, "backlash_state": "high"}
    assert res["camera"]["extrapolated"] == [] and list(res["camera"]["files"]) == ["M2020_ZCAM034_focus_model.json"]
    assert res["pose_kind"] == "label" and "no mast resolver angles" in res["pose"]       # this label has no RSM group
    # the model reproduces RPP's camera (the COLMAP form) over the frame
    c = compare_cameras(PixelCamera.colmap(model, p, 1648, 1200), PixelCamera.cahv(m, 1648, 1200), step=40, fit_rotation=False)
    assert c["rms_px"] < 0.05


def test_the_file_reads_back_as_a_pds_group_and_projects(tmp_path, monkeypatch):
    import pvl
    label, (model, p) = _zcam_label()
    monkeypatch.setattr("rover_photogrammetry.labels.read_pds", lambda path, load_image=True: (label, None))
    f = tmp_path / ZNAME
    f.write_bytes(b"x")
    res = CB.build_file(f, tmp_path / "out", write_json=True)
    out = tmp_path / "out" / (f.stem + ".cahvor")
    assert res["path"] == out and out.is_file()
    text = out.read_text(encoding="utf-8")
    assert text.startswith("/* RPP camera model for " + f.stem + " */") and text.rstrip().endswith("END")
    assert "not a mission product" in text and "EXTRAPOLATED" not in text
    g = pvl.load(str(out))["GEOMETRIC_CAMERA_MODEL"]
    assert g["MODEL_TYPE"] == "CAHVOR" and list(g["MODEL_COMPONENT_ID"]) == ["C", "A", "H", "V", "O", "R"]
    assert g["REFERENCE_COORD_SYSTEM_NAME"] == "ROVER_NAV_FRAME" and [int(v) for v in g["REFERENCE_COORD_SYSTEM_INDEX"]] == [26, 630, 36]
    assert np.allclose([float(v) for v in g["MODEL_COMPONENT_1"]], C_REF)
    cam = CB.read_cahvor(out)
    # a point 10 m down the boresight lands at RPP's principal point (pixel-center origin: cx - 0.5)
    uv = cam.project((C_REF + 10.0 * R_REF[2])[None])[0]
    assert uv == pytest.approx([p[2] - 0.5, p[3] - 0.5], abs=0.05)
    j = json.loads((tmp_path / "out" / (f.stem + ".cahvor.json")).read_text())
    assert j["colmap"]["model"] == model and j["colmap"]["params"] == pytest.approx(p) and j["kind"] == "CAHVOR"
    assert j["label_difference"]["rms_px"] < 0.05 and j["extrapolated"] == []


def test_downsampled_navcam_and_a_subframe_get_their_own_pixels():
    m = calib.load_camera("N", "L")
    name, p, _ = calib.camera_at(m, -15.0, 464)
    q = calib.scaled(name, p, 0.25)
    label = _label(name, q, 1280, 960, "CAHVORE", T=-15.0)
    res = CB.build(label, NNAME)
    cam = res["camera"]
    assert res["kind"] == "CAHVORE" and cam["geometry"]["scale"] == 0.25 and (cam["width"], cam["height"]) == (1280, 960)
    assert cam["params"][:4] == pytest.approx(q[:4]) and cam["inputs"]["camera_temperature_degC"] == -15.0
    assert res["label_difference"]["rms_px"] < 0.2 and res["fit"]["rms_px"] < 0.2
    assert "downsampled x4" in res["text"] and "MODEL_COMPONENT_9" in res["text"]
    # a full-resolution tile: 1280 x 960 whose first pixel is detector sample 2001, line 1001
    tile = "NLF_0464_0708138841_380RAD_N0260756NCAM00708_0A00LLJ01.IMG"
    lab2 = _label(name, calib.scaled(name, p, 1.0, -2000, -1000), 1280, 960, "CAHVORE", T=-15.0, first=(2001, 1001))
    r2 = CB.build(lab2, tile)
    assert r2["camera"]["params"][2] == pytest.approx(p[2] - 2000) and r2["camera"]["params"][3] == pytest.approx(p[3] - 1000)
    assert r2["camera"]["geometry"]["left"] == 2000 and "sub-frame at (2000, 1000)" in r2["text"]
    assert r2["label_difference"]["rms_px"] < 0.2
    # CAHVOR on request: a fisheye does not fit it as well, and the file says by how much
    r3 = CB.build(label, NNAME, kind="cahvor")
    assert r3["kind"] == "CAHVOR" and r3["fit"]["rms_px"] > res["fit"]["rms_px"] and "MODEL_COMPONENT_7" not in r3["text"]


def test_no_model_no_file_and_extrapolation_is_said(tmp_path, monkeypatch, capsys):
    label, _ = _zcam_label()
    import rover_photogrammetry.calib.models as _CM                                # 9 Dec 2026: every zoom ships a model (100 mm promoted);
    real = _CM.load_zcam                                          # a zoom without one is made by hiding the 100 mm file
    monkeypatch.setattr(_CM, "load_zcam", lambda z, *a, **k: None if int(z) == 100 else real(z, *a, **k))
    with pytest.raises(CB.NoModel, match="100 mm"):
        CB.build(label, "ZL0_0464_0708123050_035RAD_N0260630ZCAM03014_100085A01.IMG")
    monkeypatch.setattr(_CM, "load_zcam", real)
    with pytest.raises(CB.NoModel, match="not for"):
        CB.build(label, "SIF_0682_0727479600_000RAD_N0322222SRLC08040_0000LMJ01.IMG")
    lab_nofocus = json.loads(json.dumps(label))
    lab_nofocus["INSTRUMENT_STATE_PARMS"].pop("FOCUS_POSITION_COUNT")
    with pytest.raises(CB.NoModel, match="FOCUS_POSITION_COUNT"):
        CB.build(lab_nofocus, ZNAME)
    late = ZNAME.replace("ZL0_0464_", "ZL0_2100_")
    far, _ = _zcam_label(focus=5000.0)
    res = CB.build(far, late)
    ex = res["camera"]["extrapolated"]
    assert len(ex) == 2 and "focus count 5000" in ex[0] and f"after the last calibrated sol ({CB.last_calibrated_sol()})" in ex[1]
    assert res["text"].count("/* EXTRAPOLATED: ") == 2
    # the command: one good product, one without a model - a file for the first only, exit code 2, the reasons on stderr
    from rover_photogrammetry.cli import main
    monkeypatch.setattr("rover_photogrammetry.labels.read_pds", lambda path, load_image=True: (far, None))
    good, bad = tmp_path / late, tmp_path / "ZL0_0464_0708123050_035RAD_N0260630ZCAM03014_100085A01.IMG"
    good.write_bytes(b"x")
    bad.write_bytes(b"x")
    monkeypatch.setattr(_CM, "load_zcam", lambda z, *a, **k: None if int(z) == 100 else real(z, *a, **k))
    assert main(["cmod", "build", str(good), str(bad)]) == 2
    assert good.with_suffix(".cahvor").is_file() and not bad.with_suffix(".cahvor").exists()
    err = capsys.readouterr().err
    assert "EXTRAPOLATED" in err and "no RPP model for Mastcam-Z at 100 mm" in err


def _rsm(az_deg, el_deg):
    return {"ARTICULATION_DEVICE_ANGLE_NAME": ["AZIMUTH-MEASURED", "ELEVATION-MEASURED", "AZIMUTH FINAL-RESOLVER", "ELEVATION FINAL-RESOLVER"],
            "ARTICULATION_DEVICE_ANGLE": [0.0, 0.0, float(np.radians(az_deg)), float(np.radians(el_deg))]}


def test_navcam_pose_is_rpps_own_from_the_mast_angles_and_the_rig():
    """1.1.3 (Christian, 8 Dec 2026: "rpp cmod build should use rpp's intrinsic and extrinsic values calculated from the
    rsm angles"): the left Navcam through the mast chain, the right through the Navcam rig; the label's own pose,
    turned 30 arcmin away here, does not enter."""
    from rover_photogrammetry import mast as MM
    mast = MM.load_mast()
    assert mast and mast["form"] == "mast-v1" and set(mast["hazcam"]) == {"F", "R"}
    name, p, _ = calib.camera_at(calib.load_camera("N", "L"), -15.0, 464)
    label = _label(name, calib.scaled(name, p, 0.25), 1280, 960, "CAHVORE", T=-15.0)
    label["RSM_ARTICULATION_STATE"] = _rsm(181.76, 60.86)
    L = CB.build(label, NNAME)
    R_, C_ = MM.chain_pose(mast["chain"], "L", np.radians(181.76), np.radians(60.86), -15.0)
    assert L["pose_kind"] == "rpp" and L["reference"]["name"] == "ROVER_NAV_FRAME" and np.allclose(L["model"].C, C_)
    assert np.allclose(L["model"].A / np.linalg.norm(L["model"].A), R_[2], atol=3e-4)           # the boresight is the chain's
    assert L["pointing"]["rotation_from_label_arcmin"] > 60                                     # the label here points elsewhere
    assert "M2020_mast.json" in L["camera"]["files"] and "pose against the label's" in L["text"]
    Rr = CB.build(label, NNAME.replace("NLF_", "NRF_"))
    rig = calib.load_rig("N")
    assert np.linalg.norm(Rr["model"].C - L["model"].C) == pytest.approx(rig["baseline_m"], abs=2e-6)
    assert "the Navcam rig" in Rr["pose"] or "M2020_N_rig.json" in Rr["pose"]
    # the label's pose on request
    lab = CB.build(label, NNAME, pose="label")
    assert lab["pose_kind"] == "label" and np.allclose(lab["model"].C, C_REF) and lab["pointing"] is None
    # a Hazcam needs no mast angles: its mount on the body
    hname, hp, _ = calib.camera_at(calib.load_camera("F", "L"), -20.0, 464)
    hl = _label(hname, calib.scaled(hname, hp, 0.25), 1280, 960, "CAHVORE")
    H = CB.build(hl, "FLF_0464_0708136209_896RAD_N0260694FHAZ00301_0A0295J01.IMG")
    assert H["pose_kind"] == "rpp" and np.allclose(H["model"].C, mast["hazcam"]["F"]["C_L_m"])
    # Mastcam-Z: no head mount in the mast file yet - the label's pose, and the file says why
    zl, _ = _zcam_label()
    zl["RSM_ARTICULATION_STATE"] = _rsm(100.0, 80.0)
    Z = CB.build(zl, ZNAME)
    assert (Z["pose_kind"] == "label" and "no Mastcam-Z mount" in Z["pose"]) or Z["pose_kind"] == "rpp"


def test_mast_chain_round_trip_and_the_shipped_models_are_the_promoted_set():
    from rover_photogrammetry import mast as MM
    mast = MM.load_mast()
    ch = mast["chain"]
    R, C = MM.head_pose(ch, [0.01, 0.12, 0.03], [0.2, -0.1, 1.5], 1.0, 0.7)
    c, Q = MM.head_mount(ch, R, C, 1.0, 0.7)
    assert np.allclose(c, [0.01, 0.12, 0.03]) and np.allclose(Q, MM.RV([0.2, -0.1, 1.5]))
    assert abs(np.linalg.norm(np.array(ch["params"]["c_L_m"]) - np.array(ch["params"]["c_R_m"])) - 0.4235) < 2e-4
    rig = calib.load_rig("N")                                    # the rig promoted on 5 Dec 2026 (deck-scale baseline)
    assert rig["baseline_m"] == pytest.approx(0.423731, abs=2e-6) and rig["translation"] == "deck"
    from rover_photogrammetry.calib import models as M
    assert sorted(M.zcam_files()) == [26, 34, 48, 63, 79, 100, 110]


def test_thin_prism_fisheye_in_numpy_is_colmaps():
    pytest.importorskip("pycolmap")
    from rover_photogrammetry.colmap import _project_pycolmap, _project_thin_prism_fisheye
    name, p, _ = calib.camera_at(calib.load_camera("N", "R"), -40.0, 100)
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-1.4, 1.4, 5000), rng.uniform(-1.1, 1.1, 5000), np.ones(5000)] * rng.uniform(0.3, 50, (5000, 1))
    X[:5, 2] *= -1                                                    # behind the camera: NaN in both
    a, b = _project_pycolmap(name, np.asarray(p), X), _project_thin_prism_fisheye(np.asarray(p), X)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-9


def test_the_command_needs_neither_torch_nor_pycolmap():
    """The modules behind ``rpp cmod build`` import no heavy package and no image package at import time (1.1.3: it runs
    with numpy, scipy, pdr and pvl alone - docs/camera-model.md)."""
    import subprocess
    import sys
    code = ("import sys, rover_photogrammetry, rover_photogrammetry.cli, rover_photogrammetry.cmod_build, rover_photogrammetry.calib, rover_photogrammetry.cmod, rover_photogrammetry.sfm.backlash, rover_photogrammetry.labels; "
            "bad = [m for m in ('torch', 'pycolmap', 'open3d', 'timm', 'kornia', 'cv2', 'colour', 'colour_demosaicing', 'tifffile', 'piexif', 'matplotlib') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stdout + r.stderr


def test_real_mastcam_z_product(tmp_path):
    from conftest import ZL0
    if not ZL0.is_file():
        pytest.skip("the example Mastcam-Z product is not on this machine (RPP_TEST_DATA / RPP_TEST_FETCH)")
    res = CB.build_file(ZL0, tmp_path)
    d = res["label_difference"]
    assert res["kind"] == "CAHVOR" and res["fit"]["rms_px"] < 0.05 and res["reference"]["name"] == "ROVER_NAV_FRAME"
    assert res["camera"]["inputs"]["zoom_mm"] == 34 and 500 < res["camera"]["inputs"]["focus_position_count"] < 3000
    assert 0.5 < d["rms_px"] < 20 and d["rotation_deg"] < 2.0       # RPP's lens model is not the label's, but close
    cam = CB.read_cahvor(res["path"])
    assert np.linalg.norm(cam.C) < 5.0 and abs(np.linalg.norm(cam.A) - 1.0) < 1e-6


def test_the_docs_page_names_the_command_and_has_no_placeholder():
    t = (ROOT / "docs" / "camera-model.md").read_text(encoding="utf-8")
    r = (ROOT / "README.md").read_text(encoding="utf-8")
    for text in (t, r):
        assert "rpp cmod build ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG" in text
        assert "pip install rover-photogrammetry\n" in text
        assert not any(bad in text for bad in ("[URL", "<IMG>", "TODO", "[command"))
    assert "Just want a camera model?" in r and "camera-model.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
