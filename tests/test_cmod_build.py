"""1.1.3: ``rpp cmod build`` - RPP's camera model for one product as a CAHVOR(E) text file (rover_photogrammetry.cmod_build), from the
label alone and without pycolmap."""
import json
import re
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


def _navcam_label(eye="L"):
    name, p, _ = calib.camera_at(calib.load_camera("N", eye), -15.0, 464)
    return _label(name, calib.scaled(name, p, 0.25), 1280, 960, "CAHVORE", T=-15.0)


def _cmod_read(text):
    """What JPL's ``cmod_read`` takes from a file (cmod_stdio*.c of the open VICAR source): it looks for "C =", then "A =" ...,
    each from where the last one ended and comments included, and takes the numbers that follow."""
    pos = 0

    def scan(key):
        nonlocal pos
        k = 0
        while pos < len(text) and k < len(key):
            k = k + 1 if text[pos] == key[k] else 0
            pos += 1
        return k == len(key)

    def numbers(n):
        nonlocal pos
        m = re.compile(r"\s*([-+.\deE]+)" * n).match(text, pos)
        pos = m.end()
        return [float(v) for v in m.groups()]
    names = [k for k in "CAHVORE" if scan(f"{k} =")]                 # the class: an E makes it a CAHVORE, an O a CAHVOR
    pos = 0
    out = {}
    if names[-1] == "E":
        assert scan("Model =")
        out["type"] = re.compile(r"\s*CAHVORE(\d)\s*(?:,([-+.\deE]+))?").match(text, pos).groups()
    assert scan("Dimensions =")
    out["size"] = numbers(2)
    for k in names:
        assert scan(f"{k} =")
        out[k] = numbers(3)
    assert scan("S =")
    out["S"] = numbers((3 * len(names)) ** 2)
    for k in ("Hs    =", "Hc    =", "Vs    =", "Vc    =", "Theta ="):
        assert scan(k)
        out[k[:-1].strip()] = numbers(1)[0]
    return out


@pytest.mark.parametrize("product,kind", [(ZNAME, None), (NNAME, None), (NNAME, "cahvor")])
def test_jpls_reader_mrcal_and_a_pds_reader_take_the_same_file(tmp_path, product, kind):
    """27 Dec 2026 (Christian: "Fix this."): mrcal could not open RPP's files, which held the PDS group alone."""
    import pvl
    label = _zcam_label()[0] if product == ZNAME else _navcam_label()
    res = CB.build(label, product, kind=kind)
    m, f = res["model"], tmp_path / "a.cahvor"
    f.write_text(res["text"], encoding="utf-8")
    j = _cmod_read(res["text"])
    names = "CAHVORE" if m.kind == "CAHVORE" else "CAHVOR"
    assert [k for k in "CAHVORE" if k in j] == list(names) and j["size"] == [m.width, m.height] and not any(j["S"])
    assert (m.mtype, m.mparm > 0.5) == (3, True) if m.kind == "CAHVORE" else j.get("type") is None
    if m.kind == "CAHVORE":
        assert j["type"][0] == "3" and float(j["type"][1]) == pytest.approx(m.mparm)
    for k in names:
        assert np.allclose(j[k], getattr(m, k), rtol=1e-11, atol=1e-11)
    lin = m.decompose()[1]
    assert [j["Hs"], j["Hc"], j["Vs"], j["Vc"]] == pytest.approx([lin[k] for k in ("hs", "hc", "vs", "vc")])
    assert j["Theta"] == pytest.approx(-np.pi / 2, abs=1e-6)
    g = pvl.load(str(f))["GEOMETRIC_CAMERA_MODEL"]
    assert [float(v) for v in g["MODEL_COMPONENT_3"]] == j["H"]                # the same numbers in both forms
    # RPP reads both forms: this file, and one from before 1.2.1 (the PDS group alone)
    X = m.C + (m.A + np.random.default_rng(0).uniform(-0.2, 0.2, (200, 3))) * np.geomspace(0.5, 100, 200)[:, None]
    new = CB.read_cahvor(f)
    assert (new.width, new.height) == (m.width, m.height)
    f.write_text("GROUP" + res["text"].split("*/\n\nGROUP")[1], encoding="utf-8")
    old = CB.read_cahvor(f)
    for cam in (new, old):
        assert cam.kind == m.kind and np.abs(cam.project(X) - m.project(X)).max() < 1e-6


@pytest.mark.parametrize("mtype,mparm,E", [(1, 0.0, [0.001, 0.002, 0]), (2, 0.0, [0.014, 0, 0]), (3, 0.5575, [0.014, -0.003, 0.002]),
                                           (3, -0.25, [0, 0, 0]), (None, 0.0, None)])
def test_the_jpl_text_holds_every_type_of_model(tmp_path, mtype, mparm, E):
    from rover_photogrammetry.cmod import CameraModel
    m = CameraModel([0, 0, 0], [0, 0, 1], [900, 0, 640], [0, 901, 480], [0.001, -0.002, 1], [0.001, -0.05, -0.003], E, mtype, mparm, 1280, 960)
    b = CameraModel.from_jpl_text(m.jpl_text())
    X = np.array([[0.1, 0.2, 1.0], [-2.0, 1.0, 4.0], [30.0, 20.0, 50.0]])
    assert (b.kind, b.mtype, b.mparm, b.width, b.height) == (m.kind, mtype, mparm, 1280, 960)
    assert np.abs(b.project(X) - m.project(X)).max() < 1e-6
    if E is not None:
        with pytest.raises(ValueError, match="type"):
            CameraModel.from_jpl_text(re.sub("Model.*", "", m.jpl_text()))
    assert CameraModel.from_jpl_text("no model here") is None
    mrcal = pytest.importorskip("mrcal")                             # JPL's toolkit, where it is installed (Linux, macOS)
    f = tmp_path / "a.cahvor"
    f.write_text(m.jpl_text(), encoding="utf-8")
    c = mrcal.cameramodel(str(f))
    assert np.abs(mrcal.project(X, *c.intrinsics()) - m.project(X)).max() < 1e-4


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


# ------------------------------------------------------------------------------------ what a freeze puts into the camera files
# 27 Dec 2026 (Christian: "Make sure the pupil and other recent effects in using the soon to be promoted f4 values are faithfully
# interpreted in the rpp cmod build tool"): one test for each term, on the package's files with freeze 4's terms written into them
SUN = {"height0": 0.75, "lmst0_h": 14.0, "dT0_degC": -1.3, "yaw_height_mdeg": 7.0, "yaw_ahead_mdeg": -2.1, "yaw_dT_mdeg": 0.9,
       "roll_height_mdeg": -19.8, "roll_hour_mdeg": 1.5, "roll_side_mdeg": 0.9}
E_NAVCAM = {"L": [0.0141, 0.0, 0.0], "R": [0.0125, 0.001, -0.002]}


@pytest.fixture
def cmods(tmp_path):
    import shutil

    from rover_photogrammetry.paths import package_cmods_dir
    d = tmp_path / "cmods"
    shutil.copytree(package_cmods_dir(), d)

    def put(name, **entries):
        j = json.loads((d / name).read_text(encoding="utf-8"))
        j.update(entries)
        (d / name).write_text(json.dumps(j), encoding="utf-8")
        return d
    put.folder = d
    return put


def _navcam_frame(T_L, T_R, eye, sun=True):
    """A Navcam label with what a right eye's pose needs: both temperatures, the mast's angles, the rover's attitude, the Sun."""
    lab = _navcam_label(eye)
    lab["INSTRUMENT_STATE_PARMS"]["INSTRUMENT_TEMPERATURE"] = [T_L, T_R]
    lab["RSM_ARTICULATION_STATE"] = _rsm(181.76, 60.86)
    lab["ROVER_COORDINATE_SYSTEM"] = {"ORIGIN_ROTATION_QUATERNION": [float(np.cos(np.radians(60))), 0.0, 0.0, float(np.sin(np.radians(60)))]}
    if sun:
        lab["SITE_DERIVED_GEOMETRY_PARMS"] = {"SOLAR_ELEVATION": 30.0, "SOLAR_AZIMUTH": 250.0}
        lab["LOCAL_MEAN_SOLAR_TIME"] = "Sol-00464M16:30:00.000"
    return lab


def _axes(res):
    """R (camera <- rover) of an exported model, by its own vectors."""
    return res["model"].decompose()[0]


def test_the_navcams_get_the_general_type_which_follows_them_into_the_corners():
    """Christian, 27 Dec 2026, on A: the general type.  The labels' type misses the far corners by 4.8 px."""
    name, p, _ = calib.camera_at(calib.load_camera("N", "L"), -15.0, 464)
    lab = _label(name, p, 5120, 3840, "CAHVORE", T=-15.0)
    r = CB.build(lab, NNAME.replace("0A0295J01", "0A0095J01"))
    assert (r["model"].mtype, r["fit"]["mtype"]) == (3, 3) and 0.5 < r["model"].mparm < 0.6
    assert r["fit"]["rms_px"] < 0.15 and r["fit"]["max_px"] < 1.6 and "CAHVORE of type 3 fit" in r["text"]
    assert fit_to_colmap(name, p, 5120, 3840, "CAHVORE", 2)[1]["max_px"] > 4.0
    # a Hazcam keeps the labels' fish-eye type: the general one gains nothing there
    hn, hp, _ = calib.camera_at(calib.load_camera("R", "R"), -20.0, 464)
    h = CB.build(_label(hn, calib.scaled(hn, hp, 0.25), 1280, 960, "CAHVORE"), "RRF_0464_0708136209_896RAD_N0260694RHAZ00301_0A0295J01.IMG")
    assert h["model"].mtype == 2 and h["fit"]["max_px"] < 0.3


@pytest.mark.parametrize("eye", ["L", "R"])
def test_the_entrance_pupil_of_a_camera_file_is_the_e_of_its_cahvore(cmods, tmp_path, eye):
    from rover_photogrammetry.calib.models import CAMERA_FILE
    from rover_photogrammetry.calib.pupil import apply_pupil
    from rover_photogrammetry.colmap import project_camera
    cmods(CAMERA_FILE[("N", eye)], entrance_pupil={"E_m": E_NAVCAM[eye]})
    prod = NNAME.replace("NLF_", f"N{eye}F_")
    lab = _navcam_frame(-15.0, -15.0, eye)
    r = CB.build(lab, prod, cmods=cmods.folder)
    f = tmp_path / "a.cahvor"
    f.write_text(r["text"], encoding="utf-8")
    assert _cmod_read(r["text"])["E"] == pytest.approx(E_NAVCAM[eye]) and "entrance pupil: E is RPP's own" in r["text"]
    assert not any("pupil" in e for e in r["camera"]["extrapolated"])
    # near and far, the file is RPP's camera with its pupil: 1 m, where the pupil is 1 px of a x4 frame, to the horizon
    cam, w, h = r["camera"], 1280, 960
    d = PixelCamera.colmap(cam["model"], cam["params"], w, h).rays(np.random.default_rng(0).uniform([0, 0], [w, h], (4000, 2)))
    back = CB.read_cahvor(f)
    for Z in (1.0, 3.0, 10.0, 1000.0):
        px = project_camera(cam["model"], cam["params"], apply_pupil(Z * d, E_NAVCAM[eye]))
        e = np.linalg.norm(back.project(back.C + Z * d @ _axes(r)) + 0.5 - px, axis=1)
        assert np.sqrt(np.mean(e ** 2)) < 0.05 and np.median(e) < 0.03, Z
    central = np.linalg.norm(project_camera(cam["model"], cam["params"], d) - project_camera(cam["model"], cam["params"], apply_pupil(d, E_NAVCAM[eye])), axis=1)
    assert central.max() > 1.0                                                              # what leaving it out would cost at 1 m
    assert CB.summary(r)["colmap"]["entrance_pupil_m"] == pytest.approx(E_NAVCAM[eye])      # the COLMAP parameters belong to it
    # a CAHVOR has no E, and the file says what that costs
    v = CB.build(lab, prod, kind="CAHVOR", cmods=cmods.folder)
    assert v["model"].E is None and "EXTRAPOLATED: a CAHVOR has no place for this camera's entrance pupil: a ray 48 deg" in v["text"]
    assert CB.summary(CB.build(lab, prod))["colmap"]["entrance_pupil_m"] is None and "pupil" not in CB.build(lab, prod)["text"]


def test_the_right_navcam_stands_as_the_joints_fit_it(cmods):
    """The rig at the mean of the two cameras' temperatures and at the label's Sun, on the left camera at its own temperature."""
    from scipy.spatial.transform import Rotation

    from rover_photogrammetry import mast as MM
    th = {"T0_degC": -20.0, "pitch_mdeg_per_degC": 0.05, "yaw_mdeg_per_degC": -1.06, "roll_mdeg_per_degC": 0.1}
    cmods("M2020_N_rig.json", sun=SUN, thermal=th)
    right = NNAME.replace("NLF_", "NRF_")
    r = CB.build(_navcam_frame(-24.0, -28.0, "R"), right, cmods=cmods.folder)
    # by hand: heading 120 deg, so the Sun stands 130 deg to its right, 30 deg high at 16.5 h; the right camera is 4 degC colder
    c, a = np.cos(np.radians(30)), np.radians(130)
    height, hour, ahead, side, dT = 0.5 - 0.75, 2.5, c * np.cos(a), c * np.sin(a), -4.0 + 1.3
    yaw = 7.0 * height - 2.1 * ahead + 0.9 * dT - 1.06 * (-26.0 + 20.0)
    roll = -19.8 * height + 1.5 * hour + 0.9 * side + 0.1 * (-26.0 + 20.0)
    pitch = 0.05 * (-26.0 + 20.0)
    rig = calib.load_rig("N", cmods.folder)
    drift = calib.drift_offset_mdeg(rig["drift"], 464)
    rv = np.radians(1e-3 * (np.array([pitch, yaw, roll]) + [drift[f"{k}_mdeg"] for k in ("pitch", "yaw", "roll")]))
    Rr = Rotation.from_rotvec(rv).as_matrix() @ np.asarray(rig["R_sensor_from_ref"])
    R_L, C_L = MM.chain_pose(MM.load_mast()["chain"], "L", np.radians(181.76), np.radians(60.86), -24.0)
    off = Rotation.from_matrix(_axes(r) @ (Rr @ R_L).T).magnitude()
    assert np.degrees(off) * 1e3 < 0.05                                                     # mdeg; one of these terms is 1 to 20
    assert np.allclose(r["model"].C, C_L - R_L.T @ Rr.T @ np.asarray(rig["t_sensor_from_ref_m"]), atol=1e-7)
    assert "the Sun 30 deg high at 16.5 h, 130 deg right of the rover's heading, the right camera -4.0 degC against the left" in r["pose"]
    assert "M2020_N_rig.json" in r["camera"]["files"] and r["camera"]["extrapolated"] == []
    # a label without the Sun: the reference Sun, and the file says so; a night image is outside what the terms were fitted on
    dark = CB.build(_navcam_frame(-24.0, -28.0, "R", sun=False), right, cmods=cmods.folder)
    assert "EXTRAPOLATED: the label has no solar elevation or local time" in dark["text"] and "Sun terms pitch" not in dark["text"]
    night = _navcam_frame(-24.0, -28.0, "R")
    night["SITE_DERIVED_GEOMETRY_PARMS"]["SOLAR_ELEVATION"] = -20.0
    night.pop("ROVER_COORDINATE_SYSTEM")
    ex = CB.build(night, right, cmods=cmods.folder)["camera"]["extrapolated"]
    assert len(ex) == 2 and "solar azimuth or rover attitude" in ex[0] and "below the horizon" in ex[1]
    assert CB.build(_navcam_frame(-24.0, -28.0, "L", sun=False), NNAME, cmods=cmods.folder)["camera"]["extrapolated"] == []     # the left eye needs none


def test_a_right_hazcam_takes_the_rig_file_when_that_has_its_own_baseline(cmods):
    from rover_photogrammetry import mast as MM
    name, p, _ = calib.camera_at(calib.load_camera("R", "R"), -20.0, 464)
    lab = _label(name, calib.scaled(name, p, 0.25), 1280, 960, "CAHVORE")
    prod = "RRF_0464_0708136209_896RAD_N0260694RHAZ00301_0A0295J01.IMG"
    h = MM.load_mast()["hazcam"]["R"]
    R_L = MM.RV(h["R_L_rotvec_rad"])
    a = CB.build(lab, prod, cmods=cmods.folder)                                             # "translation": "cahv" - the deck joint's rig, both parts
    assert np.allclose(a["model"].C, np.array(h["C_L_m"]) + R_L.T @ h["C_R_in_L_m"], atol=1e-9) and "the pair's rig of the deck joint" in a["pose"]
    assert np.allclose(_axes(a), MM.RV(h["rig_rotvec_rad"]) @ R_L, atol=1e-6)
    cmods("M2020_R_rig.json", translation="deck")
    b = CB.build(lab, prod, cmods=cmods.folder)
    rig = calib.load_rig("R", cmods.folder)
    assert np.allclose(_axes(b), np.asarray(rig["R_sensor_from_ref"]) @ R_L, atol=1e-6) and "M2020_R_rig.json" in b["camera"]["files"]
    assert np.linalg.norm(b["model"].C - np.array(h["C_L_m"])) == pytest.approx(np.linalg.norm(rig["t_sensor_from_ref_m"]), abs=1e-9)


def test_a_mastcam_z_frame_stands_where_the_joint_has_its_own_sequence():
    """A right eye before sol 150 has its principal point moved, and a sequence that the joint measured its own focal length."""
    gm = calib.load_zcam(34)["cameras"]["ZR034"]
    row = next(r for r in gm["sequence_offsets"]["rows"] if (r["sol"], r["sequence"]) == (78, "ZCAM08039"))
    early = gm["pp"]["early"]
    assert not row["held"] and abs(row["offset_px"]) > 5 and early["applied"] and early["before_sol"] == 150
    model, p, _ = calib.zcam_camera_at(calib.load_zcam(34), "ZR034", 1000.0, "backlash")
    lab = _label(model, p, 1648, 1200, "CAHVOR", focus=1000.0)
    name = "ZR0_{:04d}_0673860000_000RAD_N0032046{}_0340LMA01.IMG"
    q = CB.rpp_camera(lab, name.format(78, "ZCAM08039"))
    assert np.subtract(q["params"], p)[:4] == pytest.approx([row["offset_px"], row["offset_px"] * gm["aspect"], early["dcx_px"], early["dcy_px"]])
    assert q["params"][4:] == pytest.approx(p[4:]) and "as the joint measured this sequence" in q["source"][0] and "before sol 150" in q["source"][0]
    other = CB.rpp_camera(lab, name.format(464, "ZCAM08039"))                               # another sol: the line, and how far sequences scatter
    assert other["params"] == pytest.approx(p)
    assert f"sequences scatter by {1e-4 * gm['sequence_offsets']['sd_ppm']:.2f} % (1 sigma)" in other["source"][0]


def test_a_mastcam_z_sequence_keeps_the_backlash_state_the_joint_fitted_it_in(monkeypatch):
    """Three Forks' sol-670 sequence (227 images) is low, and only the found list on the PC says so: elsewhere its focal length came out
    0.8 % too long."""
    monkeypatch.delenv("RPP_SCAPES", raising=False)
    monkeypatch.delenv("RPP_LOW_BACKLASH_FOUND", raising=False)
    from rover_photogrammetry.sfm.backlash import is_low_backlash, load_low_backlash
    zm = calib.load_zcam(34)
    name = "ZL0_0670_0726415000_000RAD_N0320250ZCAM08667_0340LMA01.IMG"
    assert not is_low_backlash({"stem": name[:-4], "sequence": "ZCAM08667", "sol": 670, "camera_group": "ZL034"}, load_low_backlash())
    row = calib.constrain.zcam_sequence(zm["cameras"]["ZL034"], 670, "ZCAM08667")
    assert row["states"] == ["regular"]
    model, low, _ = calib.zcam_camera_at(zm, "ZL034", 1000.0, "regular")
    q = CB.rpp_camera(_label(model, low, 1648, 1200, "CAHVOR", focus=1000.0), name)
    assert q["inputs"]["backlash_state"] == "low" and "low (the joint's, for this sequence)" in q["source"][0]
    assert q["params"][0] == pytest.approx(low[0] + (0.0 if row["held"] else row["offset_px"]))
    assert calib.zcam_camera_at(zm, "ZL034", 1000.0, "backlash")[1][0] / low[0] == pytest.approx(1.008, abs=0.001)


def test_the_labels_own_pupil_does_not_enter_the_comparison():
    """Navcam labels of sols 9 to 242 have E terms.  With them in, the comparison kept the middle sixth of the frame and called the rest folded."""
    name, p, _ = calib.camera_at(calib.load_camera("N", "L"), -15.0, 100)
    lab = _label(name, calib.scaled(name, p, 0.25), 1280, 960, "CAHVORE", T=-15.0)
    a = CB.build(lab, NNAME)["label_difference"]
    lab["GEOMETRIC_CAMERA_MODEL"]["MODEL_COMPONENT_7"] = [-0.003612, 0.013016, -0.023961]
    b = CB.build(lab, NNAME)["label_difference"]
    assert (b["coverage"], b["max_px"]) == (1.0, pytest.approx(a["max_px"], abs=1e-6))


def test_a_mast_file_says_which_cameras_it_belongs_to_and_holds_no_unknown_term(cmods):
    from rover_photogrammetry.calib.models import sha12
    files = ("M2020_NL_fisheye_tangential.json", "M2020_FL.json")
    d = cmods("M2020_mast.json", cameras={n: sha12(cmods.folder / n) for n in files})
    lab = _navcam_frame(-15.0, -15.0, "L")
    assert CB.build(lab, NNAME, cmods=d)["camera"]["extrapolated"] == []
    cmods(files[1], note="another Hazcam")
    assert CB.build(lab, NNAME, cmods=d)["camera"]["extrapolated"] == []                      # not this camera's
    cmods(files[0], note="another left Navcam")
    ex = CB.build(lab, NNAME, cmods=d)["camera"]["extrapolated"]
    assert len(ex) == 1 and ex[0].startswith("the mounts of M2020_mast.json were fitted with another M2020_NL_fisheye_tangential.json")
    assert ex[0] in calib.check_form(d)["warnings"] and calib.check_form(d)["ok"]              # `rpp cmods` says it too; a block does not use the mast
    chain = json.loads((d / "M2020_mast.json").read_text(encoding="utf-8"))["chain"]
    chain["params"]["sag_rad"] = 1e-4
    cmods("M2020_mast.json", chain=chain)
    with pytest.raises(ValueError, match="does not know chain.params.sag_rad"):
        CB.build(lab, NNAME, cmods=d)


def test_a_promotion_and_a_release_take_the_mast_file_along(cmods, tmp_path, monkeypatch, caplog):
    """27 Dec 2026: `rpp cmods promote FOLDER` passed over it without a word, and `rpp cmods ship` left it out: the cameras of a new freeze
    would have stood on the mast of the last."""
    from rover_photogrammetry.calib import models as M
    use = cmods.folder
    new = tmp_path / "candidate"
    new.mkdir()
    j = json.loads((use / "M2020_mast.json").read_text(encoding="utf-8"))
    j["source"] = "deck joint D4"
    (new / "M2020_mast.json").write_text(json.dumps(j), encoding="utf-8")
    assert "M2020_mast.json" in M.promote([new], folder=use)["files"]
    assert "no M2020_mast.json among them" not in caplog.text
    M.promote([use / "M2020_FL.json"], folder=tmp_path / "elsewhere", dry_run=True)
    assert "no M2020_mast.json among them: rpp cmod build will place M2020_FL.json on mounts" in caplog.text
    assert json.loads((use / "M2020_mast.json").read_text(encoding="utf-8"))["source"] == "deck joint D4"
    assert M.status(use)["differs"] == ["M2020_mast.json"]
    assert any("M2020_mast.json" in x and "deck joint D4" in x for x in M.describe(use))
    pkg = tmp_path / "package"
    pkg.mkdir()
    monkeypatch.setattr("rover_photogrammetry.paths.package_cmods_dir", lambda: pkg)
    assert "M2020_mast.json" in M.ship(use)["changed"]
    j["chain"]["params"]["sag_rad"] = 1e-4
    (new / "M2020_mast.json").write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(ValueError, match="chain.params.sag_rad: this version does not know it"):
        M.promote([new], folder=use)
    del j["chain"]["params"]["sag_rad"], j["chain"]["params"]["c_R_m"]
    (new / "M2020_mast.json").write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(KeyError, match="c_R_m"):
        M.promote([new], folder=use)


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
