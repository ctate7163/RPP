"""1.2.1.dev19: where the studies hand over to the core.  A study writes a camera or rig file, the core uses it; a term that the core
does not know or does not apply must stop the run and not be left out without a word.  That happened four times: the early-mission
offsets (20 Oct 2026), the deck's baseline (6 Nov), the Sun terms in 1.1.5, and the entrance pupil until this version."""
import json
import shutil

import pytest

from rover_photogrammetry import calib
from rover_photogrammetry.calib import forms
from rover_photogrammetry.calib import models as M
from rover_photogrammetry.paths import package_cmods_dir
from rover_photogrammetry.pipeline import Settings, check_camera_models


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "cmods"
    shutil.copytree(package_cmods_dir(), d)

    def put(name, **entries):
        f = d / name
        j = json.loads(f.read_text(encoding="utf-8"))
        for k, v in entries.items():
            j[k] = dict(j.get(k) or {}, **v) if isinstance(v, dict) else v
        f.write_text(json.dumps(j), encoding="utf-8")
        return Settings(navcam_cameras=str(d))
    put.folder = d
    return put


NL, FL, RIG, FRIG = M.CAMERA_FILE[("N", "L")], M.CAMERA_FILE[("F", "L")], M.RIG_FILE["N"], M.RIG_FILE["F"]


def test_the_shipped_models_hold_nothing_that_is_left_out():
    rep = calib.check_form(package_cmods_dir())
    assert rep["ok"] and rep["not_applied"] == []
    assert check_camera_models(Settings(navcam_cameras=str(package_cmods_dir())))["ok"]


@pytest.mark.parametrize("name, eye", [(NL, "NL"), (FL, "FL")])
def test_an_alignment_refuses_a_pupil_it_does_not_correct(folder, name, eye):
    s = folder(name, entrance_pupil={"E_m": [0.0141, 0.0, 0.0]})
    rep = calib.check_form(folder.folder)
    assert rep["ok"] and rep["not_applied"][0].startswith(f"{eye}: entrance_pupil")       # a study may write and check such a file
    with pytest.raises(RuntimeError, match=f"does not apply: {eye}: entrance_pupil"):
        check_camera_models(s)
    assert check_camera_models(folder(name, entrance_pupil={"E_m": [0.0, 0.0, 0.0]}))["ok"]     # a central camera says so


@pytest.mark.parametrize("name, entries, said", [
    (NL, {"chromatic": {"k": 1.0}}, "NL: entry 'chromatic': this version does not know it"),
    (RIG, {"flexure": {"a": 1.0}}, "rig: entry 'flexure': this version does not know it"),
    (NL, {"thermal": {"k2_per_degC": 1e-6}}, "NL: thermal.k2_per_degC: this version does not know the term"),
    (NL, {"early_mission": {"dk1_px": 1.0}}, "NL: early_mission.dk1_px: this version does not know the term"),
    (NL, {"early_mission": {"applied_terms": ["cx", "k1"]}}, "NL: early_mission.applied_terms: 'k1' is not one of"),
    (FL, {"thermal": {"p1_per_degC": 1e-6}}, "FL: thermal.p1_per_degC: this version does not know the term"),
    (RIG, {"thermal": {"baseline_mm_per_degC": 0.01}}, "rig: thermal.baseline_mm_per_degC: this version does not know the term"),
    (RIG, {"drift": {"yaw_late_mdeg_per_sol": 0.001}}, "rig: drift.yaw_late_mdeg_per_sol: this version does not know the term"),
    (RIG, {"sun": {"height0": 0.75, "lmst0_h": 14.0, "yaw_dust_mdeg": 1.0}}, "rig: sun.yaw_dust_mdeg: this version does not know the term"),
    # the audit of 27 Dec 2026: each of these was left out without a word until this check looked at the numbers and not at the names
    (NL, {"thermal": {"bend": 1e-6}}, "NL: thermal.bend"),
    (NL, {"thermal": {"fx_ppm_per_degC2": 0.1}}, "NL: thermal.fx_ppm_per_degC2"),
    (NL, {"early_mission": {"thermal": {"fx_ppm_per_degC": 3.0}}}, "NL: early_mission.thermal"),
    (RIG, {"drift": {"yaw_mdeg_per_sol2": 1e-6}}, "rig: drift.yaw_mdeg_per_sol2"),
    (RIG, {"drift": {"knot2_sol": 900}}, "rig: drift.knot2_sol"),
    (RIG, {"sun": {"height0": 0.75, "lmst0_h": 14.0, "yaw": {"cloud_mdeg": 3.0}}}, "rig: sun.yaw"),
    (RIG, {"translation": "deck_pupil"}, "rig: translation 'deck_pupil' is not one of cahv, fitted, deck"),
    (FRIG, {"flexure": {"a": 1.0}}, "F rig: entry 'flexure'"),
    (FRIG, {"thermal": {"yaw_bend": 0.01}}, "F rig: thermal.yaw_bend")])
def test_a_term_with_no_name_in_the_core_is_an_error(folder, name, entries, said):
    s = folder(name, **entries)
    assert any(e.startswith(said) for e in calib.check_form(folder.folder)["errors"])
    with pytest.raises(RuntimeError, match="do not follow the frozen forms"):
        check_camera_models(s)


@pytest.mark.parametrize("where, said", [
    ((), "ZCAM034: entry 'new'"),
    (("rig",), "ZCAM034: rig: entry 'new'"),
    (("cameras", "ZL034"), "ZCAM034: ZL034: entry 'new'"),
    (("cameras", "ZR034", "pp"), "ZCAM034: ZR034 pp: entry 'new'"),
    (("cameras", "ZL034", "lines", "backlash", "fx"), "ZCAM034: ZL034 backlash fx: entry 'new'")])
def test_a_new_term_of_a_mastcam_z_zoom_is_an_error(folder, where, said):
    """For example a focus line that bends: the core would have taken it as straight."""
    f = folder.folder / "M2020_ZCAM034_focus_model.json"
    m = json.loads(f.read_text(encoding="utf-8"))
    part = m
    for k in where:
        part = part[k]
    part["new"] = 1.0
    f.write_text(json.dumps(m), encoding="utf-8")
    assert [e for e in calib.check_form(folder.folder)["errors"] if e.startswith(said)]
    with pytest.raises(RuntimeError, match="do not follow the frozen forms"):
        check_camera_models(Settings(navcam_cameras=str(folder.folder)))


def test_every_word_for_the_rigs_length_does_what_it_says():
    """6 Nov 2026: the file said "deck", the core knew "fitted" alone, and every block kept the labels' baseline (424.36, not 423.60 mm)."""
    rig = calib.load_rig("N", package_cmods_dir())
    used = {w: calib.rig_at(dict(rig, translation=w))[1] is not None for w in forms.RIG_TRANSLATIONS}
    assert used == {"cahv": False, "fitted": True, "deck": True}
    assert set(calib.constrain.RIG_TRANSLATIONS_USED) == {w for w, u in used.items() if u}


def test_a_note_or_a_deviation_is_no_term(folder):
    s = folder(NL, thermal={"sd_bend": 1.0, "remark": "a study", "from_blocks": ["Van Zyl"]}, early_mission={"seen_at": "Seitah"})
    assert check_camera_models(s)["ok"]


def test_the_sun_terms_of_a_rig_file_are_known(folder):
    s = folder(RIG, sun={"height0": 0.75, "lmst0_h": 14.0, "dT0_degC": -1.3, "roll_height_mdeg": -19.0, "sd_roll_height_mdeg": 1.0,
                         "yaw_dT_mdeg": 0.9, "source": "a study"})
    assert check_camera_models(s)["ok"]


def test_every_term_waiting_for_its_code_has_a_reason():
    assert not set(forms.NOT_APPLIED) & set(forms.CAMERA_ENTRIES + forms.RIG_ENTRIES)
    assert all(len(v) > 40 for v in forms.NOT_APPLIED.values())


def test_a_cahvor_file_holds_the_pupil(folder):
    """The alignment does not apply it yet, ``rpp cmod build`` does: as the E of a CAHVORE."""
    from rover_photogrammetry.cmod_build import build
    from test_cmod_build import NNAME, _label
    m = M.load_camera("N", "L")
    label = _label(m["model"], calib.scaled(m["model"], m["params"], 0.25), 1280, 960, "CAHVORE", T=-20.0)
    folder(NL, entrance_pupil={"E_m": [0.0141, 0.0, 0.0]})
    r = build(label, NNAME, cmods=folder.folder)
    assert list(r["model"].E) == [0.0141, 0.0, 0.0] and not any("pupil" in e for e in r["camera"]["extrapolated"])
