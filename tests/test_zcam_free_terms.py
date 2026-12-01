"""1.1.0 (pf3 - Christian, 1 Dec 2026: "free enough parameters so that the points at the edge of their fovs fit well"):
the Mastcam-Z joint can fit terms the zoom holds; the candidate lists them and the blocks then hold them at the
model's value."""
import json

import numpy as np

from rpp.calib import forms


def test_fixed_globals_frees_the_named_terms():
    from rpp_studies.calibration.ztied import GLOBAL_TERMS, fixed_globals
    sg = {"eyes": {"ZL063": {"G": np.zeros(len(GLOBAL_TERMS))}, "ZR063": {"G": np.zeros(len(GLOBAL_TERMS))}}}
    held = fixed_globals(sg)
    assert set(held["ZL063"]) == {"k2", "p1", "p2"}
    held = fixed_globals(sg, free=("k2", "p1"))
    assert set(held["ZL063"]) == {"p2"} and set(held["ZR063"]) == {"p2"}


def test_blocks_hold_a_fitted_term_at_the_models_value(tmp_path, monkeypatch):
    cam = {"model": "FULL_OPENCV", "params": [1.0, 1.0, 0.0, 0.0, 0.1, 0.33, 0.001, 0.002] + [0.0] * 4,
           "fixed_params": [], "free_params": ["k2"]}
    out = forms.apply_zcam_fixed_terms(dict(cam), "ZL063", fitted=("k2",))
    names = forms.PARAM_NAMES["FULL_OPENCV"]
    assert out["params"][names.index("k2")] == 0.33                 # the model's, not 0
    assert out["params"][names.index("p1")] == 0.0                  # still the zoom's fixed value
    assert {"k2", "p1", "p2"} <= set(out["fixed_params"]) and out["fixed_terms_from_model"] == ["k2"]
    out = forms.apply_zcam_fixed_terms(dict(cam), "ZL063", fitted=())
    assert out["params"][names.index("k2")] == 0.0


def test_fitted_terms_read_from_the_model_in_use(tmp_path, monkeypatch):
    m = {"cameras": {"ZL063": {"distortion": {"names": ["k1", "k2", "p1", "p2"], "params": [0, 0.3, 0, 0],
                                              "fitted": ["k2", "p1"]}}, "ZR063": {"distortion": {}}}}
    (tmp_path / "M2020_ZCAM063_focus_model.json").write_text(json.dumps(m))
    monkeypatch.setenv("RPP_CMODS", str(tmp_path))
    assert forms.zcam_fitted_terms("ZL063_F02826_s0093") == ("k2", "p1")
    assert forms.zcam_fitted_terms("ZR063") == ()
