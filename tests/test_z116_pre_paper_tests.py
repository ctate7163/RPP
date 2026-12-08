"""z116: the pre-paper tests command - the sub-pixel switch, the --t6 options, the held-out summary, the roll drivers."""
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

DEV = Path(__file__).resolve().parents[1] / "scripts" / "dev" / "pf3"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, DEV / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_refine_default_follows_the_environment(monkeypatch):
    import rpp_studies.calibration.fiducials as F
    monkeypatch.delenv("RPP_FIDUCIAL_REFINE", raising=False)
    assert importlib.reload(F).REFINE_DEFAULT is None              # unset: nothing changes
    monkeypatch.setenv("RPP_FIDUCIAL_REFINE", "LSQ")
    assert importlib.reload(F).REFINE_DEFAULT == "lsq"
    monkeypatch.delenv("RPP_FIDUCIAL_REFINE")
    importlib.reload(F)


def test_t6_option_in_both_scripts():
    for name in ("fiducial_precision", "pointing_split"):
        assert '"--t6"' in (DEV / f"{name}.py").read_text(encoding="utf-8")


def test_heldout_summary(tmp_path):
    L = _load("loo_lawcheck")
    blk = {"median_px": 0.30, "rms_px": 0.5, "corner_median_px": 0.4, "observations": 100}
    res = {"held": {"full": {"blocks": {"a": blk, "b": blk}},
                    "without_a": {"blocks": {"a": dict(blk, median_px=0.33), "b": blk}}},
           "deviations": {"full": {"cameras": [{"scape": "a", "z_fx": 1.0, "d_fx": 10.0}], "rigs": [{"scape": "a", "z_roll": 0.5}]},
                          "without_a": {"cameras": [{"scape": "a", "z_fx": 2.0, "d_fx": 30.0}], "rigs": [{"scape": "a", "z_roll": 1.5}]}}}
    (tmp_path / "law_validation.json").write_text(json.dumps(res), encoding="utf-8")
    rec = L.summarize(tmp_path)
    r = rec["rows"][0]
    assert r["block"] == "a" and r["median_ratio"] == pytest.approx(1.1)
    assert r["heldout_rmsz_fx"] == pytest.approx(2.0) and r["insample_rmsz_roll"] == pytest.approx(0.5)
    assert (tmp_path / "heldout.md").is_file()


def test_roll_drivers_recover_a_sun_term():
    pd = pytest.importorskip("pandas")
    R = _load("navcam_roll_drivers")
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"key": rng.integers(0, 40, n).astype(str), "sun_x": rng.uniform(-1, 1, n), "T": rng.normal(-20, 5, n)})
    df["roll_mdeg"] = 3.0 * df["sun_x"] + rng.normal(0, 0.5, n)
    df["roll_sd"] = 0.5
    f = R.fit(df, ["sun_x", "T"], nb=50)
    assert f["terms"]["sun_x"]["value"] == pytest.approx(3.0, abs=0.15)
    assert abs(f["terms"]["T"]["value"]) < 0.05
