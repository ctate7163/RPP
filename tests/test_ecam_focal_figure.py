"""1.1.1 (4 Dec 2026): the Navcam / front Hazcam focal length against temperature figure."""
import numpy as np

from rpp_studies.calibration import plots as C


def _bins(eye, f0, k, rng):
    T = rng.uniform(-50, -5, 40)
    return [{"eye": eye, "block": "b", "key": f"{eye}_t{i}" + ("_early" if i < 5 else ""), "T": float(t), "n": 8,
             "fx": float(f0 * (1 + 1e-6 * k * (t + 20)) + rng.normal(0, 0.05))} for i, t in enumerate(T)]


def test_the_figure_has_both_rows_and_finds_the_slopes(tmp_path):
    rng = np.random.default_rng(1)
    nb = _bins("NL", 2956.3, 37.0, rng) + _bins("NR", 2948.8, 38.1, rng)
    mods = {"NL": {"params": [2956.3], "thermal": {"fx_ppm_per_degC": 37.0}},
            "NR": {"params": [2948.8], "thermal": {"fx_ppm_per_degC": 38.1}}}
    hz = {"early_mission_sol": 380, "eyes": {e: {"params": [f0], "ppm_per_degC": 17.0,
                                                 "rows": [{"T": t, "fx": f0 * (1 + 17e-6 * (t + 20)), "images": 3, "sol": 400 + i}
                                                          for i, t in enumerate(np.linspace(-40, -5, 12))]}
                                       for e, f0 in (("FL", 2142.4), ("FR", 2139.0))}}
    f, st = C.plot_ecam_focal_vs_temperature(nb, mods, tmp_path / "f.png", hazcam=hz)
    assert f.is_file() and set(st) >= {"NL", "NR", "FL", "FR"}
    assert abs(st["NL"]["bins_fit_ppm_per_degC"] - 37.0) < 3 and abs(st["FL"]["bins_fit_ppm_per_degC"] - 17.0) < 0.5
    assert "n_early_bins" not in st["NL"] and abs(st["NL"]["f0_mm_at_T0"] - 2956.3 * 0.0064) < 1e-9
    f2, st2 = C.plot_ecam_focal_vs_temperature(nb, mods, tmp_path / "g.png")          # no Hazcam fit: one row
    assert "FL" not in st2
