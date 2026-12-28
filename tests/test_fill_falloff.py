"""1.1.0 (Christian, 1 Dec 2026, Marble Mountain's dark ring): a fill frame's gain grows toward its edge where the
points it shares with the regular frames say so."""
import numpy as np

from rover_photogrammetry.ibr import ods


def test_falloff_found_and_refused():
    rng = np.random.default_rng(1)
    r2 = rng.uniform(0, 1, 5000)
    lr = 0.05 + 0.35 * r2 + rng.normal(0, 0.03, r2.size)          # the fill frame 30 % darker at its corners
    f = ods.fill_falloff(lr, r2)
    assert f is not None and abs(f["b"] - 0.35) < 0.03 and f["scatter_after"] < 0.6 * f["scatter_before"]
    assert ods.fill_falloff(0.05 + rng.normal(0, 0.03, r2.size), r2) is None                  # no falloff: none
    assert ods.fill_falloff(lr, np.full_like(r2, 0.5) + rng.normal(0, 0.01, r2.size)) is None  # points at one radius


def test_gain_at_applies_the_falloff():
    s = ods.SourceImage.__new__(ods.SourceImage)
    s.W, s.H, s.gain, s.gain_r2 = 100, 80, np.array([1.0, 0.9, 0.8], np.float32), 0.5
    g = s.gain_at(np.array([[50.0, 40.0], [0.0, 0.0]]))
    assert g.shape == (2, 3) and np.allclose(g[0], [1.0, 0.9, 0.8]) and np.allclose(g[1], np.exp(0.5) * np.array([1.0, 0.9, 0.8]), rtol=1e-5)
    s.gain_r2 = 0.0
    assert s.gain_at(np.zeros((3, 2))) is s.gain
