"""1.1.4.dev4 (Christian, 11 Dec 2026, Sol0369_Z34): the sky model's fill over a thin band of imaged sky fades toward the
band's dark part instead of carrying the band's brightness to the pole (rpp.ibr.sky._thin_band)."""
import numpy as np

from rpp.ibr import sky


def _band(top_deg, bright=50000.0, dark=18000.0):
    H, W = 180, 360
    seen = np.zeros((H, W), bool)
    seen[90 - int(top_deg):89] = True                            # imaged from 1 deg to the top
    az = np.arange(W)
    col = dark + (bright - dark) * np.clip(np.cos(np.radians(az - 180)), 0, None)   # bright toward azimuth 180
    val = np.repeat(col[None, :, None], H, 0).repeat(3, 2).astype(np.float64)       # the old fill: the band to the pole
    return val, seen


def test_a_thin_band_fades_toward_its_dark_part():
    val, seen = _band(5)
    r = sky._thin_band(val, seen)
    assert r["applied"] and r["band_top_deg_median"] < 6
    out = r["val"]
    assert np.allclose(out[seen], val[seen])                     # the imaged band itself is not touched
    zen = np.array(r["toward"])
    assert np.all(zen < 20000)
    assert out[90 - 60, 180].mean() < 1.05 * zen.mean()          # 55 deg over the band: at the dark part
    assert val[90 - 10, 180].mean() > out[90 - 10, 180].mean() > zen.mean()   # 5 deg over it: partly faded
    rows = out[:85, 180].mean(axis=1)
    assert np.all(np.diff(rows) >= -1e-6)                        # brighter toward the band, smoothly (no steps)


def test_a_sky_imaged_high_up_keeps_its_fill():
    val, seen = _band(40)
    r = sky._thin_band(val, seen)
    assert not r["applied"] and r["band_top_deg_median"] >= sky.SKY_THIN_TOP_DEG
