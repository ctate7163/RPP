"""1.1.4.dev4 (Christian, 11 Dec 2026, Sol0369_Z34): the sky model's fill over a thin band of imaged sky fades toward the
band's dark part instead of carrying the band's brightness to the pole (rover_photogrammetry.ibr.sky._thin_band)."""
import numpy as np

from rover_photogrammetry.ibr import sky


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
    zen = np.array(r["toward"])
    dim = seen & (val.mean(axis=2) <= sky.SKY_THIN_MAX_RATIO * zen.mean())
    assert np.allclose(out[dim], val[dim])                       # the band under the cap is not touched ...
    assert out.mean(axis=2).max() <= sky.SKY_THIN_MAX_RATIO * zen.mean() * (1 + 1e-6)   # ... and nothing is over it
    hue = out[seen][:, 0] / out[seen][:, 2]
    assert np.allclose(hue, val[seen][:, 0] / val[seen][:, 2])   # the cap keeps each cell's color
    assert np.all(zen < 20000)
    assert out[90 - 60, 180].mean() < 1.05 * zen.mean()          # 55 deg over the band: at the dark part
    assert out[90 - 10, 180].mean() > out[90 - 40, 180].mean() > zen.mean()   # fading with height
    rows = out[:85, 180].mean(axis=1)
    assert np.all(np.diff(rows) >= -1e-6)                        # brighter toward the band, smoothly (no steps)


def test_a_sky_imaged_high_up_keeps_its_fill():
    val, seen = _band(40)
    r = sky._thin_band(val, seen)
    assert not r["applied"] and r["band_top_deg_median"] >= sky.SKY_THIN_TOP_DEG
