"""1.1.0 (Christian, 1 Dec 2026): a frame's sky that touches the ridge is no longer kept as a hill far above the land,
and sky brighter than the smooth sky over no surface is cleaned (Sol1968_Z34's slabs and arcs)."""
import cv2
import numpy as np

from rover_photogrammetry.ibr import sky


def _station(tmp_path, H=1024, W=2048):
    el = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    E = np.repeat(el[:, None], W, 1)
    base = 40000.0 * np.exp(-np.clip(E, 0, 90) / 60.0)
    eye = np.repeat(base[..., None], 3, 2)
    land = E < 2.0
    eye[land] = 8000.0
    az = np.arange(W) * 360.0 / W
    A = np.repeat(az[None], H, 0)
    slab = (A > 30) & (A < 60) & (E >= 2.0) & (E < 17.0)           # a darker frame of sky on the ridge, 15 deg tall
    eye[slab] *= 0.85
    hill = (A > 100) & (A < 120) & (E >= 2.0) & (E < 3.5)          # a real far hill, 1.5 deg above the ridge
    eye[hill] = 9000.0
    glow = (A > 200) & (A < 230) & (E >= 4.0) & (E < 12.0)         # a frame's overexposed sky, free
    eye[glow] *= 1.25
    cv2.imwrite(str(tmp_path / "S_ods_left_16.png"), np.clip(eye, 0, 65535).astype(np.uint16))
    w = np.clip((E - 2.0) / 3.0, 0, 1)
    w[(A > 200) & (A < 230) & (E < 12.5)] = 0.1                    # the sky model took the glow for land
    cv2.imwrite(str(tmp_path / "S_ods_sky_weight.png"), (w * 255).astype(np.uint8))
    rng = np.where(E < 1.0, 50.0, np.nan).astype(np.float32)        # the measured surface: up to 1 deg
    np.savez_compressed(tmp_path / "S_ods_centre_depth.npz", range=rng)
    return E, A


def test_slab_smoothed_hill_kept_glow_cleaned(tmp_path):
    E, A = _station(tmp_path)
    r = sky.station_sky(tmp_path, "S", force=True)
    a = cv2.resize(r["alpha"], (2048, 1024), interpolation=cv2.INTER_NEAREST) / 255.0
    assert a[(A > 35) & (A < 55) & (E > 8) & (E < 15)].mean() > 0.9         # the slab's upper part: cleaned
    assert a[(A > 103) & (A < 117) & (E > 2.3) & (E < 3.2)].mean() < 0.2    # the hill: kept as rendered
    assert a[(A > 205) & (A < 225) & (E > 5) & (E < 11)].mean() > 0.9       # the glow: cleaned
    assert r["record"]["version"] == sky.SKY_VERSION == 12


def test_bright_haze_does_not_eat_the_crest(tmp_path):
    """SKY_VERSION 4 (Rockytop, 1 Dec): a horizon haze brighter than the smooth sky right down to a ridge whose crest
    the depth does not reach - the crest (land between the measured surface and the skyline) stays as rendered."""
    E, A = _station(tmp_path)
    eye = cv2.imread(str(tmp_path / "S_ods_left_16.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    haze = (A > 250) & (A < 330) & (E >= 2.0) & (E < 6.0)
    eye[haze] *= 1.3
    cv2.imwrite(str(tmp_path / "S_ods_left_16.png"), np.clip(eye, 0, 65535).astype(np.uint16))
    r = sky.station_sky(tmp_path, "S", force=True)
    a = cv2.resize(r["alpha"], (2048, 1024), interpolation=cv2.INTER_NEAREST) / 255.0
    assert a[(A > 260) & (A < 320) & (E > 1.0) & (E < 1.9)].max() < 0.05   # the crest: not painted over
    assert a[(A > 260) & (A < 320) & (E > 3.0) & (E < 5.5)].mean() > 0.9   # the haze itself: cleaned
    assert r["record"]["land_painted_deg2"] < sky.LAND_PAINTED_WARN_DEG2  # the self-check agrees



def test_the_renders_fill_sky_is_not_land_painted(tmp_path):
    """2 Dec 2026 (Sol0072, a clean panorama flagged with 30,505 deg2): the render's flat fill above the frames' sky
    (never imaged, 0.25 log darker than the smooth sky) joined the ground through the frames' sky, and the self-check
    took everything under it for land.  It counts only the imaged sky under the render's skyline now."""
    E, A = _station(tmp_path)
    eye = cv2.imread(str(tmp_path / "S_ods_left_16.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    fill = E > 40.0
    eye[fill] = 0.78 * eye[fill].mean(axis=0)                     # one flat color, darker than the sky it covers
    eye[(A > 140) & (A < 143) & (E >= 2.0) & ~fill] *= 0.75        # a frame's dark edge from the ridge up to the fill
    cv2.imwrite(str(tmp_path / "S_ods_left_16.png"), np.clip(eye, 0, 65535).astype(np.uint16))
    prov = np.full(E.shape + (3,), 128, np.uint8)
    prov[fill] = sky.PROVENANCE_SKY_FILL_BGR
    cv2.imwrite(str(tmp_path / sky.PROVENANCE_NAME), prov)
    r = sky.station_sky(tmp_path, "S", force=True)
    assert r["record"]["fill_deg2"] > 1000                          # the fill was found
    assert r["record"]["land_painted_deg2"] < sky.LAND_PAINTED_WARN_DEG2


def test_bright_textured_far_land_is_not_sky(tmp_path):
    """SKY_VERSION 7 (Bell Island, 16 Dec 2026): a sunlit far slope beyond the measured surface, brighter than the
    smooth sky at its height and under the render's skyline, has detail - the bright-sky rule leaves it as rendered;
    the smooth glow of the same brightness beside it is still cleaned to its rim."""
    E, A = _station(tmp_path, 2048, 4096)                            # (the measure needs about 4096 px: see sky.py)
    eye = cv2.imread(str(tmp_path / "S_ods_left_16.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    slope = (A > 250) & (A < 330) & (E >= 1.0) & (E < 14.0)          # far land up to 14 deg, no depth on it
    rs = np.random.default_rng(0)
    tex = np.exp(cv2.GaussianBlur(rs.normal(0.0, 0.25, E.shape).astype(np.float32), (0, 0), 0.7))
    sky_there = 40000.0 * np.exp(-np.clip(E, 0, 90) / 60.0)
    eye[slope] = (1.25 * sky_there * tex)[slope][:, None]            # brighter than the sky behind it, and textured
    cv2.imwrite(str(tmp_path / "S_ods_left_16.png"), np.clip(eye, 0, 65535).astype(np.uint16))
    w = cv2.imread(str(tmp_path / "S_ods_sky_weight.png"), cv2.IMREAD_GRAYSCALE)
    w[(A > 248) & (A < 332) & (E < 14.3)] = 0                        # the render's skyline is over the slope
    cv2.imwrite(str(tmp_path / "S_ods_sky_weight.png"), w)
    r = sky.station_sky(tmp_path, "S", force=True)
    a = cv2.resize(r["alpha"], (4096, 2048), interpolation=cv2.INTER_NEAREST) / 255.0
    assert a[(A > 255) & (A < 325) & (E > 1.5) & (E < 13.5)].max() < 0.05   # the slope: not painted, right to its top
    assert a[(A > 205) & (A < 225) & (E > 5) & (E < 11)].mean() > 0.9       # the smooth glow: cleaned as before
    assert a[(A > 201) & (A < 229) & (E > 4.3) & (E < 11.7)].mean() > 0.9   # ... to its rim (a step is not texture)
    assert r["record"]["bright_textured_left_deg2"] > 500


def test_textured_share_tells_land_from_sky_and_a_step():
    H, W = 2048, 4096
    rs = np.random.default_rng(1)
    eye = np.full((H, W, 3), 20000.0, np.float32)
    eye[:, 2048:] *= 1.25                                            # one step: a slab's edge
    land = np.zeros((H, W), bool)
    land[1200:] = True
    eye[land] = (9000.0 * np.exp(cv2.GaussianBlur(rs.normal(0, 0.25, (H, W)).astype(np.float32), (0, 0), 0.7)))[land][:, None]
    t = sky.textured_share(eye.astype(np.uint16), (H, W))
    assert t[1240:].min() > 0.6 and t[:1160, :1960].max() == 0.0
    assert t[:1160, 2000:2096].max() < sky.BRIGHT_TEXTURE_SHARE       # along the step: under the share

