"""1.1.1 (Octavia E. Butler Landing, Sol0009, Christian 3 Dec 2026: the workspace "discoloration"): a Navcam frame with
purple and green chroma blotches (NLF/NRF_0009_0667756428) is made one color at its own brightness and ranked after
the clean frames; clean frames, however colorful or textured, are left alone."""
import cv2
import numpy as np

from rover_photogrammetry.ibr import ods


class _Src:
    def __init__(self, name, img):
        self.name, self.img = name, img
        self.color_flat, self.color_quality, self.chroma_blotch = False, 1.0, float("nan")


def _terrain(seed, h=720, w=960):
    """A clean Mars-like frame: textured brightness (pebbles and grain), a reddish chroma that changes only slowly."""
    rng = np.random.default_rng(seed)
    y = 0.45 + 0.35 * cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.2)
    y = y * (0.8 + 0.4 * cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 30))
    rr = 1.25 + 0.1 * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 60)   # R/G
    bb = 0.80 + 0.05 * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 60)  # B/G
    g = 3 * y / (1 + rr + bb)
    return np.stack([g * bb, g, g * rr], axis=-1) * 180.0                          # B, G, R (cv2's order)


def _blotched(img, seed, strength=0.25):
    """Chroma blotches 5-30 px wide, the brightness unchanged."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    n1 = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 4)
    n2 = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 4)
    n1, n2 = n1 / n1.std(), n2 / n2.std()
    y = img.mean(axis=2)
    out = img * np.stack([np.exp(strength * n2), np.ones_like(n1), np.exp(strength * n1)], axis=-1)
    return out * (y / np.maximum(out.mean(axis=2), 1e-6))[..., None]


def _u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def test_the_measure_separates_blotched_from_clean_frames():
    clean = [ods.chroma_blotch_score(_u8(_terrain(s))) for s in range(4)]
    bad = ods.chroma_blotch_score(_u8(_blotched(_terrain(7), 7)))
    assert max(clean) < 0.3 < ods.COLOR_BLOTCH_MAX < bad


def test_the_measure_is_nearly_the_same_on_linear_and_gamma_encoded_values():
    lin = _blotched(_terrain(3), 3) / 255.0
    gam = 255.0 * np.clip(lin, 0, 1) ** (1 / 2.2)
    a, b = ods.chroma_blotch_score(lin * 1000.0), ods.chroma_blotch_score(gam)
    assert abs(a / b - 1) < 0.1


def test_flat_chroma_keeps_the_brightness_and_takes_the_blotches_away():
    img = _blotched(_terrain(5), 5)
    sat = np.zeros(img.shape[:2], bool)
    sat[:20, :20] = True
    img[sat] = 255.0
    out = ods.flat_chroma(img, keep=sat)
    assert np.allclose(out.mean(axis=2)[~sat], img.mean(axis=2)[~sat], rtol=1e-4)    # brightness kept
    assert np.array_equal(out[sat], img[sat])                                       # saturated pixels untouched
    ratio = np.log(out[~sat][:, 2] / out[~sat][:, 1])
    assert ratio.std() < 1e-3                                                       # one chroma
    assert ods.chroma_blotch_score(_u8(out)) < 0.2


def test_rate_color_flags_only_the_blotched_navcam_frame():
    names = [f"NLF_0009_066775{i:04d}_000RAD_N0030000NCAM05000_0A0295J02.png" for i in range(5)]
    imgs = {n: _u8(_terrain(i)) for i, n in enumerate(names)}
    imgs[names[3]] = _u8(_blotched(_terrain(3), 11))
    srcs = [_Src(n, imgs[n]) for n in names] + [_Src("ZL0_0011_x_034085A01.png", _u8(_blotched(_terrain(9), 9)))]
    out = ods.rate_color(srcs, reader=lambda s: s.img)
    assert list(out) == [names[3]]
    assert srcs[3].color_flat and srcs[3].color_quality == ods.COLOR_RANK
    assert all(not s.color_flat and s.color_quality == 1.0 for i, s in enumerate(srcs) if i != 3)
    assert np.isnan(srcs[-1].chroma_blotch)                                         # Mastcam-Z not rated
