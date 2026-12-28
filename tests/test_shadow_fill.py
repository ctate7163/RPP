"""3 Dec 2026: the ground in the rover's shadow, given back by the frames and relit (rover_photogrammetry.ibr.shadow_fill)."""
import numpy as np
import pytest


def _scene(gain=(2.0, 2.5, 3.0), H=400, W=600):
    rng = np.random.default_rng(1)
    albedo = 0.6 + 0.4 * rng.random((H, W, 1))
    lit_rgb = np.array([180.0, 120.0, 80.0]) * albedo
    yy, xx = np.mgrid[0:H, 0:W]
    shadow = (xx > 200) & (xx < 450) & (yy > 150)              # the rover's shadow
    img = np.where(shadow[..., None], lit_rgb / np.asarray(gain), lit_rgb).astype(np.float32)
    return img, shadow


def test_the_gain_across_the_shadow_outline_is_recovered_per_channel():
    from rover_photogrammetry.ibr.shadow_fill import shadow_gain
    img, shadow = _scene()
    g, rec = shadow_gain(img, shadow, ~shadow, np.zeros_like(shadow), scale=0.25)
    assert g is not None and rec["tiles"] >= 6
    assert g == pytest.approx([2.0, 2.5, 3.0], rel=0.03)


def test_no_gain_without_enough_ground_on_both_sides():
    from rover_photogrammetry.ibr.shadow_fill import shadow_gain
    img, shadow = _scene()
    g, rec = shadow_gain(img, np.zeros_like(shadow), ~shadow, np.zeros_like(shadow), scale=0.25)
    assert g is None


class _Src:
    def __init__(self, img, mask):
        self.name, self.W, self.H, self._img, self._m = "FLF_test.png", img.shape[1], img.shape[0], img, mask
        self.extra_mask, self._rgb, self._low, self._dist, self._adopted = None, None, None, None, False

    def mask(self):
        return self._m

    def padding(self):
        return np.zeros(self._m.shape, bool)

    def rgb(self):
        return self._img


def test_a_relit_frame_gives_back_the_masked_shadow_but_not_the_rover():
    from rover_photogrammetry.ibr import shadow_fill as SF
    from rover_photogrammetry.ibr.photometry import SHADOW_LIT, SHADOW_SHADOW, SURFACE_ROVER, SURFACE_TERRAIN
    img, shadow = _scene()
    H, W = shadow.shape
    rover = np.zeros_like(shadow)
    rover[300:, 0:120] = True                                  # a wheel
    mask = ~(shadow | rover)                                   # the mask model: neither the shadow nor the rover is terrain
    surf = np.where(rover, SURFACE_ROVER, SURFACE_TERRAIN).astype(np.uint8)
    pm = {"surface": surf, "shadow_all": np.where(shadow, SHADOW_SHADOW, SHADOW_LIT).astype(np.uint8),
          "shadow": np.full((H, W), SHADOW_LIT, np.uint8)}
    old = SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.ROVER_GROW_PX, SF.EDGE_PX
    SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.ROVER_GROW_PX, SF.EDGE_PX = (5, 20), 40, 75, 5, 6
    try:
        s2, rec = SF.relit_source(_Src(img, mask), pm)
    finally:
        SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.ROVER_GROW_PX, SF.EDGE_PX = old
    assert s2 is not None, rec
    assert rec["gain_rgb"] == pytest.approx([2.0, 2.5, 3.0], rel=0.05)
    deep = shadow.copy()
    deep[:, :215] = deep[:, 435:] = False
    deep[:165] = False
    lit_mean = img[~shadow & ~rover].mean(axis=0)
    assert s2._rgb[deep].mean(axis=0) == pytest.approx(lit_mean, rel=0.05)      # the shadow relit to the lit ground
    assert (s2._dist[shadow & (np.indices(shadow.shape)[1] > 230)] > 0).all()   # given back
    assert (s2._dist[300:, 0:120] == 0).all()                                     # the rover stays out


def test_the_smooth_phase_form_is_one_at_the_reference_smooth_and_defined_to_180():
    """3 Dec 2026: rover_photogrammetry.phase.PHASE_MODEL_SMOOTH - no hold at 90 deg, smooth through it, finite to 180."""
    from rover_photogrammetry.phase import PHASE_MODEL_SMOOTH as M, phase_function_smooth, phase_gain
    g = np.linspace(1.0, 180.0, 1791)
    f = phase_function_smooth(g, 0.34 * M["A0"][1], M["B"][1], M["h"], M["ref_deg"])
    assert phase_function_smooth(np.array([30.0]), 0.5, 0.2)[0] == pytest.approx(1.0)
    assert np.all(np.isfinite(f)) and np.all(np.diff(f) < 0)                  # falls with phase all the way
    d2 = np.diff(np.log(f), 2)
    assert np.abs(d2[np.abs(g[1:-1] - 90.0) < 3]).max() < 1e-3                # no kink at 90 deg
    gain = phase_gain(np.array([[10.0, 90.0, 150.0]]), 0.34, 1.0, M)
    assert gain.shape == (1, 3, 3) and gain[0, 0, 1] > 1.1 and gain[0, 2, 1] < 0.7


def test_the_image_step_keeps_the_default_configuration_keys():
    """A new default key would change every block's configuration and radiometry key: phase_form is not one."""
    from rover_photogrammetry.config import default_config
    assert "phase_form" not in default_config()["radiometry"]


def test_a_fill_only_frame_with_no_weight_does_not_take_the_detail_band_away(monkeypatch):
    """3 Dec 2026: a fill-only Hazcam (better resolved, fill weight 0 where a Navcam sees the place) set res_max, and
    the Navcam's detail weight (res / res_max) ** 64 fell under 1e-6 - the texture was the low band alone (blur)."""
    from rover_photogrammetry.ibr import ods

    class Src:
        short_side, sharpness, gain = 1000.0, 1.0, 1.0

        def __init__(self, lo, full):
            self.lo, self.full = lo, full

        def sample_bands(self, uv):
            n = len(uv)
            return np.full((n, 3), self.lo, np.float32), np.full((n, 3), self.full, np.float32)

        def sample_saturation(self, uv):
            return None

        def gain_at(self, uv):
            return 1.0

    n = 4
    c = {"k": np.tile([[0, 1]], (n, 1)).astype(np.int32), "uv": np.zeros((n, 2, 2), np.float32),
         "dist": np.full((n, 2), 400.0, np.float32), "short": np.full((n, 2), 1000.0, np.float32),
         "ang": np.ones((n, 2), np.float32), "res": np.tile([[600.0, 380.0]], (n, 1)).astype(np.float32),
         "fill_weight": np.tile([[0.0, 1.0]], (n, 1)).astype(np.float32), "near": np.zeros(n, np.float32),
         "label": np.full(n, ods.LABEL_MESH, np.uint8), "t": np.full(n, 4.0, np.float32), "ok": np.ones(n, bool),
         "on_rover": np.zeros(n, bool), "rejected": [0, 0], "rejected_px": np.zeros(n, bool),
         "hidden_fallback": np.zeros(n, bool)}
    monkeypatch.setattr(ods, "candidates", lambda *a, **k: c)

    class Scene:
        plane = None
    out = ods.shade_rays(Scene(), [Src(50.0, 200.0), Src(100.0, 110.0)], np.zeros((n, 3)), np.tile([[1.0, 0, 0]], (n, 1)),
                         detail_one_frame=64.0)
    assert out["rgb"][0, 0] == 110                             # the Navcam's low band AND its detail (100 + 10)


def test_sources_over_the_memory_budget_take_context_frames_at_half_scale(monkeypatch):
    """3 Dec 2026 (Wildcat Ridge Sol0518_Z34: 342 sources in 52.5 GB of shared memory, WinError 1450): over the
    budget the context frames are taken at half scale first, then the other fill-only frames; own frames never."""
    from types import SimpleNamespace as NS
    from rover_photogrammetry.ibr import ods
    cams = {1: NS(width=5120, height=3840), 2: NS(width=1648, height=1200)}
    names = [f"ZL0_{i}.png" for i in range(4)]
    ctx = [f"NLF_{i}.png" for i in range(3)]
    fill = ["FLF_0.png"] + ctx
    by_name = {n: NS(camera_id=2) for n in names}
    by_name.update({n: NS(camera_id=1) for n in fill})
    rec = NS(cameras=cams)
    monkeypatch.setattr(ods, "SOURCE_BUDGET_GB", 100.0)
    s = ods.source_scales(rec, by_name, names, fill, ctx, 1.0, 0.5)
    assert all(v == 1.0 for k, v in s.items() if k[0] in "NF") and all(s[n] == 0.5 for n in names)
    monkeypatch.setattr(ods, "SOURCE_BUDGET_GB", 2.0)             # 3.2 GB: the three context frames lowered, the Hazcam not
    s = ods.source_scales(rec, by_name, names, fill, ctx, 1.0, 0.5)
    assert s["FLF_0.png"] == 1.0 and all(s[n] == 0.5 for n in ctx)
    assert all(s[n] == 0.5 for n in names)
    monkeypatch.setattr(ods, "SOURCE_BUDGET_GB", 0.5)             # all context lowered, then the Hazcam fill
    s = ods.source_scales(rec, by_name, names, fill, ctx, 1.0, 0.5)
    assert all(s[n] == 0.5 for n in ctx) and s["FLF_0.png"] == 0.5 and all(s[n] == 0.5 for n in names)


def _relight_scene(H=360, W=480, offset=4):
    """Lit ground with texture; the rover's shadow a rectangle whose depth varies across it (the sky it sees), its
    modeled outline ``offset`` px off the real one; the photometric cube's arrays."""
    from rover_photogrammetry.ibr.photometry import SHADOW_LIT, SHADOW_SHADOW, SURFACE_TERRAIN
    rng = np.random.default_rng(3)
    albedo = 0.7 + 0.3 * rng.random((H, W, 1))
    lit = (np.array([170.0, 115.0, 80.0]) * albedo).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    real = (xx > 120) & (xx < 380) & (yy > 100) & (yy < 300)
    g = np.stack([1.8 + 0.6 * (xx - 120) / 260.0, 2.0 + 0.6 * (xx - 120) / 260.0, 2.2 + 0.6 * (xx - 120) / 260.0], -1)
    img = np.where(real[..., None], lit / g, lit).astype(np.float32)
    model = (xx > 120 + offset) & (xx < 380 + offset) & (yy > 100 - offset) & (yy < 300 - offset)
    pm = {"surface": np.full((H, W), SURFACE_TERRAIN, np.uint8),
          "shadow_all": np.where(model, SHADOW_SHADOW, SHADOW_LIT).astype(np.uint8),
          "shadow": np.full((H, W), SHADOW_LIT, np.uint8)}
    return img, lit, real, pm


def _small_relight_constants(SF):
    keep = (SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.SNAP_RING_PX, SF.SNAP_SIGMA_PX, SF.GAIN_RING_SIGMA_PX)
    SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.SNAP_RING_PX, SF.SNAP_SIGMA_PX, SF.GAIN_RING_SIGMA_PX = (6, 30), 60, 120, 30, 16, 12
    return keep


def _restore(SF, keep):
    SF.RING_PX, SF.TILE_PX, SF.TILE_MIN_PX, SF.SNAP_RING_PX, SF.SNAP_SIGMA_PX, SF.GAIN_RING_SIGMA_PX = keep


def test_relight_snaps_the_outline_and_follows_the_shadows_depth():
    """4 Dec 2026, evening (Sol0474's renders): the relit shadow meets the lit ground along the real outline - no
    bright rim where the model's outline is off, no dark penumbra line - and where the shadow is deeper the gain is
    higher (one gain per frame left patches lighter or darker than their lit neighbors)."""
    from rover_photogrammetry.ibr import shadow_fill as SF
    img, lit, real, pm = _relight_scene()
    usable = ~real                                              # the mask took the real shadow away
    keep = _small_relight_constants(SF)
    try:
        params, rec = SF.relight_factors(img, pm, usable, np.zeros(real.shape, bool))
    finally:
        _restore(SF, keep)
    assert params is not None and rec["snapped_px"] > 0
    new = SF.apply_relight(img, params)
    ratio = new / lit
    inside = real.copy()
    inside[:, :] &= True
    yy, xx = np.mgrid[0:real.shape[0], 0:real.shape[1]]
    for x0, x1 in ((130, 200), (300, 370)):                     # the shallow and the deep side, both matched
        sel = real & (xx > x0) & (xx < x1) & (yy > 110) & (yy < 290)
        assert np.median(ratio[sel], axis=0) == pytest.approx([1.0, 1.0, 1.0], abs=0.08)
    rim = (np.abs(xx - 120) <= 2) & (yy > 110) & (yy < 290)     # the real outline, where the model was 4 px off
    assert abs(float(np.median(ratio[rim])) - 1.0) < 0.12
    admit = SF._unpack(params["admit"], params["shape"])
    assert admit[real & (xx > 130) & (yy > 110) & (yy < 290)].mean() > 0.95 and not admit[~real & (np.abs(xx - 120) > 6)].any()


def test_relight_keeps_uint8_frames_uint8():
    from rover_photogrammetry.ibr import shadow_fill as SF
    img, lit, real, pm = _relight_scene()
    keep = _small_relight_constants(SF)
    try:
        params, _ = SF.relight_factors(img, pm, ~real, np.zeros(real.shape, bool))
    finally:
        _restore(SF, keep)
    out = SF.apply_relight(np.clip(img, 0, 255).astype(np.uint8), params)
    assert out.dtype == np.uint8 and out[real].mean() > img[real].mean() * 1.5


def test_a_source_relit_in_place_gives_its_shadow_back(tmp_path):
    """The relit frame takes part in every render: SourceImage.rgb applies the factors and edge_distance counts the
    shadow the mask took away as usable."""
    import cv2
    from types import SimpleNamespace
    from rover_photogrammetry.ibr import shadow_fill as SF
    from rover_photogrammetry.ibr.ods import SourceImage
    img, lit, real, pm = _relight_scene()
    H, W = real.shape
    f_img, f_mask = tmp_path / "NLF_test.png", tmp_path / "NLF_test.png.png"
    cv2.imwrite(str(f_img), np.clip(img[..., ::-1], 0, 255).astype(np.uint8))
    cv2.imwrite(str(f_mask), np.where(real, 0, 255).astype(np.uint8))
    cam = SimpleNamespace(width=W, height=H)
    src = SourceImage("NLF_test.png", cam, np.eye(3), np.zeros(3), f_img, f_mask, 1.0)
    before = src.edge_distance().copy()
    src.release()
    keep = _small_relight_constants(SF)
    try:
        rec = SF.relight_source_in_place(src, pm)
    finally:
        _restore(SF, keep)
    assert src.relight is not None and rec["relit_share"] > 0.2
    assert src._rgb is None and src._dist is None                # released: the next read applies the relight
    yy, xx = np.mgrid[0:H, 0:W]
    deep = real & (xx > 140) & (xx < 360) & (yy > 120) & (yy < 280)
    assert (before[deep] <= 0).all() and (src.edge_distance()[deep] > 0).all()
    assert src.rgb()[deep].mean() > 1.6 * img[deep].mean()
    assert SF.relit_in_sources([src]) and src.light_state()["relight"] is None


def test_relight_sources_takes_the_stations_own_frames_not_the_context(tmp_path):
    import cv2
    from types import SimpleNamespace
    from rover_photogrammetry.ibr import shadow_fill as SF
    from rover_photogrammetry.ibr.ods import SourceImage
    img, lit, real, pm = _relight_scene()
    H, W = real.shape
    phot = tmp_path / "photometry"
    phot.mkdir()
    srcs = []
    for name, ctx in (("NLF_own.png", False), ("NRF_ctx.png", True)):
        f_img, f_mask = tmp_path / name, tmp_path / (name + ".png")
        cv2.imwrite(str(f_img), np.clip(img[..., ::-1], 0, 255).astype(np.uint8))
        cv2.imwrite(str(f_mask), np.where(real, 0, 255).astype(np.uint8))
        np.savez_compressed(phot / (name[:-4] + ".npz"), **{k: v for k, v in pm.items()})
        s = SourceImage(name, SimpleNamespace(width=W, height=H), np.eye(3), np.zeros(3), f_img, f_mask, 1.0)
        s.context = ctx
        srcs.append(s)
    keep = _small_relight_constants(SF)
    try:
        rec = SF.relight_sources(srcs, phot)
    finally:
        _restore(SF, keep)
    assert rec["relit"] == 1 and srcs[0].relight is not None and srcs[1].relight is None
    assert [r["frame"] for r in rec["frames"]] == ["NLF_own.png"]


def test_the_phase_gain_is_rebuilt_from_its_record():
    """5 Dec 2026 (Christian: the correction "tracked, tracible through the chain and reversable when needed"): the
    record an image keeps - the Sun in the camera frame, the direct share, the strength, the model - gives the gain
    map back with the camera model; stored x gain is the value before."""
    import numpy as np
    import pytest
    from rover_photogrammetry import phase
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    sun = np.array([0.1, -0.5, -0.86]); sun /= np.linalg.norm(sun)       # behind the camera: the surge is in the frame
    g = phase.phase_map(K, np.zeros(5), 640, 480, sun)
    gain = phase.phase_gain(g, 0.6, 0.5, phase.PHASE_MODEL)
    rec = {"sun_camera": sun.tolist(), "width": 640, "height": 480, "direct_share": 0.6, "strength": 0.5,
           "model": dict(phase.PHASE_MODEL)}
    back = phase.gain_from_record(rec, K, np.zeros(5))
    assert back.shape == gain.shape and np.allclose(back, gain, rtol=1e-6)
    assert float(gain.max() / gain.min()) > 1.05                          # there is something to undo
    rad = np.full(gain.shape, 1000.0, np.float32)
    assert np.allclose((rad / gain) * back, rad, rtol=1e-5)
    with pytest.raises(ValueError):
        phase.gain_from_record({"strength": 0.5}, K, np.zeros(5))
