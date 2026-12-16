"""1.1.4: the per-pixel geometry input of the mask network (rpp.mask.geometry_maps; ConvNeXtSeg geo_channels and
camera_groups; the lookup prior by sequence fold; the trainer's splits)."""
import json
import math

import numpy as np
import pytest

from rpp.cmod import CameraModel
from rpp.mask import geometry_maps as G

IX = {n: i for i, n in enumerate(G.BASE_NAMES)}
NAV = "NLF_0461_0707870000_000RAD_N0260630NCAM03461_0A0195J01"


def _camera(C=(0.8, 0.3, -2.0), az_deg=20.0, down_deg=25.0, f=600.0, w=320, h=240, roll_deg=0.0):
    """A CAHV camera in the rover frame (+x forward, +y starboard, +z down), looking az to starboard and down."""
    a, e, r = math.radians(az_deg), math.radians(down_deg), math.radians(roll_deg)
    A = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    Hh = np.cross([0.0, 0.0, 1.0], A)
    Hh /= np.linalg.norm(Hh)
    Vv = np.cross(A, Hh)
    Hh, Vv = math.cos(r) * Hh + math.sin(r) * Vv, math.cos(r) * Vv - math.sin(r) * Hh
    return CameraModel(np.array(C), A, f * Hh + (w - 1) / 2 * A, f * Vv + (h - 1) / 2 * A, width=w, height=h), (h, w)


def test_the_channels_of_a_camera_and_the_shadow_coordinates():
    cm, (h, w) = _camera()
    sun = np.array([-math.cos(math.radians(30)), 0.0, -math.sin(math.radians(30))])    # behind the rover, 30 deg up
    g = G.camera_geometry(cm, h, w, sun, stem=NAV)
    m = g["maps"]
    assert m.shape == (len(G.BASE_NAMES),) + G.grid_size(h, w) and m.dtype == np.float32
    assert np.all(m[IX["geometry_valid"]] == 1) and g["valid_share"] == 1.0
    assert g["group"] == G.CAMERA_GROUPS.index("NL")
    assert abs(math.exp(g["log_hfov"]) - 2 * math.atan(159.5 / 600.0)) < 2e-3
    d = m[IX["ray_x"]:IX["ray_z"] + 1]
    assert np.allclose(np.linalg.norm(d, axis=0), 1.0, atol=1e-5)
    assert np.allclose(m[IX["sin_sun_elevation"]], 0.5, atol=1e-6)
    # the shadow direction is +x: along = the ground point's x from under the camera, across = its y
    gh, gw = m.shape[1:]
    c = m[:, gh // 2, gw // 2]
    t = 2.0 / c[IX["ray_z"]]
    assert c[IX["ground_hit"]] == 1
    assert abs(c[IX["shadow_along"]] * G.GROUND_CLIP_M - t * c[IX["ray_x"]]) < 1e-3
    assert abs(c[IX["shadow_across"]] * G.GROUND_CLIP_M - t * c[IX["ray_y"]]) < 1e-3
    assert np.abs(m[IX["shadow_along"]]).max() <= 1.0
    # the camera's own shadow: 2 m / tan(30 deg) along, 0 across - the ray to it looks away from the Sun
    k = np.argmax(m[IX["cos_antisolar"]])
    assert m[IX["cos_antisolar"]].ravel()[k] > 0.9


def test_roll_and_the_cameras_own_model_are_in_the_rays():
    """rpi's geometry_probe.pixel_rays is a centered pinhole without roll; here H and V are the label's."""
    a, (h, w) = _camera(roll_deg=0.0)
    b, _ = _camera(roll_deg=20.0)
    ma, mb = G.camera_geometry(a, h, w)["maps"], G.camera_geometry(b, h, w)["maps"]
    gh, gw = ma.shape[1:]
    assert np.allclose(ma[1:4, gh // 2, gw // 2], mb[1:4, gh // 2, gw // 2], atol=2e-2)      # the boresight stays
    assert np.abs(ma[1:4, 0, 0] - mb[1:4, 0, 0]).max() > 0.05                                # the corners turn


def test_where_it_is_not_valid_every_channel_is_zero():
    d = np.zeros((4, 5, 3))
    d[..., 0] = 1.0
    ok = np.ones((4, 5), bool)
    ok[1, 2] = False
    m = G.ray_maps(d, [0.0, 0.0, -2.0], [0.3, 0.2, -0.9], ok)
    assert m[0, 1, 2] == 0 and np.abs(m[:, 1, 2]).max() == 0 and m[0].sum() == 19
    e = G.frame_geometry({}, 240, 320, stem="FLF_0461_0707870000_000RAD_N0260630FHAZ02008_0A0195J01")
    assert np.abs(e["maps"]).max() == 0 and e["group"] == G.CAMERA_GROUPS.index("FL") and e["valid_share"] == 0


def test_camera_groups_and_their_flip():
    names = {"NL": NAV, "ZR": "ZR0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01",
             "RL": "RLF_0461_0707870000_000RAD_N0260630RHAZ02008_0A0195J01",
             "WATSON": "SI1_0461_0707870000_000RAD_N0260630SRLC00001_0000LMJ01", "MSL_NL": "NLB_448822957RAD_F0440000NCAM00354M1"}
    for k, v in names.items():
        assert G.CAMERA_GROUPS[G.camera_group(v)] == k
    assert G.camera_group("something_else") == 0
    assert G.CAMERA_GROUPS[G.camera_group("NLMV0413_0703611573_929RAD_N0220712VCE_15901_0A02LLJ01")] == "NL"
    flips = {"NL": "NR", "ZR": "ZL", "RL": "RR", "WATSON": "WATSON", "MSL_NL": "MSL_NR", "OTHER": "OTHER"}
    for a, b in flips.items():
        assert G.CAMERA_GROUPS[G.flip_group(G.CAMERA_GROUPS.index(a))] == b


def test_a_flip_is_the_mirror_of_the_scene():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(5, 7, 3))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    C, sun = np.array([0.7, 0.4, -1.9]), np.array([0.3, -0.6, -0.7])
    mir = np.array([1.0, -1.0, 1.0])
    a = G.flip(G.ray_maps(d, C, sun), G.BASE_NAMES)
    b = G.ray_maps((d * mir)[:, ::-1], C * mir, sun * mir)
    assert np.allclose(a, b, atol=1e-5)


def test_a_view_of_a_crop_is_the_crops_own_geometry():
    cm, (h, w) = _camera(w=640, h=480)
    full = G.camera_geometry(cm, h, w, size=(60, 80))["maps"]
    box = (100, 340, 200, 520)                                   # y0, y1, x0, x1
    v = G.view(full, (h, w), (240, 320), box)
    assert v.shape == (len(G.BASE_NAMES), 60, 80)
    xs = box[2] + (np.arange(80) + 0.5) * 4 - 0.5
    ys = box[0] + (np.arange(60) + 0.5) * 4 - 0.5
    X, Y = np.meshgrid(xs, ys)
    from rpp.cmod import _rays_of
    d = _rays_of(cm, np.stack([X.ravel(), Y.ravel()], 1)).reshape(60, 80, 3)
    assert np.abs(np.moveaxis(d, -1, 0) - v[1:4]).max() < 2e-3
    padded = G.view(full, (h, w), (240, 320), None, (256, 400))
    assert padded.shape == (len(G.BASE_NAMES), 64, 100) and padded[0, :60, :80].min() == 1 and padded[0, :, 80:].max() == 0


def test_names_select_and_the_files(tmp_path):
    assert G.names_for(["rays"]) == ["geometry_valid", "ray_x", "ray_y", "ray_z"]
    assert G.names_for(["rays", "prior", "sun", "ground"])[-1] == "prior_masked" and len(G.names_for(["rays", "prior", "sun", "ground"])) == 10
    with pytest.raises(ValueError):
        G.names_for(["nothing"])
    cm, (h, w) = _camera()
    g = G.camera_geometry(cm, h, w, [0.2, 0.1, -0.9], stem=NAV)
    G.save(tmp_path / "a.npz", g)
    r = G.load(tmp_path / "a.npz")
    assert r["group"] == g["group"] and np.abs(r["maps"] - g["maps"]).max() < 2e-3 and G.load(tmp_path / "none.npz") is None
    s = G.select(dict(g, prior=np.full(g["maps"].shape[1:], 0.25, np.float32)), G.names_for(["rays", "prior"]))
    assert s.shape[0] == 5 and np.allclose(s[4], 0.25) and np.allclose(s[1:4], g["maps"][1:4])
    assert np.abs(G.select(g, G.names_for(["rays", "prior"]))[4]).max() == 0          # no table: the prior is 0


def test_the_prior_table_never_shows_a_frame_its_own_sequence(tmp_path):
    cm, (h, w) = _camera()
    g = G.camera_geometry(cm, h, w, stem=NAV)
    shape = g["maps"].shape[1:]
    t = G.PriorTable(bin_deg=2.0, folds=5, strength_px=1.0)
    seqs = [f"NLF_NCAM{i:05d}" for i in range(40)]
    one, zero = np.ones(shape, np.float32), np.zeros(shape, np.float32)
    odd = next(s for s in seqs if t.fold_of(s) == t.fold_of(seqs[0]) and s != seqs[0])
    for s in seqs:
        if s not in (seqs[0], odd):
            t.add(g, zero, one, s)                               # everywhere else: never masked
    t.add(g, one, one, seqs[0])                                  # this sequence alone: always masked
    assert t.lookup(g, seqs[0]).max() < 0.05                     # its own frame does not see its labels
    assert t.lookup(g, "NLF_NCAM99999").max() > 0.01             # a new sequence sees the whole table
    other = next(s for s in seqs if t.fold_of(s) != t.fold_of(seqs[0]))
    assert t.lookup(g, other).max() > 0.01
    t.save(tmp_path / "t.npz")
    u = G.PriorTable.load(tmp_path / "t.npz")
    assert np.allclose(u.lookup(g, seqs[0]), t.lookup(g, seqs[0])) and u.sequences == t.sequences
    e = G.empty_geometry(shape, NAV)
    assert t.lookup(e).max() == 0


def test_step_0_is_the_base_model_to_1e_5():
    """Christian, 11 Dec 2026: "A test must check that at step 0 the outputs equal the base model's to within 1e-5"."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask import multiclass as mc
    from rpp.mask.model import DEFAULT_CARD, ConvNeXtSeg
    torch.manual_seed(0)
    base = ConvNeXtSeg(stride4=True, num_outputs=5).eval()
    card = dict(DEFAULT_CARD, backbone="convnext_tiny", fpn_width=256, stride4=True, stride2=False, classes=list(mc.CLASSES))
    x = torch.randn(2, 3, 128, 160)
    cam = (torch.tensor([1, 4]), torch.tensor([0.5, -1.9]))
    with torch.no_grad():
        z0 = base(x)
        for groups in (["rays"], ["rays", "prior"], ["rays", "prior", "sun", "ground"], []):
            model, c2 = mc.add_geometry(base, card, groups)
            model.eval()
            n = len(G.names_for(groups)) if groups else 0
            assert model.geo_channels == n and (c2.get("geometry_maps") or []) == (G.names_for(groups) if groups else [])
            assert c2["camera_groups"] == list(G.CAMERA_GROUPS)
            g = torch.randn(2, n, 32, 40) if n else None
            assert (model(x, None, g, cam) - z0).abs().max() < 1e-5
            assert (model(x) - z0).abs().max() < 1e-5
        # and then each new input moves the output once its joining weights are not zero
        model, _ = mc.add_geometry(base, card, ["rays"])
        model.eval()
        g = torch.randn(2, 4, 32, 40)
        model.geo4.weight.normal_(0, 0.05)
        assert (model(x, None, g, cam) - z0).abs().max() > 1e-4 and (model(x) - z0).abs().max() < 1e-5
        model.geo4.weight.zero_()
        model.bb.stem_0.weight[:, 3:].normal_(0, 0.05)
        assert (model(x, None, g, cam) - z0).abs().max() > 1e-4 and (model(x) - z0).abs().max() < 1e-5
        model.bb.stem_0.weight[:, 3:].zero_()
        model.cam_film[-1].weight.normal_(0, 0.05)
        za = model(x, None, g, cam)
        zb = model(x, None, g, (torch.tensor([2, 3]), cam[1]))
        assert (za - z0).abs().max() > 1e-4 and (za - zb).abs().max() > 1e-5
    with pytest.raises(RuntimeError):
        model.load_without_geometry({k: v for k, v in base.state_dict().items() if not k.startswith("head.")})


def test_a_model_with_geometry_saves_loads_and_infers(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask import multiclass as mc
    from rpp.mask.infer import predict_probability
    from rpp.mask.model import DEFAULT_CARD, ConvNeXtSeg
    torch.manual_seed(1)
    card = dict(DEFAULT_CARD, backbone="convnext_tiny", fpn_width=256, stride4=True, stride2=False, classes=list(mc.CLASSES),
                input_size=160, canvas=[160, 128], quad_split_above=None)
    model, card = mc.add_geometry(ConvNeXtSeg(stride4=True, num_outputs=5), card, ["rays", "sun", "ground"])
    with torch.no_grad():
        model.geo4.weight.normal_(0, 0.05)
    mc.save(model, card, tmp_path / "m.pt")
    m2, c2 = mc.load(tmp_path / "m.pt")
    assert m2.geo_channels == 9 and m2.camera_groups == len(G.CAMERA_GROUPS)
    cm, (h, w) = _camera(w=320, h=240)
    geo = G.camera_geometry(cm, h, w, [0.2, 0.1, -0.9], stem=NAV)
    img = np.random.default_rng(0).uniform(0, 255, (h, w, 3)).astype(np.float32)
    za, zb = mc.logits(m2, c2, img), mc.logits(m2, c2, img, geo=geo)
    assert za.shape == (h, w, 5) and np.abs(za - zb).max() > 1e-4
    p = predict_probability(m2, c2, img, geo=geo)
    q = predict_probability(m2, c2, img, quad_split_above=200, geo=geo)
    assert p.shape == q.shape == (h, w) and np.isfinite(q).all()


def test_the_trainers_splits_keep_held_out_sequences_out(tmp_path):
    from PIL import Image
    from rpp_studies.mask_training import multiclass as st
    (tmp_path / "set" / "images").mkdir(parents=True)
    (tmp_path / "set" / "masks").mkdir()
    (tmp_path / "hand").mkdir()
    stems = [f"NLF_{100 + i:04d}_0700000{i:03d}_000RAD_N0260630NCAM{i // 2:05d}_0A0195J01" for i in range(40)]
    for s in stems:
        for d in ("images", "masks"):
            Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / "set" / d / f"{s}.png")
    hand = stems[:8]
    for s in hand:
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / "hand" / f"{s}.png")
    card = tmp_path / "best.json"
    card.write_text(json.dumps({"held_out_frames": hand[:2]}), encoding="utf-8")
    sp = st.splits(tmp_path / "set", tmp_path / "hand", 0.25, 0, str(card), 0.25)
    assert sp["held"] == hand[:2] and sp["fit"] == hand[2:]
    seq = st.mc.sequence_of
    out = {seq(s) for s in sp["held"]} | {seq(s) for s in sp["held_binary"]}
    assert sp["held_binary"] and not out & {seq(s) for s in sp["binary_fit"]}                 # nothing of a held-out sequence trains
    assert not {seq(s) for s in sp["held_binary"]} & {seq(s) for s in sp["fit"]}             # nor is a fitted sequence scored


def test_the_pipelines_call_carries_the_geometry_without_a_change_to_rpp_image():
    """rpp.image is in the stations' code key: vector_for_card hands the maps over inside the vector it returned before."""
    from rpp.mask.sun_input import FrameGeometry, vector_for_card
    assert vector_for_card({"backbone": "convnext_tiny"}, {}) is None
    cm, _ = _camera()
    label = {"IMAGE": {"LINES": 240, "LINE_SAMPLES": 320},
             "GEOMETRIC_CAMERA_MODEL": {"MODEL_TYPE": "CAHV", "REFERENCE_COORD_SYSTEM_NAME": "ROVER_NAV_FRAME",
                                        "MODEL_COMPONENT_1": list(cm.C), "MODEL_COMPONENT_2": list(cm.A),
                                        "MODEL_COMPONENT_3": list(cm.H), "MODEL_COMPONENT_4": list(cm.V)}}
    v = vector_for_card({"geometry_maps": G.names_for(["rays"]), "camera_groups": list(G.CAMERA_GROUPS)}, label, stem=NAV)
    assert isinstance(v, FrameGeometry) and list(v) == [] and v.geo["valid_share"] == 1.0 and v.geo["group"] == 1
    assert v.geo["maps"].shape[1:] == G.grid_size(240, 320)


def test_no_data_has_no_geometry():
    """Christian, 11 Dec 2026, 16:35: the geometry must leave out the no-data pixels (the padding to the detector frame)."""
    m = np.ones((4, 8, 10), np.float32)
    nd = np.zeros((32, 40), bool)
    nd[:, 20:] = True                                            # the right half is padding
    out = G.blank_nodata(m, nd)
    assert out[:, :, :5].min() == 1 and out[:, :, 5:].max() == 0
    assert G.blank_nodata(m, None) is m


def test_the_trainer_and_inference_blank_the_padding(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask import multiclass as mc
    from rpp.mask.infer import geometry_inputs
    from rpp.mask.model import DEFAULT_CARD, ConvNeXtSeg
    card = dict(DEFAULT_CARD, backbone="convnext_tiny", fpn_width=256, stride4=True, stride2=False, classes=list(mc.CLASSES),
                input_size=160, canvas=[160, 128], quad_split_above=None)
    model, card = mc.add_geometry(ConvNeXtSeg(stride4=True, num_outputs=5), card, ["rays"])
    cm, (h, w) = _camera(w=320, h=240)
    geo = G.camera_geometry(cm, h, w, stem=NAV)
    nd = np.zeros((128, 160), np.uint8)
    nd[:, 60:] = 1
    g, _ = geometry_inputs(model, card, dict(geo, nodata_view=nd), (h, w), (120, 160), (128, 160), "cpu")
    assert card["geometry_nodata_blank"]
    g0, _ = geometry_inputs(model, dict(card, geometry_nodata_blank=False), dict(geo, nodata_view=nd), (h, w), (120, 160), (128, 160), "cpu")
    assert g0[0, 0, :30, :].min() == 1                           # a model trained without the rule is fed as it was trained
    assert g[0, 0, :30, :15].min() == 1 and g[0, :, :, 15:].abs().max() == 0 and g[0, :, 30:].abs().max() == 0   # 120 of 128 rows hold the image


def test_a_rear_hazcam_cahvore_with_pupil_terms_keeps_its_rays():
    """dev2: the check projects 10 m out; the non-central rear Hazcam model of sol 461 (tests/test_hazcam.py) passes."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_hazcam import FLF_0461, RLF_0461
    for gcm, (w, h), least in ((RLF_0461, (1280, 960), 0.95), (FLF_0461, (5120, 3840), 0.95)):
        g = G.camera_geometry(CameraModel.from_label(gcm), h, w)
        assert g["valid_share"] >= least, g["valid_share"]


def test_mask_v6p5_starts_out_as_the_lookup_prior(tmp_path):
    """Christian, 11 Dec 2026, 19:19: v6.5 on a fresh ConvNeXt, "start knowing the ... rover pointing info": the lookup
    prior added as a log-odds, the head at zero - at step 0 the side is the prior's, keep where there is no geometry."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask import multiclass as mc
    from rpp.mask.model import DEFAULT_CARD, PRIOR_CLIP
    template = dict(DEFAULT_CARD, backbone="convnext_tiny", fpn_width=256, stride4=True, stride2=False,
                    classes=list(mc.CLASSES), input_size=160, canvas=[160, 128], quad_split_above=None,
                    init_from="v5.2", side_iou_at_init={"60": 0.97})
    torch.manual_seed(2)
    model, card = mc.fresh(template, ["rays", "prior", "sun", "ground"], pretrained=False)
    model.eval()
    names = card["geometry_maps"]
    assert card["prior_start"] and "side_iou_at_init" not in card and card["init_from"].startswith("imagenet")
    ip, iv = names.index("prior_masked"), names.index("geometry_valid")
    g = torch.zeros(2, len(names), 32, 40)
    p = torch.rand(2, 32, 40) * 0.98 + 0.01
    g[:, ip], g[:, iv] = p, 1.0
    g[1, iv, :, :20] = 0.0                                       # no geometry on the left half of frame 2
    x = torch.randn(2, 3, 128, 160)
    cam = (torch.tensor([1, 3]), torch.tensor([0.5, -1.9]))
    with torch.no_grad():
        side = mc.side_logit_torch(model(x, None, g, cam))[:, 0]
        want = torch.nn.functional.interpolate(-torch.logit(g[:, [ip]].clamp(PRIOR_CLIP, 1 - PRIOR_CLIP)),     # at stride 4,
                                               size=(128, 160), mode="bilinear", align_corners=False)[:, 0]  # then up
        assert (side[0] - want[0]).abs().max() < 1e-4
        assert side[1, :, :70].abs().max() < 1e-4                # no geometry: even odds (the threshold keeps it)
        assert (side[1, :, 90:] - want[1, :, 90:]).abs().max() < 1e-4
        assert mc.side_logit_torch(model(x))[:, 0].abs().max() < 1e-4      # no maps at all: no prior
        model.prior_scale.fill_(0.5)
        assert (mc.side_logit_torch(model(x, None, g, cam))[0, 0] - 0.5 * want[0]).abs().max() < 1e-4
    mc.save(model, card, tmp_path / "v65.pt")
    m2, c2 = mc.load(tmp_path / "v65.pt")
    assert m2.prior_start == (ip, iv) and abs(float(m2.prior_scale) - 0.5) < 1e-6
    with pytest.raises(ValueError):
        mc.fresh(template, ["rays"], pretrained=False)            # the prior start needs the prior channel


def test_stride2_and_two_spare_outputs_start_as_the_prior_too(tmp_path):
    """Christian, 11 Dec 2026, 19:48: the stride-2 refinement for the multi-class head, and a seventh and an eighth class
    to be defined later - both inert at the start: the side is still the prior's, the spares nearly impossible."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from rpp.mask import multiclass as mc
    from rpp.mask.model import DEFAULT_CARD, PRIOR_CLIP, ConvNeXtSeg
    template = dict(DEFAULT_CARD, backbone="convnext_tiny", fpn_width=256, stride4=True, stride2=False,
                    classes=list(mc.CLASSES), codes={str(k): v for k, v in mc.CODES.items()}, input_size=160,
                    canvas=[160, 128], quad_split_above=None)
    torch.manual_seed(3)
    model, card = mc.fresh(template, ["rays", "prior"], pretrained=False, stride2=True, spare=2)
    model.eval()
    assert card["stride2"] and card["classes"][5:] == list(mc.SPARE_NAMES) and card["codes"]["7"] == "unassigned_7"
    names = card["geometry_maps"]
    ip, iv = names.index("prior_masked"), names.index("geometry_valid")
    g = torch.zeros(1, len(names), 32, 40)
    g[:, ip], g[:, iv] = torch.rand(1, 32, 40) * 0.9 + 0.05, 1.0
    x = torch.randn(1, 3, 128, 160)
    with torch.no_grad():
        z = model(x, None, g, (torch.tensor([2]), torch.tensor([0.1])))
        assert z.shape[1] == 7
        # the stride-2 path: the stride-4 logit (with the prior) upsampled twice, bilinear - the correction is zero
        lo = torch.nn.functional.interpolate(-torch.logit(g[:, [ip]].clamp(PRIOR_CLIP, 1 - PRIOR_CLIP)), size=(64, 80),
                                             mode="bilinear", align_corners=False)
        want = torch.nn.functional.interpolate(lo, size=(128, 160), mode="bilinear", align_corners=False)[:, 0]
        assert (mc.side_logit_torch(z)[:, 0] - want).abs().max() < 1e-4
        p = torch.softmax(z, 1)
        assert p[:, 5:].max() < 1e-3                           # the spares: nearly impossible until labels train them
        model.refine2[-1].weight.normal_(0, 0.05)
        assert (model(x, None, g, (torch.tensor([2]), torch.tensor([0.1]))) - z).abs().max() > 1e-4
    mc.save(model, card, tmp_path / "s2.pt")
    m2, c2 = mc.load(tmp_path / "s2.pt")
    assert m2.num_outputs == 7 and m2.stride2
    lab = mc.labels_from_logits(np.random.default_rng(0).normal(size=(8, 8, 7)).astype(np.float32), 0.4)
    assert lab.min() >= 1 and lab.max() <= 5                    # labels never take a spare code
    binary = ConvNeXtSeg(stride4=True, stride2=True)            # a binary stride-2 checkpoint keeps its shapes
    from rpp.mask.model import S2_CHANNELS, S2_WIDTH
    assert binary.refine2[0].in_channels == S2_WIDTH + S2_CHANNELS + 1 and binary.refine2[-1].out_channels == 1


def test_the_imagenet_weights_are_found_without_the_hub(tmp_path, monkeypatch):
    """12 Dec 2026: mask v6.5's first start failed - the hub download failed and the cache was never tried."""
    pytest.importorskip("torch")
    from rpp.mask.model import find_pretrained_file
    monkeypatch.delenv("RPP_IMAGENET_WEIGHTS", raising=False)
    monkeypatch.delenv("RPP_CHECKPOINTS", raising=False)
    snap = tmp_path / "hub" / "models--timm--convnext_tiny.fb_in22k" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    # 1.1.5.dev24 (14 Dec: on the PC it found D:\code\RPP\checkpoints' own copy first): the PC's checkpoint folders,
    # which find_pretrained_file tries before the cache, are taken as empty here
    import pathlib
    real = pathlib.Path.is_file
    monkeypatch.setattr(pathlib.Path, "is_file",
                        lambda self: False if str(self).lower().startswith("d:\\code\\") else real(self))
    p, tried = find_pretrained_file("convnext_tiny")
    assert p == str(snap / "model.safetensors") and tried
    own = tmp_path / "mine.safetensors"
    own.write_bytes(b"y")
    monkeypatch.setenv("RPP_IMAGENET_WEIGHTS", str(own))
    assert find_pretrained_file("convnext_tiny")[0] == str(own)
