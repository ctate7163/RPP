"""1.1.3: the six-class rover-image model in rpp.mask.multiclass (from rpi's mc_convnext.py)."""
import json

import numpy as np
import pytest

from rpp.mask import multiclass as mc


def test_split_head_keeps_the_binary_side_exactly():
    rng = np.random.default_rng(0)
    w, b = rng.normal(size=(1, 16, 1, 1)), rng.normal(size=1)
    W, B = mc.split_head_weights(w, b)
    feats = rng.normal(size=(1000, 16))
    z = feats @ W.reshape(5, 16).T + B
    p_keep = 1 / (1 + np.exp(-mc.side_logit(z)))
    p_bin = 1 / (1 + np.exp(-(feats @ w.reshape(16) + b[0])))
    assert np.allclose(p_keep, p_bin, atol=1e-5)


def test_labels_sides_classes_and_nodata():
    z = np.zeros((2, 3, 5), np.float32)
    z[0, 0, 4] = 9          # sky
    z[0, 1, 1] = 9          # boom
    z[0, 2, 2] = 9          # shadow
    z[1, :, 3] = 9          # terrain
    rgb = np.full((2, 3, 3), 100, np.uint8)
    rgb[1, 0] = 0           # a zero pixel on the edge: no data
    lab = mc.labels_from_logits(z, 0.4, mc.nodata_mask(rgb))
    assert lab.tolist() == [[5, 2, 3], [0, 4, 4]]


def test_holdout_is_by_whole_sequence():
    stems = [f"NLF_0001_x_N00NCAM0000{i % 3}_a{i}" for i in range(9)]
    fit, held = mc.grouped_holdout(stems, 0.34, seed=1)
    assert held and fit and not ({mc.sequence_of(s) for s in fit} & {mc.sequence_of(s) for s in held})


def test_confusion_and_per_class():
    t = np.array([1, 1, 2, 4, 5, 255])
    p = np.array([1, 2, 1, 4, 5, 4])
    cm = mc.confusion(t, p)
    pc = mc.per_class(cm, {"hardware": 1})
    assert cm.sum() == 5 and pc["hardware"]["recall"] == 0.5 and pc["boom"]["recall"] == 0.0


torch = pytest.importorskip("torch")
pytest.importorskip("timm")


@pytest.fixture(scope="module")
def binary_ckpt(tmp_path_factory):
    from rpp.mask.model import ConvNeXtSeg, DEFAULT_CARD
    d = tmp_path_factory.mktemp("m")
    m = ConvNeXtSeg(stride4=True).eval()
    p = d / "bin.pt"
    torch.save({"model": m.state_dict()}, p)
    card = dict(DEFAULT_CARD, stride4=True, input_size=64, canvas=[64, 64], threshold=0.4)
    p.with_suffix(".json").write_text(json.dumps(card))
    return p


def test_from_binary_save_load_and_the_binary_pipeline(binary_ckpt, tmp_path):
    from rpp.mask.infer import predict_probability
    from rpp.mask.model import load_model
    model, card = mc.from_binary(binary_ckpt, noise=0.0)
    out = tmp_path / "mc.pt"
    mc.save(model, card, out)
    m2, c2 = mc.load(out)
    assert c2["classes"] == mc.CLASSES and m2.head[-1].out_channels == 5
    img = np.random.default_rng(1).integers(1, 255, (48, 64, 3)).astype(np.uint8)
    bm, bc = load_model(binary_ckpt)
    p_bin = predict_probability(bm, bc, img)
    p_mc = predict_probability(m2, c2, img)               # a multi-class model serves the binary pipeline
    assert np.abs(p_bin - p_mc).max() < 1e-4
    lab, conf = mc.predict_labels(img, m2, c2)
    assert lab.shape == img.shape[:2] and set(np.unique(lab)) <= {1, 2, 3, 4, 5}
    ev = mc.evaluate(m2, c2, [(img, lab), (img, lab)], ["NLF_0001_NCAM00001_a", "ZR0_0002_ZCAM00002_b"])
    assert ev["mean_recall"] == 1.0
    assert set(ev["per_camera"]) == {"navcam", "mastcam-z"} and ev["per_camera"]["navcam"]["frames"] == 1
    assert ev["per_frame"][1]["camera"] == "mastcam-z"


def test_cvat_boom_drawn_over_hardware_whatever_the_file_order():
    import xml.etree.ElementTree as ET
    from rpp_studies.mask_training import multiclass as tr

    def rle(box_w, box_h, on):          # a full box of ones
        return f"{0},{box_w * box_h}" if on else f"{box_w * box_h}"
    xml = ('<image name="a.jpg" width="10" height="10">'
           f'<mask label="boom" rle="{rle(4, 4, True)}" left="2" top="2" width="4" height="4" z_order="0"/>'
           f'<mask label="hardware" rle="{rle(10, 10, True)}" left="0" top="0" width="10" height="10" z_order="0"/>'
           '</image>')
    im = ET.fromstring(xml)
    inc = np.zeros((10, 10), bool)                               # all on the mask side
    lab, rec = tr.rasterize_cvat(im, inc, np.zeros((10, 10), bool), (10, 10))
    assert (lab[2:6, 2:6] == 2).all() and (lab == 1).sum() == 100 - 16
    assert rec["boom_inside_hardware"] == 1.0
