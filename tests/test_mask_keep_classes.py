"""1.1.5.dev25 (Christian, 17 Dec 2026: "Include rover shadows in the SfM alignments so that it has more terrain to
work with"; 16 Dec: the SfM masking excludes the sky): a multi-class model's include probability is the summed
softmax of masking.keep_classes, and its class map is kept."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rover_photogrammetry.mask import infer as I                                    # noqa: E402

CARD = {"classes": ["hardware", "boom", "rover_shadow", "terrain", "sky"], "input_size": 64, "canvas": [64, 48],
        "normalisation": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}, "quad_split_above": None}


class Fake(torch.nn.Module):
    """Five logits: the left third hardware, the middle third rover shadow, the right third sky (top) / terrain."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, s=None, g=None, c=None):
        n, _, h, w = x.shape
        z = torch.full((n, 5, h, w), -4.0)
        z[:, 0, :, : w // 3] = 4.0
        z[:, 2, :, w // 3: 2 * w // 3] = 4.0
        z[:, 4, : h // 2, 2 * w // 3:] = 4.0
        z[:, 3, h // 2:, 2 * w // 3:] = 4.0
        return z


def _run(keep):
    img = np.full((48, 64, 3), 100, np.uint8)
    out = []
    p = I.predict_probability(Fake(), CARD, img, keep=keep, classes_out=out)
    return p, out[0]


def test_default_keep_is_terrain_and_sky_and_class_map():
    p, cl = _run(None)
    assert p[:, :10].max() < 0.1 and p[:, 30].max() < 0.1          # hardware and shadow masked
    assert p[5, 60] > 0.9 and p[40, 60] > 0.9                      # sky and terrain kept
    assert cl[:, 5].tolist() == [1] * 48 and cl[0, 30] == 3 and cl[5, 60] == 5 and cl[40, 60] == 4


def test_sfm_keep_terrain_and_rover_shadow():
    p, _ = _run(["terrain", "rover_shadow"])
    assert p[:, :10].max() < 0.1                                   # hardware masked
    assert p[:, 30].min() > 0.9                                    # the rover's shadow kept: terrain for the SfM
    assert p[5, 60] < 0.1 and p[40, 60] > 0.9                      # sky masked, terrain kept


def test_terrain_plus_sky_is_the_side_rule_exactly():
    z = torch.randn(1, 5, 8, 8)
    from rover_photogrammetry.mask.multiclass import side_logit_torch
    a = torch.sigmoid(side_logit_torch(z))
    b = I.keep_probability(z, [3, 4])
    assert torch.allclose(a, b, atol=1e-6)
    assert I.keep_indices(CARD, ["sky", "terrain"]) is None and I.keep_indices(CARD, None) is None


@pytest.mark.parametrize("bad", [["hardware", "terrain"], ["boom"], [], ["grass"]])
def test_keep_classes_refused(bad):
    with pytest.raises(ValueError):
        I.keep_indices(CARD, bad)


def test_config_default_and_validation():
    import rover_photogrammetry
    cfg = rover_photogrammetry.load_config({})
    assert cfg["masking"]["keep_classes"] == ["terrain", "rover_shadow"] and cfg["export"]["write_mask_classes"]
    assert rover_photogrammetry.load_config({"masking": {"keep_classes": None}})["masking"]["keep_classes"] is None
    for bad in (["hardware"], "terrain", ["terrain", "grass"]):
        with pytest.raises(ValueError):
            rover_photogrammetry.load_config({"masking": {"keep_classes": bad}})


def test_binary_model_ignores_keep():
    class B(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, s=None, g=None, c=None):
            return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), 3.0)
    card = {k: v for k, v in CARD.items() if k != "classes"}
    out = []
    p = I.predict_probability(B(), card, np.full((48, 64, 3), 9, np.uint8), keep=["terrain", "rover_shadow"], classes_out=out)
    assert p.min() > 0.9 and out == []
