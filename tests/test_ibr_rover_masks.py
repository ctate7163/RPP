"""0.98.25: the mask model's rover masks for the panoramas where the block processed a frame without it."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rover_photogrammetry.ibr.rover_masks import DIR, ensure_rover_masks, mask_file, model_input, skipped_frames


def _block(tmp_path):
    root = tmp_path / "colmap"
    for d in ("images", "masks"):
        (root / d).mkdir(parents=True)
    proc = tmp_path / "processed"
    proc.mkdir()
    img = np.full((40, 60, 3), 120, np.uint8)
    img[:, :5] = 0                                                  # padding: no data
    for n in ("ZL0_A.png", "ZL0_B.png", "NLF_C.png"):
        cv2.imwrite(str(root / "images" / n), img)
        valid = np.full((40, 60), 255, np.uint8)
        valid[:, :5] = 0
        valid[0, :] = 0                                             # a block exclusion the new mask must keep
        cv2.imwrite(str(root / "masks" / (n + ".png")), valid)
    man = {"images": [
        {"source_product": "X/ZL0_A.IMG", "mask": {"inferred": False, "inference_skipped": True}},
        {"source_product": "X/ZL0_B.IMG", "mask": {"inferred": True, "inference_skipped": False}},
        {"source_product": "X/NLF_C.IMG", "mask": {"inferred": False, "inference_skipped": True}}]}
    (proc / "mppp_manifest_v0p98p24.json").write_text(json.dumps(man), encoding="utf-8")
    return SimpleNamespace(root=root, settings={"processed_dir": str(proc)})


def _rover_bottom(img, masking):
    m = np.full(img.shape[:2], 255, np.uint8)
    m[30:, :] = 0                                                   # the "rover": the bottom rows
    return m


def test_skipped_frames_come_from_the_manifest(tmp_path):
    assert skipped_frames(_block(tmp_path)) == {"ZL0_A.png", "NLF_C.png"}


def test_only_the_frames_made_without_the_model_get_a_mask_and_the_block_masks_stay(tmp_path):
    p = _block(tmp_path)
    before = cv2.imread(str(p.root / "masks" / "ZL0_A.png.png"), cv2.IMREAD_GRAYSCALE).copy()
    rep = ensure_rover_masks(p, ["ZL0_A.png", "ZL0_B.png"], infer=_rover_bottom)
    assert rep["skipped"] == 1 and rep["made"] == 1 and rep["have"] == ["ZL0_A.png"]
    m = cv2.imread(str(p.root / DIR / "ZL0_A.png.png"), cv2.IMREAD_GRAYSCALE)
    assert (m[30:] == 0).all()                                      # the rover out
    assert (m[:, :5] == 0).all() and (m[0] == 0).all()             # no data and the block's own exclusions kept
    assert (m[5:30, 10:] == 255).all()
    assert not (p.root / DIR / "ZL0_B.png.png").exists()
    assert (cv2.imread(str(p.root / "masks" / "ZL0_A.png.png"), cv2.IMREAD_GRAYSCALE) == before).all()
    assert mask_file(p.root, "ZL0_A.png") == p.root / DIR / "ZL0_A.png.png"
    assert mask_file(p.root, "ZL0_B.png") == p.root / "masks" / "ZL0_B.png.png"
    rec = json.loads((p.root / DIR / "masks_ibr.json").read_text(encoding="utf-8"))
    assert abs(rec["ZL0_A.png"]["kept"] - float((m > 0).mean())) < 1e-3


def test_masks_are_reused_and_made_again_when_forced(tmp_path):
    p = _block(tmp_path)
    ensure_rover_masks(p, ["ZL0_A.png"], infer=_rover_bottom)
    calls = []
    rep = ensure_rover_masks(p, ["ZL0_A.png"], infer=lambda i, m: calls.append(1) or _rover_bottom(i, m))
    assert rep["made"] == 0 and rep["have"] == ["ZL0_A.png"] and not calls
    rep = ensure_rover_masks(p, ["ZL0_A.png"], infer=lambda i, m: calls.append(1) or _rover_bottom(i, m), force=True)
    assert rep["made"] == 1 and calls == [1]


def test_without_torch_the_panorama_goes_on_with_the_block_masks(tmp_path):
    p = _block(tmp_path)

    def no_torch(img, masking):
        raise ImportError("No module named 'torch'")
    rep = ensure_rover_masks(p, ["ZL0_A.png", "NLF_C.png"], infer=no_torch)
    assert rep["made"] == 0 and set(rep["failed"]) == {"ZL0_A.png", "NLF_C.png"}
    assert mask_file(p.root, "ZL0_A.png") == p.root / "masks" / "ZL0_A.png.png"


def test_model_input_undoes_the_gamma_of_the_8bit_product():
    lin = np.array([[[16.0, 64.0, 200.0]]])
    g = 2.0
    enc = np.clip(lin, 0, None) ** (1 / g) * 256.0 ** (1 - 1 / g)
    assert np.allclose(model_input(enc, {"apply_gamma": True, "gamma": g}), lin, rtol=1e-4)
    assert np.allclose(model_input(lin, {"apply_gamma": False}), lin)


def test_the_hazcam_sunshade_is_added_in_front_of_and_above_the_lenses():
    """3 Dec 2026: PART_ADD's curved sunshade joins the body; its front edge is 6-9 cm ahead of and 1-2 cm above the
    front Hazcams (Sol0052's FLF / FRF centers in RMECH), and the visor clears the lenses."""
    from rover_photogrammetry.ibr import rover_model as RM
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")
    V, F, P, meta = RM.load_with_parts(None)
    add = {a["name"]: a for a in meta.get("added", [])}
    assert "front Hazcam sunshade" in add and add["front Hazcam sunshade"]["part"] == "body"
    names = [a["name"] for a in meta["added"]]
    i = names.index("front Hazcam sunshade")
    n_after = sum(a["faces"] for a in meta["added"][i + 1:])
    n = add["front Hazcam sunshade"]["faces"]
    sl = slice(len(F) - n_after - n, len(F) - n_after)
    Vs = V[np.unique(F[sl])]
    for C in (np.array([1.0134, -0.0068, 0.405]), np.array([0.9992, 0.2411, 0.3983])):
        ahead = Vs[(np.abs(Vs[:, 1] - C[1]) < 0.01)]
        assert len(ahead)
        front = ahead[np.argmax(ahead[:, 0])]
        assert 0.05 < front[0] - C[0] < 0.10 and 0.005 < C[2] - front[2] < 0.03
        assert np.linalg.norm(Vs - C, axis=1).min() > 0.02           # not through the lens
    assert P[sl].tolist() == [meta["parts"].index("body")] * n
    assert "tube right of the right front Hazcam" in add


def test_the_measured_deck_hardware_joins_the_body_on_or_above_the_deck():
    """3 Dec 2026: the circled cables and connectors (PART_ADD kind "mesh", from the deck stereo of three stations)
    are closed shapes of the body, each within its recorded bounds; those on the deck sit at or above its top
    (RMECH z <= 0 plus a little), and the base key follows the file."""
    import json
    from rover_photogrammetry.ibr import rover_model as RM
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")
    V, F, P, meta = RM.load_with_parts(None)
    rec = json.loads(str(RM._added_file(RM.ADDED_FILE)["meta"]))
    bounds = {it["key"]: it for it in rec["items"]}
    added = meta["added"]
    end = len(F)
    spans = {}
    for a in reversed(added):
        spans[a["name"]] = slice(end - a["faces"], end)
        end -= a["faces"]
    for key, name in RM.ADDED_KEYS:
        sl = spans[name]
        assert P[sl].tolist() == [meta["parts"].index("body")] * (sl.stop - sl.start)
        Vs = V[np.unique(F[sl])]
        lo, hi = np.array(bounds[key]["min"]), np.array(bounds[key]["max"])
        assert (Vs.min(0) > lo - 0.002).all() and (Vs.max(0) < hi + 0.002).all()
        tri = F[sl]
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(edges, axis=0, return_counts=True)
        assert (cnt == 2).mean() > 0.99                               # closed (watertight but for a few seams)
        if key in ("c02", "c04", "c06", "c11", "c12"):                # on the deck: not below its top
            assert Vs[:, 2].max() < 0.02
    assert len(RM.base_key()) == 16


def test_every_added_shape_is_wound_outward():
    """3 Dec 2026 (the triple check): the sunshade's sheet and the measured meshes came out wound inward, which the
    viewer (front faces only) would show inside out.  Every PART_ADD shape now has a positive signed volume, as
    NASA's parts do, and so do the measured meshes in the data file itself."""
    from rover_photogrammetry.ibr import rover_model as RM
    if not RM.available():
        pytest.skip("the rover model file is not in this installation")

    def vol(V, F):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    for spec in RM.PART_ADD:
        V, F = RM._primitive(spec)
        assert vol(V, RM._outward(V, F)) > 0, spec["name"]
        if spec["kind"] == "mesh":
            assert vol(V, F) > 0, spec["name"]                # stored outward too
    V, F, P, meta = RM.load_with_parts(None)
    end = len(F)
    for a in reversed(meta["added"]):
        assert vol(V, F[end - a["faces"]:end]) > 0, a["name"]
        end -= a["faces"]
def test_dark_hardware_touching_the_padding_is_not_no_data(tmp_path):
    """3 Dec 2026: near-black pixels count as padding only within NO_DATA_EDGE_REACH_PX of it (the JPEG's ringing),
    not a dark shade or tire that touches it."""
    import cv2
    from rover_photogrammetry.ibr import raycast as RC
    im = np.full((200, 300, 3), 120, np.uint8)
    im[:60] = 0                                     # the padding of a subframe
    im[60:140, 200:300] = 12                        # dark hardware joined to it
    f = tmp_path / "x_rad.jpg"
    cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    nd = RC.no_data_mask(f)
    assert nd[:58].all() and not nd[80:140, 220:300].any()
