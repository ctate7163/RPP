"""1.1.0 (1 Dec 2026): label quality (defects apart from hard frames), the boresight geometry and radiance, and the
restartable mask experiment's stages."""
import json

import cv2
import numpy as np

from rpp_studies.mask_training import label_quality as LQ
from rpp_studies.photometry import boresight as B


def _scene(rng, contrast=1.0, H=480, W=640):
    yy, xx = np.mgrid[:H, :W]
    obj = ((xx - 200) ** 2 / 150 ** 2 + (yy - 350) ** 2 / 100 ** 2 < 1) | ((xx > 350) & (xx < 550) & (yy > 250 + 0.3 * (xx - 350)))
    im = np.full((H, W, 3), 120, np.float32)
    im[obj] = 120 + 90 * contrast
    im += rng.normal(0, 6, im.shape)
    return np.clip(im, 1, 255).astype(np.uint8), (~obj).astype(np.uint8) * 255


def _set(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    cases = {}
    for k in range(8):
        cases[f"clean_{k}.png"] = _scene(rng)
    im, m = _scene(rng)
    small = cv2.resize(m, (16, 12), interpolation=cv2.INTER_NEAREST)
    cases["stair.png"] = (im, cv2.resize(small, (640, 480), interpolation=cv2.INTER_NEAREST))
    im, m = _scene(rng)
    cases["shift.png"] = (im, np.roll(np.roll(m, 7, 0), 6, 1))
    for k in range(2):
        cases[f"hard_{k}.png"] = _scene(rng, contrast=0.12)
    for n, (im, m) in cases.items():
        cv2.imwrite(str(tmp_path / "images" / n), im)
        cv2.imwrite(str(tmp_path / "masks" / n), m)


def test_defects_rank_above_clean_and_hard_frames(tmp_path):
    _set(tmp_path)
    s = LQ.score_set(tmp_path, tmp_path / "q", share=0.17, workers=2, log=lambda *_: None)
    ex = (tmp_path / "q" / "exclude.txt").read_text().split("\n")
    assert s["excluded"] == 2 and "stair.png" in ex and "shift.png" in ex
    assert not any(n.startswith("hard_") for n in ex)            # hard frames are not label defects


def test_boresight_angles_and_radiance_round_trip():
    a = B.angles(B.enu_from_az_el(228.116, 70.9581), B.enu_from_az_el(350.766, -14.575))
    assert abs(a["incidence_deg"] - 19.04) < 0.01 and abs(a["emission_deg"] - 75.42) < 0.01 and 60 < a["phase_deg"] < 70
    assert B.angles([0, 0, 1], [0, 0, -1])["phase_deg"] < 1e-6        # Sun straight behind a camera looking down
    from rpp.radiometry import quantize
    color = {"scale_rad_to_int16": 20000.0, "scale_int8_to_int16": 100.0, "offset_int8_to_int16": 0.0,
             "apply_gamma": True, "gamma": 2.2}
    rad = np.full((4, 4, 3), 0.5)
    _, im8 = quantize(rad, np.ones((4, 4), bool), color)
    back = B.to_radiance(im8, color, {"white_balance": [1, 1, 1], "brightness": 1.0})
    assert np.allclose(back, 0.5, rtol=0.02)


def test_experiment_skips_done_stages(tmp_path, monkeypatch):
    from rpp_studies.mask_training import experiment as E
    (tmp_path / "set").mkdir()
    _set(tmp_path / "set")
    monkeypatch.setattr(E, "TRANSFER", tmp_path / "nope")
    out = tmp_path / "exp"
    assert E.main(["--out", str(out), "--data", str(tmp_path / "set"), "--pds", str(tmp_path / "pds"),
                   "--only", "quality", "geometry", "--workers", "2"]) == 0
    assert json.loads((out / "quality.done.json").read_text())["version"] == E.STAGE_VERSIONS["quality"]
    assert json.loads((out / "geometry.done.json").read_text())["frames"] == 0      # no PDS product names here
    t = (out / "quality.done.json").stat().st_mtime
    E.main(["--out", str(out), "--data", str(tmp_path / "set"), "--only", "quality"])
    assert (out / "quality.done.json").stat().st_mtime == t     # skipped: done at its version


def test_a_mastcam_z_product_is_found_in_its_sol_folder(tmp_path):
    from rpp_studies.mask_training.experiment import STAGE_VERSIONS, product_file
    z = "ZL0_1889_0834646944_723RAD_N0881722ZCAM09938_034085A01"
    n = "NLF_1880_0833835004_159RAD_N0881602NCAM03880_0A0195J01"
    assert product_file(tmp_path, z) is None
    (tmp_path / "zcam" / "01889").mkdir(parents=True)
    (tmp_path / "zcam" / "01889" / (z + ".IMG")).write_bytes(b"x")
    d = tmp_path / "datadrive" / "01880" / "ids" / "rdr" / "ncam"
    d.mkdir(parents=True)
    (d / (n + ".IMG")).write_bytes(b"x")
    assert product_file(tmp_path, z) == tmp_path / "zcam" / "01889" / (z + ".IMG")
    assert product_file(tmp_path, n) == d / (n + ".IMG")
    assert STAGE_VERSIONS["geometry"] == 2                      # made again on a restart


def test_a_frame_without_a_product_keeps_its_old_image_and_the_masks_are_linked(tmp_path):
    import cv2
    import numpy as np
    from rpp_studies.mask_training.experiment import link_folder, regen_one
    lab = tmp_path / "set"
    (lab / "images").mkdir(parents=True)
    (lab / "masks").mkdir()
    n = "NLF_1880_0833835004_159RAD_N0881602NCAM03880_0A0195J01.png"
    cv2.imwrite(str(lab / "images" / n), np.full((8, 10, 3), 77, np.uint8))
    cv2.imwrite(str(lab / "masks" / n), np.full((8, 10), 255, np.uint8))
    out = tmp_path / "dataset"
    (out / "images").mkdir(parents=True)
    link_folder(lab / "masks", out / "masks")
    link_folder(lab / "masks", out / "masks")                                   # a second call changes nothing
    assert (out / "masks" / n).is_file()
    how = regen_one((str(tmp_path / "pds"), n, str(lab / "images" / n), str(lab / "masks" / n), str(out / "images" / n)))
    assert how == "kept: no product" and int(cv2.imread(str(out / "images" / n))[0, 0, 0]) == 77
    cv2.imwrite(str(lab / "masks" / "new.png"), np.zeros((4, 4), np.uint8))     # an edited or new mask is seen at once
    assert (out / "masks" / "new.png").is_file()
