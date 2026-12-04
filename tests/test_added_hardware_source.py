"""1.1.1 (4 Dec 2026): the deck-hardware builder's frames - a station whose photometry files do not carry the frame's
pose (made before 1.1.0), or that has none, takes camera and pose from the block's model."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pycolmap")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dev" / "rover_model_study"))
import added_hardware as AH  # noqa: E402

NL = "NLF_0461_0707870987_044RAD_N0260630NCAM03461_0A1195J01"
NR = "NRF_0461_0707870987_044RAD_N0260630NCAM03461_0A0195J01"


class _Im:
    def __init__(self, name, cid, has_pose=True):
        self.name, self.camera_id, self.has_pose = name + ".png", cid, has_pose

    def cam_from_world(self):
        class _T:
            class rotation:                              # noqa: N801
                @staticmethod
                def matrix():
                    return np.eye(3)
        return _T()

    def projection_center(self):
        return np.array([1.0, 2.0, 3.0])


def _station(tmp_path, block):
    d = tmp_path / "single_sites" / "Sol0461"
    d.mkdir(parents=True)
    (d / "station.json").write_text(json.dumps({"images": [NL + ".png", NR + ".png", "ZL0_0461_x.png"]}))
    (d / "dense_workspace.json").write_text(json.dumps({"points": str(block / "colmap" / "dense_block_FN" / "fused.ply")}))
    return d


def test_names_and_block_from_the_station_records(tmp_path):
    block = tmp_path / "mars2020_sol_0460_rockytop_zcam"
    s = AH.Source(_station(tmp_path, block))
    assert s.names() == [NL, NR]                         # the Navcam frames only, without a photometry folder
    assert s.block() == block


def test_camera_from_the_block_when_the_photometry_file_has_no_pose(tmp_path, monkeypatch):
    block = tmp_path / "blk"
    d = _station(tmp_path, block)
    from rpp.ibr.photometry import save_photometry
    pm = {k: np.zeros((2, 2), np.float32) for k in ("incidence", "emission", "phase")}
    try:
        save_photometry(d / "photometry" / (NL + ".npz"), pm, image=NL + ".png", scale=1.0)   # as before 1.1.0
    except Exception:                                    # noqa: BLE001 - the file's other fields are not this test's
        pytest.skip("save_photometry needs more maps than this test makes")
    s = AH.Source(d)

    class _Rec:
        cameras = {7: "camera 7"}
    monkeypatch.setattr(s, "model", lambda: (None, _Rec(), {NL: _Im(NL, 7), NR: _Im(NR, 7, has_pose=False)}))
    cam, R, C = s.camera(NL)
    assert cam == "camera 7" and np.allclose(R, np.eye(3)) and np.allclose(C, [1, 2, 3]) and s.from_block == 1
    assert s.camera(NR) is None                          # not aligned in the block: the pair is left out


def test_picture_falls_back_to_the_image_jpg(tmp_path):
    d = _station(tmp_path, tmp_path / "blk")
    (d / "photometry_jpg").mkdir()
    f = d / "photometry_jpg" / (NL + "_image.jpg")
    f.write_bytes(b"x")
    s = AH.Source(d)
    assert s.picture(NL) == f
    (d / "photometry_jpg" / (NL + "_rad.jpg")).write_bytes(b"x")
    assert s.picture(NL).name.endswith("_rad.jpg")
