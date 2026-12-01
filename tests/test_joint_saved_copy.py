"""1.1.0: a block of the old root whose sparse/ models lost their images and points enters the Navcam joint from its
saved Navcam copy (error_input_navcam/native), its stereo pairs found again by exposure and its keypoints scaled."""
from pathlib import Path

import pytest

pycolmap = pytest.importorskip("pycolmap")

from rpp_studies.calibration import joint as J  # noqa: E402


def _touch(d: Path, names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_text("x", encoding="utf-8")


def test_saved_copy_found_only_when_the_model_lost_its_images(tmp_path):
    col = tmp_path / "colmap"
    _touch(col / "sparse" / "cahv_ba", ["cameras.bin", "frames.bin", "rigs.bin"])
    _touch(col / "error_input_navcam" / "native", ["cameras.txt", "images.txt", "points3D.txt", "frames.txt", "rigs.txt"])
    assert J.saved_navcam_model(col) == col / "error_input_navcam" / "native"
    _touch(col / "sparse" / "cahv_ba", ["images.bin", "points3D.bin"])
    assert J.saved_navcam_model(col) is None


def test_exposure_key_pairs_left_and_right():
    a = "NLF_0896_0746492265_133RAD_N0440820NCAM02896_0A1190J02.png"
    b = "NRF_0896_0746492265_133RAD_N0440820NCAM02896_0A0190J02.png"
    assert J._EXPOSURE.match(a).group(1) == J._EXPOSURE.match(b).group(1) == "0896_0746492265_133"


def test_cli_takes_a_blocks_file_drop_duplicates_and_a_start_dir():
    src = (Path(__file__).resolve().parents[1] / "src" / "rpp_studies" / "calibration" / "cli.py").read_text(encoding="utf-8")
    for flag in ("--blocks-file", "--drop-duplicates", "--start-dir"):
        assert flag in src
