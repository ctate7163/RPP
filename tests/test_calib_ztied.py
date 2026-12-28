"""The Mastcam-Z joint (rpp_studies.calibration.ztied) on two synthetic Navcam + Mastcam-Z 34 mm blocks: the Navcam held at its
law, the Mastcam-Z focus lines, distortion and rig recovered from a perturbed start; the diagnostic pass, the files."""
import pytest
pytest.importorskip("pyceres")


def test_zcam03022_excluded_everywhere():
    """0.99.31 (Christian, 18 Nov 2026: "add ZCAM03022 to the exclude list. Those z100 images are not usable")."""
    from pathlib import Path
    import rover_photogrammetry
    txt = (Path(rover_photogrammetry.__file__).parent / "data" / "exclude_images.txt").read_text(encoding="utf-8")
    assert any(l.split("#")[0].strip() == "seq:ZCAM03022" for l in txt.splitlines())
