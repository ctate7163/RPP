"""1.1.1 (4 Dec 2026): single Mastcam-Z images left out of one zoom's joint by the site definitions."""
import json
from importlib import resources


def test_the_four_mis_registered_100_mm_right_frames_are_named():
    d = json.loads(resources.files("rover_photogrammetry.data").joinpath("sites.json").read_text(encoding="utf-8"))["sites"]
    globs = {n: s.get("zcam_joint_exclude_images", {}).get("100", []) for n, s in d.items()}
    assert sum(len(g) for g in globs.values()) == 4
    assert all(g.startswith("ZR0_") for v in globs.values() for g in v)          # right eyes only: the left mates fit


def test_zcam03022_excluded_everywhere():
    """0.99.31 (Christian, 18 Nov 2026: "add ZCAM03022 to the exclude list. Those z100 images are not usable")."""
    from pathlib import Path
    import rover_photogrammetry
    txt = (Path(rover_photogrammetry.__file__).parent / "data" / "exclude_images.txt").read_text(encoding="utf-8")
    assert any(l.split("#")[0].strip() == "seq:ZCAM03022" for l in txt.splitlines())
