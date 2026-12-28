"""1.1.3: the rover-deck block (rover_photogrammetry.deck_block): which frames look at the deck, the ARM-index rule, the rover frame as
the world, and the site's settings."""
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry import deck_block as D
from rover_photogrammetry import pipeline as P


def test_rays_hit_the_deck_box():
    C = np.array([0.8, 0.56, -1.95])                                   # the mast head
    down_back = np.array([-0.6, -0.3, 0.74]) / np.linalg.norm([-0.6, -0.3, 0.74])
    level = np.array([1.0, 0.0, 0.0])
    far_down = np.array([0.9, 0.0, 0.43]) / np.linalg.norm([0.9, 0.0, 0.43])   # the ground ahead of the rover
    assert D.rays_hit_deck(C, np.array([down_back, level, far_down])).tolist() == [True, False, False]


def _info(family, zoom, station, arm, deck=True, sol=237):
    return {"family": family, "zoom": zoom, "eye": "L", "sol": sol, "sequence": "X", "deck": deck, "hits": 9 if deck else 0,
            "rmc": {"SITE": station[0], "DRIVE": station[1], "ARM": arm}, "station": station}


def test_arm_rule_and_report():
    infos = {"z110_a": _info("Z", 110, (10, 100), 4), "z110_b": _info("Z", 110, (10, 100), 4),
             "n_same_arm": _info("N", None, (10, 100), 4), "n_other_arm": _info("N", None, (10, 100), 2),
             "z34_other_arm": _info("Z", 34, (10, 100), 2), "z34_same_arm": _info("Z", 34, (10, 100), 4),
             "n_terrain": _info("N", None, (10, 100), 4, deck=False),
             "n_only_station": _info("N", None, (3, 0), 7, sol=11), "z34_only_station": _info("Z", 34, (3, 0), 8, sol=11)}
    kept, rep = D.apply_rules(infos)
    assert kept == ["n_only_station", "n_same_arm", "z110_a", "z110_b", "z34_only_station", "z34_same_arm"]
    assert rep["looking_at_the_deck"] == 8 and rep["other_arm_index"] == 2 and rep["kept"] == 6
    assert rep["kept_by_sol"]["237"] == {"N": 1, "Z034": 1, "Z110": 2} and rep["kept_by_sol"]["11"] == {"N": 1, "Z034": 1}
    # a terrain sol: the whole station of the deck frames - the terrain frame and the other ARM index too
    for i in infos.values():
        if i["sol"] == 237:
            i["sol"] = 1932
    kept, rep = D.apply_rules(infos, terrain_sols=[1932])
    assert {"n_terrain", "n_other_arm", "z34_other_arm"} <= set(kept) and rep["other_arm_index"] == 0 and rep["terrain_frames_kept"] == 1


def test_site_settings_and_keys():
    base = P.Settings(scapes_root=Path("/nowhere"), pds_dir=Path("/nowhere"))
    assert not {"world_frame", "rover_deck_only", "brightness_factor"} & set(base.key_dict())      # other blocks keep their keys
    s = P.load_settings(site="rover_deck", base=P.Settings(scapes_root=Path("/nowhere"), pds_dir=Path("/nowhere"), include_zcam=True))
    assert (s.world_frame, s.rover_deck_only, s.brightness_factor, s.infer_mask, s.add_nearby_waypoints) == ("rover", True, 0.5, False, 0)
    assert s.rover_deck_terrain_sols == [692, 1155, 1932] and s.pose_guided is False
    assert {"world_frame", "rover_deck_only", "brightness_factor"} <= set(s.key_dict())
    cfg = P.processing_config(s)
    assert cfg["camera_model"]["world_frame"] == "rover" and cfg["masking"]["infer_mask"] is False
    assert cfg["color"]["brightness_by_family"]["Z"] == pytest.approx(0.5) and cfg["color"]["brightness_by_family"]["N"] == pytest.approx(1.069 / 2)
    assert cfg["selection"]["lmst_window_h"] is None and cfg["selection"]["max_saturated_fraction"] is None
    from rover_photogrammetry.waypoints.sites import load_site_table
    rec = load_site_table()["sites"]["rover_deck"]
    sols = sorted(a for a, _ in rec["sols"])
    assert sols == [9, 11, 12, 26, 51, 56, 107, 135, 166, 237, 278, 298, 364, 368, 458, 480, 692, 965, 1155, 1178, 1357, 1932]
    assert rec["sols"][0] == [237, 237] and rec["zcam"] == [26, 34, 48, 63, 79, 100, 110]
    g = load_site_table()["sites"]["groloy"]                       # Christian, 8 Dec 2026
    assert g["settings"]["exclude"] == ["S089D4026"] and g["no_mask_inference_at"] == ["ZCAM05211", "ZCAM09979"]


def test_real_frame_in_the_rover_frame_and_deck_test():
    from conftest import ZL0
    if not ZL0.is_file():
        pytest.skip("the example Mastcam-Z product is not on this machine")
    from rover_photogrammetry.image import RPPImage
    from rover_photogrammetry.labels import read_pds
    label, _ = read_pds(ZL0, load_image=False)
    info = D.frame_info(label, ZL0.name)
    assert info["deck"] is False and info["rmc"]["SITE"] == 26 and info["family"] == "Z" and info["zoom"] == 34     # a terrain frame
    im = RPPImage(ZL0, {"masking": {"infer_mask": False}, "camera_model": {"world_frame": "rover"}})
    C = np.asarray(im.cahvor.C, float)                                 # rover frame: x forward, y right, z down
    assert im.pose.frame == "rover_nav" and np.allclose(im.pose.C, [C[1], C[0], -C[2]])       # the world: east = y, north = x, up = -z
