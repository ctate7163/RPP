"""z114: the station skyline for a white sky in the viewer's normal view, the render time in the list, the viewer's
lower-left text black under the pointer."""
import json
from pathlib import Path

import numpy as np

import rover_photogrammetry.ibr.shell as SH

PAGE = Path(__file__).resolve().parent.parent / "src" / "rover_photogrammetry" / "viewer" / "index.html"


def test_skyline_table_is_the_highest_land_per_bin_and_is_cached(tmp_path):
    import cv2
    H, W = 180, 360
    rng = np.full((H, W), np.inf, np.float32)
    el = 90.0 - (np.arange(H) + 0.5)
    land_top = np.where((np.arange(W) >= 90) & (np.arange(W) < 100), 20.0, 5.0)   # a hill at az 90-100 (column 0 at az 0)
    for c in range(W):
        rng[el <= land_top[c], c] = 100.0
    np.savez(tmp_path / "S_ods_centre_depth.npz", range=rng)
    eye = np.zeros((H, W, 3), np.uint8)
    eye[el[:, None] > land_top[None, :]] = 200                                      # a bright sky above the land
    cv2.imwrite(str(tmp_path / "S_ods_left.png"), eye)
    (tmp_path / "ods.json").write_text(json.dumps({"azimuth_of_column_0_deg": 0.0}))
    sk = SH.skyline_table(tmp_path, "S", step_deg=1.0)
    assert len(sk) == 360
    assert 19.5 <= sk[95] <= 21.0 and 4.5 <= sk[200] <= 6.0
    assert json.loads((tmp_path / "S_station_scape_skyline.json").read_text())["skyline_deg"] == sk
    assert SH.skyline_table(tmp_path, "S", step_deg=1.0) == sk


def test_viewer_page_has_the_render_time_hover_and_white_sky():
    s = PAGE.read_text(encoding="utf-8")
    assert "const whenOf = p =>" in s and "whenOf(p)" in s
    assert "#foot.hover" in s and "classList.add('hover')" in s
    assert "aboveSkyline(vP)" in s and "function skylineTexture(rs)" in s and s.count("${SKY_GLSL}") == 2
