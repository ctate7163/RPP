"""1.1.0 (Christian, 1 Dec 2026): two Mastcam-Z 360s at one place count once; a 360 off the site's sols does not count."""
import json
from pathlib import Path

from rover_photogrammetry.waypoints import blocks as B

RECS = [{"sol": 10, "e": 0.0, "n": 0.0}, {"sol": 50, "e": 35.0, "n": 0.0}]


def test_one_per_place_and_only_on_the_sites_sols():
    panos = [(1, [10, 12], "a", "34"), (2, [11], "b", "110"), (3, [60], "c", "34")]
    assert B.zcam_360s(panos, RECS, 10.0, 0.0, 30.0) == ([1, 3], [2])           # #2 from #1's place
    assert B.zcam_360s(panos, RECS, 10.0, 0.0, 30.0, [[40, 70]]) == ([3], [])   # #1 and #2 off the sols


def test_the_four_sites_have_one_360_each():
    d = json.loads((Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "data" / "sites.json").read_text(encoding="utf-8"))
    by_site = {b["site"]: b for b in d["official_blocks"].values()}
    for s in ("butler_landing", "issole_seitah_south", "threeforks_north", "olifants"):
        assert len(by_site[s]["mastcam_z_360"]) == 1, s
