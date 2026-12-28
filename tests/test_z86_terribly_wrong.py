"""1.1.2 z86: a finished station goes live unless something is terribly wrong."""
import json

from rover_photogrammetry.ibr.single_sites import terribly_wrong


def _station(tmp_path, rec, ods=True):
    d = tmp_path / "Sol0001"
    d.mkdir()
    if ods:
        (d / "ods.json").write_text("{}")
    if rec is not None:
        (d / "Sol0001_model_check.json").write_text(json.dumps(rec))
    return d


def test_ordinary_flags_go_live(tmp_path):
    d = _station(tmp_path, {"flags": ["holes off the pivot: 0.40 % of the view"],
                            "pivot": {"shell": {"mean": 5.0, "bad": 0.03}, "largest_wrong_deg2": 9.0},
                            "off_pivot": {"worst_holes": 0.004}, "terrain_support_points": 120000})
    assert terribly_wrong(d, "Sol0001") == []


def test_no_panorama_or_check_held(tmp_path):
    assert terribly_wrong(_station(tmp_path, {"flags": []}, ods=False), "Sol0001") == ["no panorama (ods.json)"]


def test_missing_check_held(tmp_path):
    assert terribly_wrong(_station(tmp_path, None), "Sol0001") == ["no model check"]


def test_ground_plane_and_far_rover_held(tmp_path):
    d = _station(tmp_path, {"flags": ["the rover model is 7.2 m from the pivot (its station was made in another frame)"],
                            "terrain_support_points": 0})
    why = terribly_wrong(d, "Sol0001")
    assert len(why) == 2 and "fitted ground plane" in why[0]


def test_far_past_limits_held(tmp_path):
    d = _station(tmp_path, {"flags": ["x"], "pivot": {"shell": {"mean": 30.0, "bad": 0.5}, "largest_wrong_deg2": 900}})
    assert len(terribly_wrong(d, "Sol0001")) == 3
