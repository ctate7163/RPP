"""1.2.2: the two places where another package can add a step to RPP's work (rover_photogrammetry.extra_steps)."""
import json

import pytest

from rover_photogrammetry import extra_steps


@pytest.fixture(autouse=True)
def nobodys():
    before = dict(extra_steps._STEPS)
    extra_steps._STEPS.clear()
    yield
    extra_steps._STEPS.clear()
    extra_steps._STEPS.update(before)


def test_a_step_is_added_and_taken_away():
    assert extra_steps.get("info_map") is None
    extra_steps.add("info_map", print)
    assert extra_steps.get("info_map") is print and extra_steps.need("info_map") is print
    extra_steps.add("info_map", None)
    assert extra_steps.get("info_map") is None
    with pytest.raises(KeyError, match="no place"):
        extra_steps.add("deck", print)


def test_a_run_that_asks_for_a_missing_step_stops_before_it_starts():
    """It used to say so after the whole alignment."""
    from rover_photogrammetry.pipeline import Settings, _check_settings
    _check_settings(Settings())
    with pytest.raises(ValueError, match="deck_in_ba asks for a step that is not part of RPP"):
        _check_settings(Settings(deck_in_ba="station"))
    extra_steps.add("deck_in_ba", lambda *a, **k: {})
    _check_settings(Settings(deck_in_ba="station"))


def test_the_info_pages_map_is_drawn_by_the_step_or_stays_as_it_is(tmp_path):
    from rover_photogrammetry.ibr import web
    key = {"dtm_files": [], "last_sol": 1}
    assert web.render_dtm_map(tmp_path, key) is None and not (tmp_path / "dem").exists()

    def draw(png, dems):
        png.write_bytes(b"a picture")
        png.with_suffix(".json").write_text(json.dumps({"extent_lonlat": [0, 1, 0, 1]}), encoding="utf-8")
    extra_steps.add("info_map", draw)
    png = web.render_dtm_map(tmp_path, key)
    assert png == web.dtm_map_dir(tmp_path) / f"{web.DTM_MAP_NAME}.png" and json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))["key"] == key

    def broken(png, dems):
        raise RuntimeError("a study that does not work")
    extra_steps.add("info_map", broken)
    assert web.render_dtm_map(tmp_path, key) is None and png.is_file()                        # the kept map stays
