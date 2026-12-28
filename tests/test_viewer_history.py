"""1.1.0: the browser's Back button returns to the station before, not out of the viewer."""
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "src" / "rover_photogrammetry" / "viewer" / "index.html").read_text(encoding="utf-8")


def test_a_station_change_is_a_history_entry():
    assert "histStation !== p.id && !histTraverse) history.pushState(null, '', hashOf(p, vr));" in HTML
    assert "else history.replaceState(null, '', hashOf(p, vr));" in HTML


def test_back_and_forward_write_no_new_entry():
    assert "window.addEventListener('hashchange', () => { histTraverse = true; fromHash(); show(); });" in HTML
