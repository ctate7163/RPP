"""1.1.0 self-checks of the finished station (2 Dec 2026)."""
from rpp.ibr.single_sites import display_flags


def test_dark_enhanced_views_are_flagged():
    # the bug of 1 Dec: the enhanced views' levels taken from the unpainted panorama (Sol2022: 0.72 of the standard)
    assert display_flags({"standard_mean": 118.0, "enh_ratio": 0.72, "enhtone_ratio": 0.74, "enhlocal_ratio": 0.73})


def test_a_dark_station_brought_up_by_the_stretch_is_not_flagged():
    # Sol0361 (2 Dec): standard 86.9, the tone stretch to 122 - right, and flagged by the first rule's 1.2 ceiling
    assert not display_flags({"standard_mean": 86.9, "enh_ratio": 1.224, "enhtone_ratio": 1.402, "enhlocal_ratio": 1.23})


def test_a_washed_out_enhanced_view_is_flagged():
    assert display_flags({"standard_mean": 120.0, "enhtone_ratio": 1.6}) == {"enhtone_ratio": 1.6}
