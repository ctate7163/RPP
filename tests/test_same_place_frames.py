import argparse
import numpy as np
from rover_photogrammetry.ibr import cli
from rover_photogrammetry.ibr.station import Station


class _Im:
    def __init__(self, name, c):
        self.name, self._c = name, np.asarray(c, float)

    def projection_center(self):
        return self._c


class _Rec:
    def __init__(self, ims):
        self.images = dict(enumerate(ims))


def test_named_frames_of_another_site_index_at_the_same_place_join_the_station():
    own = ["ZL0_0011_0667929471_103RAD_N0030000ZCAM00015_0340LUA02.png", "ZR0_0011_0667929471_103RAD_N0030000ZCAM00015_0340LUA02.png"]
    sol3 = "ZL0_0003_0667129492_000RAD_N0010052AUT_04096_034085J01.png"
    moved = "ZL0_0003_0667129999_000RAD_N0010052AUT_04096_034085J01.png"
    other = "ZL0_0015_0668273255_000RAD_N0030110ZCAM08000_1000LUA01.png"
    rec = _Rec([_Im(own[0], [0, 0, 2]), _Im(own[1], [0.24, 0, 2]), _Im(sol3, [0.02, 0.01, 2.0]), _Im(moved, [3, 0, 2]), _Im(other, [0, 0, 2])])
    st = Station(label="S003D0000", site=3, drive=0, sols=[11], images=list(own), pivot=np.zeros(3))
    a = argparse.Namespace(images=["Z?0_0003_*_N0010052AUT_04096_034*", "Z?0_0011_*_N0030000ZCAM*_034*"])
    added = cli._same_place_frames(rec, st, a, "Z")
    assert added == [sol3]                      # the moved one is farther, the 100 mm one is not named
    assert sol3 in st.images and st.sols == [3, 11]
    assert st.pivot_fit["same_place"] == {"added": 1, "limit_m": cli.SAME_PLACE_M, "left_out_farther": 1, "sols": [3]}


def test_no_pattern_changes_nothing():
    st = Station(label="S003D0000", site=3, drive=0, sols=[11], images=["NLF_0011_x.png"], pivot=np.zeros(3))
    assert cli._same_place_frames(_Rec([]), st, argparse.Namespace(images=None), "N") == []
    assert st.images == ["NLF_0011_x.png"]
