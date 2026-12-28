"""0.94.4 (Christian, 25 Oct): the found list is always read (with "-" lines taking frames off), a states run gives
every Mastcam-Z image its own camera, and `rpp zcam-states` tells which frames are in the low backlash state."""
import pytest


def _name(eye, sol, clock, seq, zoom=34):
    return f"Z{eye}0_{sol:04d}_{clock:010d}_000RAD_N0000000{seq}_{zoom:03d}0LMA01"


def test_found_list_lines_and_exclusions(tmp_path):
    from rover_photogrammetry.sfm.backlash import default_found_path, is_low_backlash, load_low_backlash
    found = tmp_path / "zcam_low_backlash_found.csv"
    a, b = _name("L", 121, 677678707, "ZCAM08114"), _name("L", 121, 677678972, "ZCAM08114")
    found.write_text(f"# test\n{a}  # low\nZCAM07114_034\n-0121_0677678972_000\n-{_name('L', 501, 711425107, 'ZCAM07114')}\n",
                     encoding="utf-8")
    lst = load_low_backlash(None, found=found)
    row = lambda n, sol, seq: {"name": n, "camera_group": n[:2] + n[45:48], "sol": sol, "sequence": seq}   # noqa: E731
    assert is_low_backlash(row(a, 121, "ZCAM08114"), lst)
    assert not is_low_backlash(row(_name("L", 121, 677678972, "ZCAM08114").replace("ZCAM08114", "ZCAM07114"), 121,
                                   "ZCAM07114"), lst)            # a "-" line wins over a pattern
    assert is_low_backlash(row(_name("R", 684, 728371111, "ZCAM07114"), 684, "ZCAM07114"), lst)
    assert not is_low_backlash(row(_name("L", 501, 711425107, "ZCAM07114"), 501, "ZCAM07114"), lst)
    assert not is_low_backlash(row(b, 121, "ZCAM08114"), lst)
    # 0.95.1: the shipped list takes Chal Rocks' 79 mm sequences off (-99:ZCAM08060, -361:ZCAM07105)
    # 0.96 (9 Nov): Rockytop's -507:ZCAM08530 and -513:ZCAM08538, the ZCAM07114 frames of sols 435 and 817; the 29 Oct
    # -99:ZCAM08060 / -361:ZCAM07105 are gone (Chal Rocks' 79 mm sequences are low again)
    assert {k: len(v) for k, v in lst["excluded"].items()} == {"entries": 2, "sol_sequences": 27, "eye_sol_sequences": 0,
                                                              "clocks": 1, "sol_zooms": 0}
    # 0.98.15 (the audit of the 15 Nov joints): ZCAM07114 is low after a drive only - its 26 no-drive sols are off
    assert {(435, "ZCAM07114"), (446, "ZCAM07114"), (679, "ZCAM07114"), (688, "ZCAM07114"), (817, "ZCAM07114"),
            (1073, "ZCAM07114")} <= lst["excluded"]["sol_sequences"]
    assert {q for _, q in lst["excluded"]["sol_sequences"]} == {"ZCAM07114", "ZCAM08474"}   # 08474: 63 mm, measured high
    assert is_low_backlash(row(_name("R", 684, 728371111, "ZCAM07114"), 684, "ZCAM07114"), lst)       # a drive sol
    assert not is_low_backlash(row(_name("R", 688, 728700000, "ZCAM07114"), 688, "ZCAM07114"), lst)   # a no-drive sol
    # 0.98.15: Wildcat Ridge sols 507 / 513 low in BOTH eyes (0.97.0 had the left eyes off), and the 63 / 79 mm
    # sequences that ran as high in the 15 Nov joints
    assert {(507, "ZCAM08530"), (513, "ZCAM08538"), (443, "ZCAM07107"), (446, "ZCAM07107"), (449, "ZCAM08463"),
            (456, "ZCAM08471"), (1156, "ZCAM09192"), (1149, "ZCAM09185")} <= lst["sol_sequences"]
    assert (448, "ZCAM07107") not in lst["sol_sequences"]         # the same sequence two sols later is high
    assert (361, "ZCAM07105") in lst["sol_sequences"] and (360, "ZCAM08390") in lst["sol_sequences"]
    assert not is_low_backlash({"name": "ZR0_0099_0675741232_223RAD_N0040218ZCAM08060_079085A03", "camera_group": "ZR079"},
                               lst)                              # the sequence from the name (no "sequence" field)
    assert default_found_path(tmp_path) == found


def test_found_list_on_for_mastcamz_keys_only():
    from rover_photogrammetry.pipeline import Settings
    s = Settings()
    assert s.zcam_low_backlash_found == "auto" and s.zcam_bin_by == "sequence"      # 0.95.0: sequence bins
    k = s.key_dict()
    assert k["zcam_low_backlash_found"] is None and "zcam_bin_by" not in k      # Navcam keys as before 0.94.4
    kz = s.replace(include_zcam=True).key_dict()
    assert kz["zcam_low_backlash_found"] == "auto" and kz["zcam_bin_by"] == "sequence"
    assert "zcam_bin_by" not in s.replace(include_zcam=True, zcam_bin_by="focus").key_dict()   # the 0.94.4 keys
    assert "zcam_bin_by" in s.replace(include_zcam=True, zcam_bin_by="image").key_dict()


def test_cameras_per_image_and_per_sequence():
    from rover_photogrammetry.sfm.project import _split_by_focus
    base = {"model": "FULL_OPENCV", "width": 1648, "height": 1200, "source": "median of label CAHVOR models",
            "params": [5000.0, 5000.0, 824.0, 600.0, 0, 0, 0, 0, 0, 0, 0, 0], "fixed_params": ["k3"]}
    rows = []
    for i, (sol, seq) in enumerate(((100, "ZCAM00001"), (100, "ZCAM00001"), (101, "ZCAM00002"))):
        n = _name("L", sol, 700000000 + i, seq)
        rows.append({"camera_group": "ZL034", "instrument": "ZL034", "focus_count": 1000.0 + i, "label_f_px": 5000.0,
                     "focus_state": "backlash", "sol": sol, "sequence": seq, "name": n, "stem": n})
    cams = _split_by_focus([dict(r) for r in rows], {"ZL034": base}, {"ZL034": "Z"}, 30.0, "focal")
    assert len(cams) == 1
    cams = _split_by_focus([dict(r) for r in rows], {"ZL034": base}, {"ZL034": "Z"}, 30.0, "focal", by="sequence")
    assert sorted(cams) == ["ZL034_F01000_s0100_ZCAM00001", "ZL034_F01002_s0101_ZCAM00002"]
    fbr = [dict(r) for r in rows]
    fbr[1]["focus_below"] = True                     # 0.94.4: focus from below - a bin camera of its own ("_fb")
    cams = _split_by_focus(fbr, {"ZL034": base}, {"ZL034": "Z"}, 30.0, "focal")
    fbk = [k for k in cams if k.endswith("_fb")]
    assert len(cams) == 2 and fbk == ["ZL034_F01001_fb"] and cams[fbk[0]]["focus_approach"] == "below"
    rr = [dict(r) for r in rows]
    cams = _split_by_focus(rr, {"ZL034": base}, {"ZL034": "Z"}, 30.0, "focal", by="image", hold_f_images=0)
    assert len(cams) == 3 and all("_c07" in k for k in cams) and len({r["instrument"] for r in rr}) == 3
    assert all("fx" not in c["fixed_params"] for c in cams.values())
    from rover_photogrammetry.calib.forms import zcam_key_zoom, zcam_state
    assert {zcam_key_zoom(k) for k in cams} == {34} and {zcam_state(k, {}) for k in cams} == {"backlash"}


def test_focus_from_below_list_and_motor_moves(tmp_path):
    """0.94.4 (Christian, 26 Oct: two backlash effects superimposed): the focus-approach list is separate from the
    zoom (low / high) list and applies at every zoom; the motor moves come from the previous frame of the eye."""
    from rover_photogrammetry.sfm.backlash import is_focus_from_below, is_low_backlash, load_focus_below, load_low_backlash, motor_moves
    fb = tmp_path / "zcam_focus_from_below.csv"
    fb.write_text("92:ZCAM00033\n0121_0677678900\n-0121_0677678707\n", encoding="utf-8")
    lst = load_focus_below(found=fb)
    a = {"stem": _name("L", 92, 675116815, "ZCAM00033"), "sol": 92, "sequence": "ZCAM00033", "camera_group": "ZL034"}
    b = {"stem": _name("R", 121, 677678900, "ZCAM08114", 79), "sol": 121, "sequence": "ZCAM08114", "camera_group": "ZR079"}
    c = {"stem": _name("L", 121, 677678707, "ZCAM08114"), "sol": 121, "sequence": "ZCAM08114", "camera_group": "ZL034"}
    d = {"stem": _name("L", 93, 675176651, "ZCAM00034"), "sol": 93, "sequence": "ZCAM00034", "camera_group": "ZL034"}
    e = {"stem": _name("L", 121, 677678847, "ZCAM08114", 110), "sol": 121, "sequence": "ZCAM08114", "camera_group": "ZL110"}
    assert is_focus_from_below(a, lst) and is_focus_from_below(b, lst)
    assert not is_focus_from_below(c, lst) and not is_focus_from_below(d, lst)          # "-" line; the default
    fb.write_text("0121_0677678847\n", encoding="utf-8")
    assert is_focus_from_below(e, load_focus_below(found=fb))                           # 110 mm too
    assert not is_low_backlash(e, load_low_backlash(None, found=fb))                    # the zoom list: one state
    man = []
    for i, (eye, sclk, zm, fc) in enumerate((("L", 100.0, 2448, 1254), ("L", 140.0, 3834, 2316), ("L", 200.0, 3834, 2100),
                                             ("L", 9000.0, 3834, 2100), ("R", 150.0, 2448, 1296))):
        man.append({"filename": {"family": "Z", "eye": eye, "stem": f"s{i}"}, "sclk": sclk,
                    "zoom_position_count": zm, "focus_position_count": fc})
    mv = motor_moves(man)
    assert mv["s0"]["zoom_dir"] is None and mv["s4"]["previous"] is None
    assert (mv["s1"]["zoom_dir"], mv["s1"]["focus_dir"], mv["s1"]["dfocus"]) == ("up", "up", 1062.0)
    assert (mv["s2"]["zoom_dir"], mv["s2"]["focus_dir"]) == ("none", "down")
    assert mv["s3"]["zoom_dir"] is None                                                 # more than 30 min later


def test_state_threshold_follows_the_focus_slope_and_the_three_skinner_ridge_sequences_are_low():
    """0.97.23 (Christian, 13 Nov 2026: "Do both of those things"): the left 34 mm low state follows the high state's
    focus slope (Three Forks South ZCAM08667: 1.0083 at focus 180, 1.0020 at 1212), so the threshold is half the
    measured gap below the high line; a block with too few high groups for its own line takes the reference slope."""
    from rover_photogrammetry.sfm import backlash as B
    rows = [dict(camera_group="ZL034", focus_count=f, ratio_fit=r, fitted_unlisted=1, state=None)
            for f, r in ((288, 1.0132), (894, 1.0096), (1068, 1.0087), (1002, 1.0070))]
    ln = B.measured_backlash_lines(rows, 1.0, {})["ZL034"]
    assert ln["source"] == "measured level, reference slope" and ln["b"] == B.STATE_LINES["ZL034"]["b"]
    for focus, low in ((180, 1.0083), (312, 1.0061), (660, 1.0038), (1212, 1.0020)):       # the low-state groups of ZCAM08667
        rb = B.backlash_ratio_at(ln, focus)
        mid = B.state_threshold("ZL034", rb, 1.0)
        assert low < mid - 0.0009 < rb, (focus, low, mid, rb)
        assert low > 0.5 * (1.0 + 1.0087) or focus > 600          # the constant midpoint read the near-focus ones as high
    assert B.state_threshold("ZL034", 1.0095, 1.0, measured=False) == pytest.approx(0.5 * (1.0 + 1.0095))   # a model ratio: as before
    assert B.state_threshold("ZL079", 1.0095, 1.0) == pytest.approx(0.5 * (1.0 + 1.0095))                   # no reference: as before
    lst = B.load_low_backlash()
    for sol, seq in ((483, "ZCAM03394"), (484, "ZCAM03396"), (492, "ZCAM03399")):
        for eye in ("ZL", "ZR"):
            assert B.is_low_backlash({"name": f"{eye}0_{sol:04d}_0709830000_000RAD_N0260000{seq}_0790LMA01.png", "camera_group": f"{eye}079"}, lst)
    assert not B.is_low_backlash({"name": "ZL0_0484_0709830000_000RAD_N0260000ZCAM08513_0340LMA01.png", "camera_group": "ZL034"}, lst)


def test_run_key_of_a_site_without_100mm_ignores_100_in_the_zoom_filter(tmp_path):
    """0.97.23: the freeze's filter keeps 100 mm (0.97.22); a site that lists none keeps its run key."""
    from rover_photogrammetry import pipeline as P

    def key(site, only):
        _, s = P.resolve_site(site, P.Settings(include_zcam=True, zcam_zooms_only=only, scapes_root=str(tmp_path)))
        return P.run_key(s)
    # (0.98.15: Wildcat Ridge lists 100 mm now - its key changes with the filter; Skinner Ridge lists none)
    assert key("wildcat_ridge", [34, 48, 63, 79, 110]) != key("wildcat_ridge", [34, 48, 63, 79, 100, 110])
    assert key("skinner_ridge", [34, 48, 63, 79, 110]) == key("skinner_ridge", [34, 48, 63, 79, 100, 110])
    assert key("seitah_overlook", [34, 48, 63, 79, 110]) != key("seitah_overlook", [34, 48, 63, 79, 100, 110])
    # 0.98.23: Chal Rocks large no longer holds its 26 and 100 mm - its key changes with the filter
    assert key("chal_rocks_large", [34, 48, 63, 79, 110]) != key("chal_rocks_large", [34, 48, 63, 79, 100, 110])


def test_pinned_entries_win_over_the_found_lists_removals(tmp_path):
    """0.98.15: Chal Rocks 361:ZCAM07105 (low again on 9 Nov) ran as high in 29 frames because the found list's 29 Oct
    "-" stems won over the shipped entry; "+361:ZCAM07105" pins it.  A "-" still wins over an ordinary entry."""
    from rover_photogrammetry.sfm.backlash import is_low_backlash, load_low_backlash
    stem = "ZR0_0361_0698991845_898RAD_N0110000ZCAM07105_0790LMA02"
    g = tmp_path / "found.csv"
    g.write_text(f"-{stem}  # 29 Oct states\n456:ZCAM08474  # drive rule\n", encoding="utf-8")
    lst = load_low_backlash(found=g)
    assert is_low_backlash({"stem": stem, "camera_group": "ZR079", "sol": 361, "sequence": "ZCAM07105"}, lst)
    assert not is_low_backlash({"stem": "ZL0_0456_0710000000_000RAD_N0260000ZCAM08474_0630LMA01", "camera_group": "ZL063",
                                "sol": 456, "sequence": "ZCAM08474"}, lst)     # the shipped -456:ZCAM08474 wins
