"""0.97.0: rpp_studies.validation - the pair rotation recovered from synthetic matches, the ledger, the site rules."""
import json


def test_workspace_station_warns_and_sites_of_0p97():
    from rover_photogrammetry.sfm.health import DEFAULT_THRESHOLDS, _status, is_workspace_station, shift_spread_checks
    from rover_photogrammetry.waypoints.sites import load_site_table
    assert is_workspace_station("Sol1635-1640 S079D0732") and not is_workspace_station("Sol1606 S078D4826")
    st = {"a": {"label": "Sol1635-1640 S079D0732", "shift_spread_m": 0.65}, "b": {"label": "Sol1606 S078D4826", "shift_spread_m": 0.02}}
    sp = shift_spread_checks(st)
    assert sp["workspace"][1] == 0.65 and sp["station"][1] == 0.02
    assert _status("workspace_station_shift_spread_m", 0.65, DEFAULT_THRESHOLDS) == "warn"
    assert _status("within_station_shift_spread_m", 0.65, DEFAULT_THRESHOLDS) == "fail"
    t = load_site_table()
    s = t["sites"]
    assert set(s["rockytop"]["zcam_include"]) == {"110"} and s["rose_river_falls"]["zcam"] == [34, 63, 110]
    assert "zcam_joint_exclude" not in s["wildcat_ridge"] and s["skinner_ridge"]["sols"] == [[460, 499]]
    for z in ("chal_rocks_large", "seitah_overlook"):                    # 26 and 100 mm
        assert s[z]["zcam"] == [26, 34, 48, 63, 79, 100, 110]
    assert s["seitah_overlook"]["settings"]["EXCLUDE"] == ["*ZCAM08122_034*"]
    for g in ("zcam_consensus", "zcam34_consensus", "zcam79_consensus", "zcam110_consensus"):   # 0.99.28 (18 Nov 2026):
        assert "rockytop" in t["groups"][g] and "wildcat_ridge" not in t["groups"][g] and "skinner_ridge" not in t["groups"][g]   # one block again
    assert "rockytop_skinner" not in t["groups"]["zcam_consensus"]
    assert s["overlook_mountain"]["sols"] == [[1145, 1157]] and s["overlook_mountain"]["zcam"] == [48, 63, 79, 110]
    assert s["hippo_pools"]["zcam"] == [34, 48, 63, 110]
    for n in ("rose_river_falls", "taylorfjellet", "overlook_mountain", "hippo_pools"):
        assert n in t["groups"]["zcam_consensus"]
    assert "knob_mountain_large" not in t["groups"]["zcam_consensus"]          # 16 Nov 2026: Enchanted Lake covers it


def test_health_table_with_a_warn_only_check():
    """0.97.3: the workspace check has no fail limit; the table printed it with ``:g`` and every block with a
    several-sol station failed at its end (Wildcat Ridge, freeze of 12 Nov 2026)."""
    from rover_photogrammetry.sfm.health import health_table
    rep = {"verdict": "warn", "note": "x", "checks": [
        {"status": "warn", "section": "poses", "check": "workspace_station_shift_spread_m", "value": 0.65, "unit": "m",
         "warn": 0.1, "fail": None, "note": "arm workspace"},
        {"status": "pass", "section": "poses", "check": "within_station_shift_spread_m", "value": 0.01, "unit": "m",
         "warn": 0.1, "fail": 0.3, "note": ""}]}
    t = health_table(rep)
    assert "no fail limit" in t and "fail 0.3" in t


def test_adjusted_on_disk_only_for_an_unfinished_run_of_the_same_key(tmp_path, monkeypatch):
    """0.97.3: a run that failed after its adjustment and export is finished from disk - only with the same run key,
    no run_done.json, a summary newer than run_settings.json and the same number of images."""
    import os
    import rover_photogrammetry.pipeline as P
    import rover_photogrammetry.sfm as S
    import rover_photogrammetry.sfm.reconstruction as R
    root = tmp_path
    (root / "error_input").mkdir()
    rs, sm = root / P.RUN_SETTINGS, root / "error_input" / "summary.json"
    rs.write_text(json.dumps({"run_key": "k1"}))
    sm.write_text(json.dumps({"tracks": 5}))
    os.utime(rs, (1000, 1000)); os.utime(sm, (2000, 2000))

    class Proj:
        images = [1, 2, 3]
        root = tmp_path
    monkeypatch.setattr(S.SfmProject, "load", staticmethod(lambda r: Proj()))
    monkeypatch.setattr(R, "load_alignment", lambda p: "rec")
    assert P._adjusted_on_disk(root, "k1", 3)[1:] == ("rec", {"tracks": 5})
    assert P._adjusted_on_disk(root, "k2", 3) is None                      # another key
    assert P._adjusted_on_disk(root, "k1", 4) is None                      # another image set
    os.utime(sm, (500, 500))
    assert P._adjusted_on_disk(root, "k1", 3) is None                      # the summary is of a run before
    os.utime(sm, (2000, 2000))
    (root / P.RUN_DONE).write_text("{}")
    assert P._adjusted_on_disk(root, "k1", 3) is None                      # finished: nothing to recover
