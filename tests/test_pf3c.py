"""1.1.3: pf3c - the zoom joints' gauge, the frames left out and the test variants of the pf3 chain (no adjustment
is run here; the joint itself is tested in test_calib_ztied.py)."""
import argparse
import json

import pytest


def _args(**kw):
    a = argparse.Namespace(zcam_seq_gauge=None, zcam_leave_out=None, zoom_variants=[])
    a.__dict__.update(kw)
    return a


def test_zoom_args_default_is_the_pf3_form():
    from rpp_studies.calibration import pf3
    assert pf3.zoom_args(_args(), 63) == []                      # nothing added: the joints run as pf3 ran them


def test_zoom_args_gauge_leave_out_and_variants():
    from rpp_studies.calibration import pf3
    a = _args(zcam_seq_gauge="sum_to_zero", zcam_leave_out=["63:rose_river_falls:*ZCAM08462*", "100:olifants:*ZR0_1880*"])
    assert pf3.zoom_args(a, 63) == ["--zcam-seq-gauge", "sum_to_zero", "--zcam-leave-out", "rose_river_falls:*ZCAM08462*"]
    assert pf3.zoom_args(a, 48) == ["--zcam-seq-gauge", "sum_to_zero"]
    assert pf3.zoom_args(a, 100)[-1] == "olifants:*ZR0_1880*"
    z, extra, why = pf3.ZOOM_VARIANTS["no_rockytop"]
    assert z == 63 and why
    # a variant's frames are added to the run's in ONE option (a repeated nargs option keeps only the last)
    got = pf3.zoom_args(a, 63, extra)
    assert got == ["--zcam-seq-gauge", "sum_to_zero", "--zcam-leave-out", "rose_river_falls:*ZCAM08462*", "rockytop:*"]
    assert got.count("--zcam-leave-out") == 1
    # a variant's gauge replaces the run's; its other options follow
    assert pf3.zoom_args(a, 63, pf3.ZOOM_VARIANTS["prior_gauge"][1])[:2] == ["--zcam-seq-gauge", "prior"]
    assert pf3.zoom_args(a, 63, pf3.ZOOM_VARIANTS["slope_free"][1])[-1] == "--zcam-no-slope-floor"
    assert pf3.zoom_args(a, 63, pf3.ZOOM_VARIANTS["rig_rotation"][1])[-2:] == ["--zcam-rig-fit", "rotation"]


def test_every_variant_option_is_one_the_joint_command_has():
    from rpp_studies.calibration import cli, pf3
    src = open(cli.__file__, encoding="utf-8").read()
    for name, (_, extra, _) in pf3.ZOOM_VARIANTS.items():
        for tok in extra:
            if tok.startswith("--"):
                assert f'"{tok}"' in src, (name, tok)
    assert '"sum_to_zero"' in src


def test_pf3_parser_takes_the_pf3c_options():
    from rpp_studies.calibration import pf3
    a = pf3.parser().parse_args(["--root", "R", "--out", "O", "--zcam-seq-gauge", "sum_to_zero",
                                 "--zcam-leave-out", "63:rose_river_falls:*ZCAM08462*",
                                 "--zoom-variants", "no_rockytop", "slope_free"])
    assert a.zcam_seq_gauge == "sum_to_zero" and a.zoom_variants == ["no_rockytop", "slope_free"]
    b = pf3.parser().parse_args(["--root", "R", "--out", "O"])
    assert b.zcam_seq_gauge is None and b.zcam_leave_out is None and b.zoom_variants == []
    with pytest.raises(SystemExit):
        pf3.parser().parse_args(["--root", "R", "--out", "O", "--zoom-variants", "nope"])


def test_leave_out_table_refuses_typos():
    from rpp_studies.calibration.cli import leave_out_table
    sites = {"rose_river_falls": {}, "rockytop": {}}
    assert leave_out_table(None, sites) == {}
    assert leave_out_table(["rose_river_falls:*ZCAM08462*", "rose_river_falls:*X*", "rockytop:*"], sites) == \
        {"rose_river_falls": ["*ZCAM08462*", "*X*"], "rockytop": ["*"]}
    for bad in ("rose_river_fall:*ZCAM08462*", "rose_river_falls", "rose_river_falls:", ":*ZCAM08462*"):
        with pytest.raises(SystemExit):
            leave_out_table([bad], sites)


def test_gauge_check_by_class():
    from rpp_studies.calibration.ztied import gauge_check
    rows = [{"eye": "ZL063", "states": ["backlash"], "observations": 3000, "ppm": 2000.0, "held": None},
            {"eye": "ZL063", "states": ["backlash", "regular"], "observations": 1000, "ppm": 0.0, "held": None},
            {"eye": "ZL063", "states": ["regular"], "observations": 500, "ppm": -400.0, "held": None},
            {"eye": "ZL063", "states": ["backlash"], "observations": 900, "ppm": 0.0, "held": "held at 0: 3 frames (< 5)"},
            {"eye": "ZL063", "states": ["backlash"], "observations": 900, "ppm": -9000.0, "held": "prior only: 1 frames (< 5)"}]
    g = gauge_check(rows)["ZL063"]
    assert g["high"]["sequences"] == 2 and g["high"]["weighted_mean_ppm"] == pytest.approx(1500.0)
    assert g["low_only"]["sequences"] == 1 and g["low_only"]["weighted_mean_ppm"] == pytest.approx(-400.0)
    assert g["all"]["observations"] == 4500 and g["all"]["weighted_mean_ppm"] == pytest.approx((6e6 - 2e5) / 4500)
    assert gauge_check([]) == {}


def test_sequence_groups_thin_sequences_on_the_prior():
    from rpp_studies.calibration import ztied as Z
    zunits = {1: {"group": "ZL063", "seq": "a|s100|ZCAM00001", "images": 20, "observations": 9000, "state": "backlash", "dF": 0.0, "focus": 2500},
              2: {"group": "ZL063", "seq": "a|s101|ZCAM00033", "images": 1, "observations": 600, "state": "backlash", "dF": 0.0, "focus": 2500},
              3: {"group": "ZL063", "seq": "a|s102|ZCAM00002", "images": 9, "observations": 100, "state": "regular", "dF": 0.0, "focus": 2500}}
    free, info = Z.sequence_groups(zunits)
    assert set(free) == {("ZL063", "a|s100|ZCAM00001")}
    assert info[("ZL063", "a|s101|ZCAM00033")]["held"] == f"held at 0: 1 frames (< {Z.MIN_SEQ_IMAGES})"
    assert info[("ZL063", "a|s102|ZCAM00002")]["held"] == f"held at 0: 100 observations (< {Z.MIN_SEQ_OBS})"
    free2, info2 = Z.sequence_groups(zunits, few="prior")
    assert len(free2) == 3                                         # each has an offset of its own
    assert info2[("ZL063", "a|s101|ZCAM00033")]["held"].startswith("prior only: 1 frames") and info2[("ZL063", "a|s101|ZCAM00033")]["few"]
    assert info2[("ZL063", "a|s100|ZCAM00001")]["held"] is None and not info2[("ZL063", "a|s100|ZCAM00001")].get("few")
    with pytest.raises(ValueError):
        Z.sequence_groups(zunits, few="drop")


def _joint(folder, fx, gauge, rk_ppm, left=None):
    folder.mkdir(parents=True)
    d = {"sequence_gauge": gauge, "blocks": ["rockytop", "bright_angel"], "leave_out_patterns": left or {},
         "slope_floor": {"held_at_0": {"ZL063": -0.009}}, "zcam": {"zcam_median_px": 0.219},
         "eyes": {"ZL063": {"terms": {"a_fx_backlash": fx, "a_fx_regular": fx / 1.0052, "b": 0.0}, "regular_bins": 3,
                            "ratio_hold": None, "f0_sd": {"adopted_px": 2.2}}},
         "sequence_offsets": [
             {"eye": "ZL063", "block": "bright_angel", "sol": 1178, "sequence": "ZCAM09220", "states": ["backlash"],
              "images": 179, "observations": 130000, "ppm": 1500.0 if gauge == "prior" else 0.0, "sd_ppm": 80.0, "held": None},
             {"eye": "ZL063", "block": "rockytop", "sol": 507, "sequence": "ZCAM08530", "states": ["regular"],
              "images": 6, "observations": 8500, "ppm": rk_ppm, "sd_ppm": 75.0, "held": None}]}
    (folder / "zcam_joint.json").write_text(json.dumps(d))


def test_zoom_summary_compares_with_the_first_pass(tmp_path):
    from rpp_studies.calibration import pf3
    first, out = tmp_path / "pf3", tmp_path / "pf3c"
    _joint(first / "Z063_held", 8610.22, "prior", -352.0)
    (first / "pf3_status.json").write_text(json.dumps({"zooms": {"63": {"chosen": "held"}}}))
    _joint(out / "Z063_held", 8610.22 * (1 + 1650e-6), "sum_to_zero", -2000.0, {"rose_river_falls": ["*ZCAM08462*"]})
    _joint(out / "Z063_no_rockytop", 8610.22 * (1 + 1700e-6), "sum_to_zero", -2100.0)

    class R:
        pass
    r = R()
    r.out, r.log = out, lambda m: None
    r.status = {"pass2_of": str(first),
                "zooms": {"63": {"state": "done", "chosen": "held", "held": {"folder": str(out / "Z063_held")}},
                          "variants": {"no_rockytop": {"zoom": 63, "folder": str(out / "Z063_no_rockytop"), "why": "without Rockytop"}}}}
    s = pf3.zoom_summary(r)
    rows = s["zooms"]["63"]
    assert list(rows) == ["first pass", "this run", "no_rockytop"]
    assert rows["first pass"]["eyes"]["ZL063"]["gauge"]["high"] == pytest.approx(1500.0)
    assert rows["this run"]["eyes"]["ZL063"]["gauge"]["high"] == pytest.approx(0.0)
    assert rows["this run"]["eyes"]["ZL063"]["high_over_low"] == pytest.approx(1.0052)
    md = (out / "zoom_summary.md").read_text()
    assert "| this run | sum_to_zero | ZL063 | 8624.43 | +1650 |" in md
    assert "(held at 0)" in md and "frames left out: rose_river_falls *ZCAM08462*" in md
    assert "| first pass | ZL063 | 507 | ZCAM08530 | low | 6 | -352 |" in md and "- no_rockytop: without Rockytop" in md


def test_second_pass_runs_the_zoom_joints_and_nothing_else(tmp_path, capsys):
    """1.1.3: a second pass (pf3c) from a first pass that took six loops.  Before the fix its loop step took loop 3 for
    the final one and cleared every later step, so the deck joints of the errors step and the tests would have run
    again in the second pass's folder.  Dry run: the commands only."""
    from rpp_studies.calibration import pf3
    first, out = tmp_path / "pf3", tmp_path / "pf3c"
    (first / "final").mkdir(parents=True)
    for n in pf3.NAV_FILES + pf3.HAZ_FILES:
        (first / "final" / n).write_text("{}")
    loops = {str(k): {s: {"state": "done"} for s in pf3.LOOP_STEPS} for k in range(1, 7)}
    for k in range(1, 7):
        loops[str(k)]["compare"]["converged"] = (k in (3, 6))
    (first / "pf3_status.json").write_text(json.dumps({
        "steps": {s: {"state": "done"} for s in pf3.STEPS}, "loops": loops, "final_loop": 6, "extra_loops": 3,
        "zooms": {"63": {"state": "done", "chosen": "held"}, "ladder": {"exit": 0, "block": "B"}}}))
    rc = pf3.main(["--root", str(tmp_path / "root"), "--out", str(out), "--pass2-of", str(first), "--pass2-steps", "zooms", "report",
                   "--cmods-from", str(tmp_path / "cmods"), "--no-wait", "--tests", "none", "--zooms", "48", "63", "--scale-test-zooms",
                   "--zcam-seq-gauge", "sum_to_zero", "--zcam-leave-out", "63:rose_river_falls:*ZCAM08462*",
                   "--zoom-variants", "no_rockytop", "--dry-run"])
    assert rc == 0
    log = (out / "pf3_log.txt").read_text()
    assert "joint_ba.py" not in log and "the final loop is now" not in log and "calib navcam" not in log
    assert "a second pass runs no loop" in log
    cmds = [l for l in log.splitlines() if " $ " in l]
    assert len(cmds) == 3 and all("calib zcam" in c and "--no-promote" in c for c in cmds)       # 48, 63, the variant
    assert cmds[1].endswith("--zcam-seq-gauge sum_to_zero --zcam-leave-out rose_river_falls:*ZCAM08462*")
    assert "Z063_no_rockytop" in cmds[2] and cmds[2].endswith("rose_river_falls:*ZCAM08462* rockytop:*")
    st = json.loads((out / "pf3_status.json").read_text())
    assert st["final_loop"] == 6 and st["pass2_of"] == str(first)
    assert st["zooms"]["63"]["args"] == ["--zcam-seq-gauge", "sum_to_zero", "--zcam-leave-out", "rose_river_falls:*ZCAM08462*"]
    assert st["zooms"]["variants"]["no_rockytop"]["zoom"] == 63
    assert st["zooms"]["ladder"]["block"] == "B" and "zoom ladder:" not in log        # the first pass's ladder stands
