"""0.93.1: the Hazcam fit from block results (rpp_studies.calibration.hazfit), the fixed Mastcam-Z distortion terms per zoom, the
Z joint's fixed globals, and the new Windows scripts."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------- fixed Mastcam-Z terms
def test_zcam_fixed_terms_per_zoom():
    from rover_photogrammetry.calib import forms
    # 0.95.1 (Christian, 29 Oct): every zoom's k2 held at its last fit rounded down to the tenth
    assert forms.zcam_fixed_terms("ZL034") == {"k2": 0.5} and forms.zcam_fixed_terms("ZR034") == {"k2": 0.6}
    assert forms.zcam_fixed_terms("ZL048") == {"k2": 1.4} and forms.zcam_fixed_terms("ZR048_F02312_reg") == {"k2": 1.4}
    for z in (63, 79, 110):
        for e in ("ZL", "ZR"):
            want = {"k2": 0.0, "p1": 0.0, "p2": 0.0}
            if z == 110:                         # 1 Nov (Christian): 110 mm k1 held at 0 too
                want["k1"] = 0.0
            assert forms.zcam_fixed_terms(f"{e}{z:03d}_F01234") == want
    assert forms.zcam_fixed_terms("NL") == {} and forms.zcam_fixed_terms("FL") == {} and forms.zcam_fixed_terms("Zx") == {}


def test_apply_zcam_fixed_terms_sets_and_holds():
    from rover_photogrammetry.calib import forms
    names = list(forms.FULL_OPENCV_PARAMS)
    cam = {"model": "FULL_OPENCV", "params": [6000, 6000, 800, 600, -0.4, 0.3, 1e-3, -2e-3, 0, 0, 0, 0],
           "fixed_params": ["k3"], "free_params": ["fx", "fy", "k1", "k2", "p1", "p2"]}
    out = forms.apply_zcam_fixed_terms(dict(cam), "ZR110_F02000")
    assert out["params"][names.index("k2")] == 0.0 and out["params"][names.index("p1")] == 0.0
    assert out["params"][names.index("k1")] == 0.0                     # 1 Nov: 110 mm k1 held at 0
    assert set(out["fixed_params"]) == {"k1", "k2", "p1", "p2", "k3"} and out["free_params"] == ["fx", "fy"]
    z34 = forms.apply_zcam_fixed_terms(dict(cam), "ZL034_F00500")
    assert z34["params"][names.index("k2")] == 0.5 and z34["params"][names.index("p1")] == 1e-3   # p1, p2 free at 34
    assert "p1" in z34["free_params"] and "k2" not in z34["free_params"]
    assert forms.apply_zcam_fixed_terms(dict(cam), "ZL048")["params"][names.index("k2")] == 1.4   # 0.95.1: 48 mm k2


def test_zcam_camera_at_keeps_the_promoted_model():
    """The per-image prior keeps the promoted model's own k1, k2 (they belong together); the fixed values are for the
    block BA and the joint."""
    from rover_photogrammetry import calib
    zm = calib.load_zcam(34)
    if zm is None:
        pytest.skip("no Z34 focus model")
    c = zm["cameras"]["ZL034"]
    _, p, _ = calib.zcam_camera_at(zm, "ZL034", c["lines"]["reference_focus"], "backlash")
    assert p[5] == pytest.approx(c["lines"]["backlash"]["k2"]["a"])


def test_groups_and_block_sites():
    t = json.loads((ROOT / "src" / "rover_photogrammetry" / "data" / "sites.json").read_text(encoding="utf-8"))
    g = t["groups"]
    # 24 Oct (Christian): Chal Rocks instead of Chal Rocks Large, without Pico Turquino - a faster run;
    # 27 Oct: Pico Turquino back (a third 48 mm block); later on 27 Oct (Christian's new lists): Chal Rocks Large
    # again, Bright Angel; the Hazcam consensus without Three Forks North; a list per zoom
    # (10:30: Chal Rocks again, not Chal Rocks Large); 28 Oct: Airey Hill in the ecam and zcam consensus lists
    # 0.95.1: Rockytop; Taylorfjellet first (Christian, 29 Oct: the longest block starts first)
    # 1 Nov (Christian): Chal Rocks Large instead of Chal Rocks (its second 34 mm 360), with 79 and 110 mm
    # 2 Nov (Christian): Belva Crater Large instead of Belva Crater, with 110 mm
    # 2 Nov (Christian): the three longest blocks first; Cannery Passage out again
    # 9 Nov (Christian): butler_landing (sols 1-14, site 3 drive 0000) in the zcam consensus
    # 0.97.0 (12 Nov): Rockytop split into the two ridges; four more sites
    # 0.99.5 (16 Nov, the rig knee): Issole / Seitah South (sols 201, 286-339)
    # 0.99.28 (18 Nov): Rockytop one block again (the two ridges merged), aligned first
    assert g["zcam_consensus"] == ["rockytop", "butler_landing", "chal_rocks_large", "issole_seitah_south", "taylorfjellet",
                                   "seitah_overlook", "threeforks_north", "threeforks_south", "belva_crater_large",
                                   "marble_mountain", "bright_angel", "pico_turquino", "south_arm", "overlook_mountain",
                                   "airey_hill", "rose_river_falls", "hippo_pools", "artuby_ridge", "hans_amundsen_workspace", "bunsen_peak",
                                   "cannery_passage"]   # 1.1.0, 2 Dec 2026: Artuby Ridge (34, 63, 110 mm); Bunsen Peak (34 mm, pf3b); z119, 8 Dec: Cannery Passage (48, 63 mm)
    # 16 Nov (Christian): "remove knob mountain from the zcam consensus list since enchanted lake covers the most
    # important site" - out of zcam_consensus and zcam63_consensus; Enchanted Lake is in the joints through zcam34_joint
    assert not any("knob_mountain_large" in g[k] for k in ("zcam_consensus", "zcam63_consensus"))
    assert "enchanted_lake" in g["zcam34_joint"] and "enchanted_lake" in g["zcam63_consensus"]
    # 12 Nov (Christian): Three Forks South in, to read the backlash state of its 34 mm 360
    assert "threeforks_south" in g["zcam34_consensus"]
    # 2 Nov (Christian): Cannery Passage, an unofficial 48 / 63 / 110 mm block (sols 543-552), in no group;
    # 8 Dec (z119, Christian): in the Mastcam-Z consensus and the 48 and 63 mm lists; 1.1.3: with sols 427 and 646
    assert t["sites"]["cannery_passage"]["zcam"] == [48, 63, 110]
    assert sorted(k for k, v in g.items() if "cannery_passage" in v) == ["zcam48_consensus", "zcam63_consensus", "zcam_consensus"]
    assert t["sites"]["cannery_passage"]["sols"] == [[543, 552], [427, 427], [646, 646]]
    assert t["sites"]["olifants_huge"]["sols"] == [[1815, 1889]] and t["sites"]["olifants_huge"]["official_blocks"] == [37, 38]   # 18 Dec 2026: vingeanne_huge renamed
    assert [k for k, v in g.items() if "olifants_huge" in v] == ["ecam_consensus"]            # 18 Dec 2026: in the ecam consensus
    assert "rockytop" in g["zcam79_consensus"] and {"rockytop", "marble_mountain"} <= set(g["zcam110_consensus"])   # 0.99.28: Rockytop one block;   # 0.97.0: the ridges
    assert g["zcam34_joint"][0] == "taylorfjellet"
    assert "airey_hill" not in g["ecam_consensus"] and "airey_hill" in g["zcam_consensus"]   # 2 Nov: out of the Navcam list
    assert "chal_rocks" not in g["zcam34_joint"] and "chal_rocks_large" in g["zcam34_joint"]
    assert t["sites"]["chal_rocks_large"]["zcam"] == [26, 34, 48, 63, 79, 100, 110]   # 0.97.0: 26 and 100 mm
    assert g["hazcam_consensus"] == ["chal_rocks_large", "belva_crater_large", "bell_island", "marble_mountain"]
    b = t["sites"]["belva_crater_large"]                       # 9 Nov: sol 768 approach station, 63 mm ZCAM08785 only
    assert b["zcam"] == [34, 63, 110] and b["zcam_include"] == {"63": ["ZCAM08785"]} and "belva_crater" not in g["zcam110_consensus"]
    assert "belva_crater_large" in g["zcam34_consensus"] and "belva_crater" not in g["zcam34_consensus"]
    assert g["zcam63_consensus"][:5] == ["chal_rocks_large", "seitah_overlook", "bright_angel", "taylorfjellet", "marble_mountain"]   # 0.97.0: five more after them
    assert t["sites"]["bright_angle_large"]["sols"] == [[1175, 1220]] and t["sites"]["bright_angle_large"]["official_blocks"] == []
    assert all(s in t["sites"] for s in g["hazcam_consensus"])
    ob = t["official_blocks"]
    assert ob["3"]["site"] == "chal_rocks" and ob["18"]["site"] == "belva_crater" and ob["9"]["site"] == "threeforks_north"
    assert not [b["site"] for b in ob.values() if b["site"].endswith(("_large", "_huge"))]
    assert g["blocks_all"] == [ob[n]["site"] for n in sorted(ob, key=int)]


def test_shipped_exclusions_22_oct():
    from rover_photogrammetry.pipeline import shipped_exclusions
    ex = shipped_exclusions()
    assert {"seq:ZCAM05060", "seq:ZCAM05062", "seq:ZCAM03017", "*_0076_0673685057_000*", "seq:ZCAM05114",
            "seq:ZCAM05069", "seq:ZCAM05070", "seq:ZCAM05071"} <= set(ex)


def test_reset_cameras_to_start_and_backlash_hold():
    """0.93.1: a weak Hazcam eye is put back to its start camera and held in every later adjustment, the Mastcam-Z
    backlash split included (in a Navcam + Mastcam-Z + Hazcam block the eyes had drifted 1.2 %)."""
    import inspect
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.sfm import backlash, reconstruction as R

    class P:
        settings = {"database": {"cameras": {"FL": 1, "FR": 2}}}
        cameras = {"FL": {"params": [2147.6, 2146.8, 2560.0, 1920.0] + [0.0] * 8},
                   "FR": {"params": [2145.4, 2144.3, 2560.0, 1920.0] + [0.0] * 8}}
    rec = pycolmap.Reconstruction()
    for cid, k in ((1, "FL"), (2, "FR")):
        p = np.array(P.cameras[k]["params"], float)
        p[0] *= 1.012
        rec.add_camera(pycolmap.Camera(camera_id=cid, model="THIN_PRISM_FISHEYE", width=5120, height=3840, params=p))
    assert R.reset_cameras_to_start(rec, P, {"FL"}) == ["FL"]
    assert rec.cameras[1].params[0] == pytest.approx(2147.6) and rec.cameras[2].params[0] == pytest.approx(2145.4 * 1.012)
    assert "hold_cameras" in inspect.signature(backlash.backlash_stage).parameters


def test_sites_duplicate_keys_are_errors(tmp_path):
    from rover_photogrammetry.waypoints.sites import validate_site_table
    t = json.loads((ROOT / "src" / "rover_photogrammetry" / "data" / "sites.json").read_text(encoding="utf-8"))
    assert "delta_front_huge" in t["sites"]
    assert not validate_site_table(ROOT / "src" / "rover_photogrammetry" / "data" / "sites.json")[0]
    f = tmp_path / "sites.json"
    f.write_text('{"sites": {"a": {"sols": [[1, 2]]}, "a": {"sols": [[3, 4]]}}, "groups": {}}', encoding="utf-8")
    err, _ = validate_site_table(f)
    assert any("'a' appears more than once" in e for e in err)


def test_excluded_station_is_not_selected_nor_an_anchor(tmp_path):
    """0.93.1 (Christian): rockytop without S026D0282 (sol 460, mid-drive) - its images are not selected and the two
    sol 456 waypoints within 10 m of it (S026D0218, S026D0160) are not added through it."""
    from rover_photogrammetry import load_waypoints
    from rover_photogrammetry.pipeline import load_settings
    from rover_photogrammetry.select import find_imgs_near
    from rover_photogrammetry.waypoints import blocks as B
    for sol, drive in ((460, 282), (461, 630), (456, 218)):
        for eye in ("NLF", "NRF"):
            (tmp_path / f"{eye}_{sol:04d}_0700000000_000RAD_N026{drive:04d}NCAM00200_0A0195J01.IMG").write_bytes(b"")
    wp = load_waypoints(refresh="never")
    _, rep = find_imgs_near(tmp_path, ["NLF", "NRF"], [[460, 530]], wp, radius_m=10.0)
    assert "S026D0218" in {a["station"] for a in rep["stations_added"]}           # through S026D0282
    paths, rep = find_imgs_near(tmp_path, ["NLF", "NRF"], [[460, 530]], wp, radius_m=10.0, exclude_stations=["S026D0282"])
    assert rep["stations_added"] == [] and rep["stations_in_range"] == ["S026D0630"]
    assert rep["stations_excluded"] == ["S026D0282"] and all("N0260630" in p.name for p in paths)
    # 31 Oct: ZCAM03391 at 79 mm left out too (0 tie points; f 10-11.5 % off)
    # 2 Nov: eight 63 / 79 mm sequences left out (Christian)
    assert load_settings(site="rockytop").exclude == ["S026D0282", "*ZCAM03391_079*", "*ZCAM03400_079*",
                                                      "seq:ZCAM05105", "seq:ZCAM05108", "seq:ZCAM05109",
                                                      "seq:ZCAM05110", "seq:ZCAM05111", "seq:ZCAM05112",
                                                      "seq:ZCAM05115", "seq:ZCAM05116",
                                                      "zoom:110 except seq:ZCAM08529,ZCAM07101,ZCAM08537,ZCAM08548,ZCAM08486,ZCAM08513"]
    st = B.site_waypoint_stats({"sols": [[460, 530]], "settings": {"EXCLUDE": ["S026D0282"]}},
                               B.waypoint_points(ROOT / "src" / "rover_photogrammetry" / "data" / "M20_waypoints.json"))
    assert st["n_nearby"] == 0 and st["max_waypoint_separation_m"] < 30


def test_rochette_excludes_s006d2594():
    from rover_photogrammetry.pipeline import load_settings
    s = load_settings(site="rochette")
    assert s.exclude == ["S006D2594", "*F_0180_0682923713*"] and s.nearby_from_first_sol   # 9 Nov: the sol 180 frame(s)


def test_block_station_images_on_other_sols_are_selected(tmp_path):
    """0.93.3 (Christian): Chal Rocks' sol 102 Mastcam-Z sequence ZCAM08062 at S004D0218 - the block's own sol 99
    station, the rover not yet moved - comes in although sol 102 is outside the block's sols (91-101)."""
    from rover_photogrammetry import load_waypoints
    from rover_photogrammetry.select import find_imgs_near
    for sol, drive, code, seq in ((99, 218, "NLF", "NCAM00599"), (102, 218, "ZL0", "ZCAM08062"),
                                  (102, 372, "ZL0", "ZCAM08070"), (102, 218, "NLF", "NCAM00502")):
        (tmp_path / f"{code}_{sol:04d}_0700000000_000RAD_N004{drive:04d}{seq}_034085A03.IMG").write_bytes(b"")
    wp = load_waypoints(refresh="never")
    nav, rep = find_imgs_near(tmp_path, ["NLF"], [[91, 101]], wp, radius_m=10.0)
    assert {p.name[:8] for p in nav} == {"NLF_0099", "NLF_0102"}
    assert rep["own_station_other_sols"] == [{"station": "S004D0218", "images": 1, "sols": [102]}]
    z, zr = find_imgs_near(tmp_path, ["ZL0"], [[91, 101]], wp, radius_m=10.0, anchor_stations=rep["stations_in_range"])
    assert [p.name for p in z] == ["ZL0_0102_0700000000_000RAD_N0040218ZCAM08062_034085A03.IMG"]   # not S004D0372
    _, r2 = find_imgs_near(tmp_path, ["NLF"], [[91, 101]], wp, radius_m=10.0, min_sol=103)
    assert r2["own_station_other_sols"] == []                                                  # min_sol holds


def test_zcam00015_kept_and_origny_navcam_only():
    """22 Oct (Christian): ZCAM00015 is kept (not caught by seq:ZCAM00*); Origny has no Mastcam-Z 34 mm 360."""
    from rover_photogrammetry.pipeline import shipped_exclusions
    assert "!seq:ZCAM00015" in shipped_exclusions()
    t = json.loads((ROOT / "src" / "rover_photogrammetry" / "data" / "sites.json").read_text(encoding="utf-8"))
    # 2 Dec 2026 (Christian: "any remaining blocks without any zcam focal lengths should at least have 110 mm"): no 34 mm
    assert t["sites"]["origny"]["zcam"] == [110] and t["sites"]["origny_large"]["zcam"] == [110]
    origny = next(b for b in t["official_blocks"].values() if b["site"] == "origny")   # block 36 since Curtis Ridge (9 Nov)
    assert origny["mastcam_z_360"] == []


def test_mask_inference_off_by_sequence():
    """0.93.8 (Christian, 23 Oct): no_mask_inference_at takes sequence ids as well as stations."""
    from rover_photogrammetry.config import mask_inference_skipped, parse_sequences, parse_stations, sequence_of
    spec = ["S032D1184", "NCAM00699", "seq:ZCAM00034"]
    assert parse_stations(spec) == {(32, 1184)} and parse_sequences(spec) == {"NCAM00699", "ZCAM00034"}
    assert sequence_of("FLF_0681_0727400287_565RAD_N0320908FHAZ08111_0A0095J01") == "FHAZ08111"
    assert mask_inference_skipped(spec, 32, 1184)
    assert mask_inference_skipped(spec, 4, 100, sequence="NCAM00699")
    assert mask_inference_skipped(spec, 4, 100, name="NLF_0093_0675031997_228RAS_N0040100NCAM00699_01_295J01")
    assert not mask_inference_skipped(spec, 4, 100, name="NLF_0093_0675031997_228RAS_N0040100NCAM00700_01_295J01")
    from rover_photogrammetry.waypoints.sites import validate_site_table
    err, _ = validate_site_table()
    assert not err, err


def test_zcam01023_01025_kept_and_lightglue_prior_pairs():
    """0.93.8: ZCAM01025 kept despite seq:ZCAM01* (0.94.4: ZCAM01023 excluded again, and FHAZ00202/215/216; 27 Oct
    (Christian): ZCAM01025 excluded too); LightGlue on a big block gets the prior pairs."""
    from rover_photogrammetry.pipeline import shipped_exclusions
    from rover_photogrammetry.sfm.workdir import apply_exclusions
    metas = [{"stem": f"ZL0_0682_0727400000_000RAD_N0320908{q}_034085A01", "sequence": q, "sol": 682, "site": 32,
              "drive": 908} for q in ("ZCAM01023", "ZCAM01025", "ZCAM01024", "FHAZ00202", "FHAZ00215", "FHAZ00216",
                                     "FHAZ00207")]
    kept, dropped = apply_exclusions(metas, shipped_exclusions())
    assert sorted(m["sequence"] for m in kept) == ["FHAZ00207"]
    import inspect
    from rover_photogrammetry import pipeline
    assert '("lightglue", "sift+lightglue") and big' in inspect.getsource(pipeline)


def test_0940_exclusions_before_processing_and_exposure_mask_off():
    """0.94.0: the shipped exclusion list applies to the selected products; no_mask_inference_at by exposure."""
    from rover_photogrammetry.pipeline import PROCESS_RULES, exclude_products, product_meta, shipped_exclusions
    assert PROCESS_RULES == 6
    ps = ["/x/ZL0_0091_0675031997_228RAD_N0040100ZCAM03017_034085A03.IMG",
          "/x/ZL0_0091_0675031997_228RAD_N0040100ZCAM00034_034085A03.IMG",
          "/x/NLF_0093_0675176765_000RAS_N0040100NCAM00699_01_295J01.IMG"]
    assert product_meta(ps[0])["filename"] == {"stem": Path(ps[0]).stem, "sol": 91, "site": 4, "drive": 100,
                                               "sequence": "ZCAM03017"}
    kept, ex = exclude_products(ps, shipped_exclusions())
    assert [Path(k).name for k in kept] == [Path(ps[1]).name, Path(ps[2]).name] and len(ex) == 1
    from rover_photogrammetry.config import mask_inference_skipped, parse_stations
    spec = ["0093_0675176765_000", "S032D1184"]
    assert parse_stations(spec) == {(32, 1184)}
    assert mask_inference_skipped(spec, 4, 100, name=Path(ps[2]).stem)
    assert not mask_inference_skipped(spec, 4, 100, name="NLF_0093_0675176999_000RAS_N0040100NCAM00699_01_295J01")
    from rover_photogrammetry.waypoints.sites import load_site_table
    t = load_site_table()["sites"]
    for s in ("chal_rocks", "chal_rocks_large", "chal_rocks_tiny"):
        assert t[s]["no_mask_inference_at"] == ["0093_0675176765_000", "0093_0675177115_000", "0360_0698912834_738", "ZCAM00034", "ZCAM08060",
                                                "RHAZ0*"]


def test_0940_models_in_use_and_first_calibration_ratio():
    """0.94.0: Z63 and FL (athermal) in use; a 110 mm model needs no low-state lines; the start of a new zoom has the
    default high / low ratio."""
    from rover_photogrammetry import calib
    from rover_photogrammetry.calib import forms
    z63 = calib.load_zcam(63)
    # 0.95.0: form, not values (the models in use are promoted outside git; a measured Z63 ratio is in range)
    assert z63 is not None and all(1.004 <= gm["regular_ratio"] <= 1.016 for gm in z63["cameras"].values())
    fl = json.loads((ROOT / "src" / "rover_photogrammetry" / "data" / "cmods" / "M2020_FL.json").read_text())
    assert "thermal" in fl and "fx_ppm_per_degC" in fl["thermal"] and "k1_per_degC" in fl["thermal"] and fl.get("source")
    m = {"cameras": {"ZL110": {"lines": {"backlash": {"fx": {"a": 1.0}, "fy": {"a": 1.0}}}, "pp0_px": [1, 2]}}}
    assert not forms.validate_zcam(m)
    m["cameras"]["ZL063"] = {"lines": {"backlash": {"fx": {"a": 1.0}, "fy": {"a": 1.0}}}, "pp0_px": [1, 2]}
    assert any("ZL063: no regular line" in x for x in forms.validate_zcam(m))
    from rover_photogrammetry.pipeline import load_settings
    assert load_settings(None, "chal_rocks_tiny").exclude == ["S004D0218", "seq:ZCAM08390"]


def test_zcam_include_keeps_only_listed_sequences_at_a_zoom():
    """0.95.1 (Christian, 29 Oct: "add some z110 into Rockytop, but not all of them"): a site's zcam_include
    {zoom: [sequences]} becomes the exclusion "zoom:110 except seq:..." - the other 110 mm frames are left out, every
    other zoom and the listed sequences kept; the Navcam keys do not see it."""
    from rover_photogrammetry.pipeline import load_settings as run_settings, zcam_include_entries
    from rover_photogrammetry.sfm.workdir import apply_exclusions, exclusion_matches
    e = zcam_include_entries({"110": ["ZCAM08529", "zcam07101"]})
    assert e == ["zoom:110 except seq:ZCAM08529,ZCAM07101"]
    mk = lambda seq, z: {"filename": {"stem": f"ZL0_0500_0700000000_000RAD_N0260000{seq}_{z:03d}0LMA01", "sol": 500,  # noqa: E731
                                      "site": 26, "drive": 0, "sequence": seq}}
    assert exclusion_matches(mk("ZCAM01234", 110), e[0]) and not exclusion_matches(mk("ZCAM08529", 110), e[0])
    assert not exclusion_matches(mk("ZCAM01234", 34), e[0]) and not exclusion_matches(mk("ZCAM07101", 110), e[0])
    assert exclusion_matches(mk("ZCAM01234", 110), "zoom:110") and not exclusion_matches(mk("NCAM00001", 110), "zoom:x")
    kept, removed = apply_exclusions([mk("ZCAM01234", 110), mk("ZCAM08529", 110), mk("ZCAM01234", 63)], e)
    assert len(kept) == 2 and removed[0]["image"].endswith("ZCAM01234_1100LMA01")
    s = run_settings(site="rockytop")
    assert "zoom:110 except seq:ZCAM08529,ZCAM07101,ZCAM08537,ZCAM08548,ZCAM08486,ZCAM08513" in s.exclude and "S026D0282" in s.exclude
    assert any(x.startswith("zoom:110") for x in run_settings(site="taylorfjellet").exclude)
    assert not any(str(x).startswith("zoom:") for x in s.replace(include_zcam=False).key_dict()["exclude"])
    assert any(str(x).startswith("zoom:") for x in s.replace(include_zcam=True).key_dict()["exclude"])



def test_marble_mountain_leaves_out_zcam10008_at_110mm():
    """0.95.1 (Christian, 29 Oct): Marble Mountain without ZCAM10008's 110 mm frames; a Mastcam-Z pattern stays out
    of the Navcam keys."""
    from rover_photogrammetry.pipeline import load_settings
    from rover_photogrammetry.sfm.workdir import exclusion_matches
    s = load_settings(site="marble_mountain")
    assert s.exclude == ["*ZCAM10008_110*"]
    mk = lambda z: {"filename": {"stem": f"ZR0_1980_0900000000_000RAD_N0910852ZCAM10008_{z:03d}0LMA01"}}   # noqa: E731
    assert exclusion_matches(mk(110), s.exclude[0]) and not exclusion_matches(mk(63), s.exclude[0])
    assert s.replace(include_zcam=False).key_dict()["exclude"] == []
    assert s.replace(include_zcam=True).key_dict()["exclude"] == ["*ZCAM10008_110*"]
