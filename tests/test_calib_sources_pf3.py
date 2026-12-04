"""1.1.1 (4 Dec 2026): the standard figures find pf3's Navcam joint (<pf3>/N<loop>/navcam_joint) from the promotion
record - on 4 Dec they drew the 27 Oct joint although the pf3 law had been promoted."""
from rpp_studies.paper import calib_sources as CS

LINES = [
    "## 20261118-101500 - the 18 Nov joint",
    r"- `M2020_NL_fisheye_tangential.json` abc from `D:\rover_blocks\camera_analysis\navcal_tied_20261118\navcam_joint\M2020_NL_fisheye_tangential.json`",
    "## 20261204-112500 - pf3 final",
    r"- `M2020_NL_fisheye_tangential.json` def from `D:\rover_blocks_f3\camera_analysis\pf3\N6\navcam_joint\M2020_NL_fisheye_tangential.json`",
    r"- `M2020_N_rig.json` 123 from `D:\rover_blocks_f3\camera_analysis\pf3\N6\navcam_joint\M2020_N_rig.json`",
    "## 20261204-120000 - a hand-made rig package",
    r"- `M2020_N_rig.json` 456 from `D:\code\cmods_candidate_rigT\M2020_N_rig.json`",
]


def test_pf3_navcam_joint_is_a_navcam_source(tmp_path):
    cm = tmp_path / "cmods"
    cm.mkdir()
    (cm / "CHANGES.md").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    src = CS.promoted_sources(cm, on_disk=False)
    assert src["navcam"].replace("/", "\\").endswith(r"pf3\N6")      # not the hand-made package, not the 18 Nov joint
