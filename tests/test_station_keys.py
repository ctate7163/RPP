"""1.1.5: a change of the command line must not make every station again.

A station step (mesh, depthmaps, ods) runs as ``python -m rover_photogrammetry ...``, so the record of the code it ran
(:mod:`rover_photogrammetry.code_trace`) holds ``rover_photogrammetry/cli.py``'s ``build_parser``, ``main`` and what they read.  A new command, a changed
help text or a new import in there changes the key of every station made so far: hours of GPU time each, for the same
pictures.  Found on 22 Dec 2026, when 1.2.0's ``rpp view`` had done just that.

When this test fails: put the change where no station key sees it (as 1.2.0's ``rover_photogrammetry.viewer.server`` does), or, if
every station is to be made again anyway, write the new keys below and say so in the changelog."""
import json
import sys
from pathlib import Path

import pytest

FILES = {
    "__main__.py": ["<module>"],
    "cli.py": ["<module>", "_common", "_ibr_command", "_ibr_command.<locals>.run", "_study_command", "_study_parsers",
               "build_parser", "main", "setup_logging"],
    "cmod_build.py": ["<module>", "add_parser"],
    "env.py": ["get", "names"],
    "paths.py": ["<module>", "cmods_dir", "data_dir", "package_cmods_dir", "source_root"],
    "pds.py": ["<module>", "add_parser", "camera_of", "default_root", "local_folder", "sol_of"],
}
# of 1.1.4.dev24 bundle f and 1.1.5.dev35; the syntax tree's text differs from one Python to the next
KEYS = {(3, 11): "031a1efa48d06afc", (3, 12): "672b98cf55791a01", (3, 13): "76886f7056a44d9a"}


@pytest.mark.skipif(sys.version_info[:2] not in KEYS, reason="no key written down for this Python")
def test_the_command_line_part_of_every_station_key_is_unchanged():
    from rover_photogrammetry.code_trace import trace_key
    assert trace_key({"files": FILES}) == KEYS[sys.version_info[:2]]


def test_the_skyline_and_the_gates_make_no_station_again():
    """1.2.1: the terrain's horizon, the skyline and the gates work on finished products.  They are not in the hash that keys the
    records made without a trace, and the hash without them counts as 1.2.0's."""
    from rover_photogrammetry.ibr import single_sites as S
    assert {"orbital_horizon.py", "skyline.py", "gates.py", "same_place.py"} <= set(S.NOT_IN_CODE_KEY)
    assert S.code_key() == "a9be52d4eeb26c18" and S.code_hash() != S.code_key()


def test_no_code_that_a_station_step_ran_has_changed():
    """1.2.1: the whole of what the steps ran, from real records, and not the command line alone.  1.2.1.dev7 passed every test
    above and would still have made all stations again: one import in ``waypoints/table.py``, one in ``calib/__init__.py``.

    When this test fails, the names it prints say which files changed.  Move the change to a module that no station step reads
    (:mod:`rover_photogrammetry.waypoints.heading`), or, when every station is to be made again anyway, write the new keys and say so in the
    changelog."""
    from rover_photogrammetry.code_trace import trace_key
    from rover_photogrammetry.ibr import single_sites as S
    d = json.loads((Path(__file__).parent / "data" / "station_code_traced.json").read_text(encoding="utf-8"))
    was = d["keys"].get("%d.%d" % sys.version_info[:2])
    if was is None:
        pytest.skip("no key written down for this Python")
    ex, _ = S._key_files()
    changed = [f for f, q in d["files"].items() if trace_key({"files": {f: q}}, exclude=ex) != was["files"][f]]
    assert not changed
    assert trace_key({"files": d["files"]}, exclude=ex) == was["all"]


def test_no_cloud_and_no_model_is_made_again():
    """Beside the keys of its steps a station has three stamps, each a hash of source files.  A cloud that other fusion code made is
    fused again, and with it the mesh, the depth maps and the panoramas; the full 3D model and the rover in it are made again by the
    next run.  These are the stamps of 1.2.0.  The new name of the package and the new notes of 1.2.2 changed their bytes and no code;
    ``code_trace.SAME_CODE`` says which new stamp counts as which of these.

    When this test fails after a change of notes alone, the stamp it prints takes the place of the left one in ``SAME_CODE``, and in
    ``single_sites.SAME_PRODUCTS`` for the test above.  After a change of code that makes other products write the new stamp here and
    say in the changelog what is made again."""
    import hashlib
    import os
    import rover_photogrammetry
    from rover_photogrammetry import cli
    from rover_photogrammetry.code_trace import same_code
    from rover_photogrammetry.ibr import rover_fit, station_mesh
    assert {"cloud": cli.fusion_code(), "model": station_mesh.model_code(), "rover": rover_fit.model_stamp()} == {
        "cloud": "427539270f02bfad", "model": "83e2f5e7c6a247af",
        "rover": "f93b8a8643d40635" if os.name == "nt" else "e129fe11af6ecac9"}       # the same files: Windows sorts README.md to another place
    # the rover's stamp of both systems, on either: Windows compares names without their case
    here = Path(rover_photogrammetry.__file__).parent
    for key, want in ((lambda p: p.name, "e129fe11af6ecac9"), (lambda p: p.name.lower(), "f93b8a8643d40635")):
        h = hashlib.sha1()
        for f in [here / "ibr" / n for n in ("rover_fit.py", "rover_model.py", "rover_deck.py")] + sorted((here / "data" / "rover").glob("*"), key=key):
            if f.is_file():
                h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
        assert same_code(h.hexdigest()[:16]) == want
