"""1.1.5: a change of the command line must not make every station again.

A station step (mesh, depthmaps, ods) runs as ``python -m rover_photogrammetry ...``, so the record of the code it ran
(:mod:`rover_photogrammetry.code_trace`) holds ``rover_photogrammetry/cli.py``'s ``build_parser``, ``main`` and what they read.  A new command, a changed
help text or a new import in there changes the key of every station made so far: hours of GPU time each, for the same
pictures.  Found on 22 Dec 2026, when 1.2.0's ``rpp view`` had done just that.

When this test fails: put the change where no station key sees it (as 1.2.0's ``rover_photogrammetry.viewer.server`` does), or, if
every station is to be made again anyway, write the new keys below and say so in the changelog."""
import sys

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
