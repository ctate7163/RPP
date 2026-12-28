"""1.2.2: a note in the code says what the code does and why.  Who asked for it, in which words and when, belongs in the project's own
pages.  Up to 1.2.0 many notes of this repository quoted messages of its author, with the hour."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "Chris" + "tian"
# who wrote RPP: the license's files, the pages, the products' own metadata and the tests that read it
SAYS_WHO = {"CITATION.cff", "CONTRIBUTING.md", "NOTICE", "README.md", "mkdocs.yml", "pyproject.toml", "docs/station-products.md", "docs/viewer.md",
            "src/rover_photogrammetry/ibr/hf.py", "src/rover_photogrammetry/ibr/web.py", "src/rover_photogrammetry/ibr/xmp.py",
            "src/rover_photogrammetry/viewer/README.md", "src/rover_photogrammetry/viewer/index.html", "tests/test_package.py", "tests/test_rename.py"}
# files whose bytes are part of a block's run key: another note would align the blocks again.  They change with the next camera models
IN_A_RUN_KEY = {"src/rover_photogrammetry/data/cmods/M2020_N_rig.json", "src/rover_photogrammetry/data/cmods/M2020_RL.json",
                "src/rover_photogrammetry/data/cmods/M2020_RR.json", "src/rover_photogrammetry/data/mars2020_mastcam-z_focus_from_below.csv",
                "src/rover_photogrammetry/data/mars2020_mastcam-z_low_backlash_observations.csv"}
OLD_HELP_TEXT = {"src/rover_photogrammetry/code_trace.py"}           # what two help texts said, for the stations' keys


def test_the_notes_quote_nobody():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if out.returncode:
        pytest.skip("not a git checkout")
    found = {}
    for f in out.stdout.decode().split("\0"):
        if not f or f.startswith("paper/") or not (ROOT / f).is_file():
            continue
        n = (ROOT / f).read_bytes().count(AUTHOR.encode())
        if n:
            found[f] = n
    assert not set(found) - SAYS_WHO - IN_A_RUN_KEY - OLD_HELP_TEXT
    assert all(found.get(f, 0) <= 2 for f in SAYS_WHO)              # a name, not a diary
