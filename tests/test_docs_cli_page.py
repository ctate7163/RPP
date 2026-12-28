"""docs/cli.md says that its boxes are what the program prints.  Until 1.2.1 they were typed: 8 of 27 commands were not on the page and
about 150 options were missing.  The texts themselves differ a little between Python versions, so the commands and options are compared."""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "docs" / "make_cli_page.py"
if not SCRIPT.is_file():
    pytest.skip("the page's script comes with the repository", allow_module_level=True)
spec = importlib.util.spec_from_file_location("make_cli_page", SCRIPT)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _boxes():
    return {m.group(2): m.group(0) for m in P.BLOCK.finditer(P.PAGE.read_text(encoding="utf-8"))}


def test_every_command_is_on_the_page():
    assert set(P.commands()) | {""} == set(_boxes())


def test_the_options_on_the_page_are_the_programs():
    boxes = _boxes()
    bad = {}
    for c in P.commands():
        page, real = P.options(boxes[c]), P.options(P.help_of(c))
        if page != real:
            bad[c] = {"not on the page": sorted(real - page), "not in the program": sorted(page - real)}
    assert not bad, f"python docs/make_cli_page.py: {bad}"
