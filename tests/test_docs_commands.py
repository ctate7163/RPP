"""1.2.0: what a reader types first must exist.  On 21 Dec 2026 `pip install rover-photogrammetry` gave 1.0.6, which has no
``rpp cmod`` - the README's first command - and the documented fallback of ``rpp example fetch`` ended in a traceback.

* every ``rpp ...`` command in the README and the first pages of the documentation is one the command line accepts;
* the README, the documentation and CITATION.cff say the same thing about which version is released.

No network, no heavy packages: part of CI's quick job."""
import calendar
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "docs/index.md", "docs/installation.md", "docs/quickstart.md", "docs/camera-model.md",
         "docs/tutorial.md")
GITHUB = "git+https://github.com/ctate7163/RPP.git"


def _text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def documented_commands(text):
    """``(arguments, copied)`` of every ``rpp ...`` in a page.  ``copied``: a line of a fenced block, which a reader
    pastes as it is; otherwise inline code in a sentence, which may only name a command (``rpp run``).  A usage line
    is made a call: ``[--option X]`` loses its brackets and ``FIRST LAST`` become numbers.  Left out: a line with a
    choice (``a|b``) or an ellipsis."""
    found = []
    for block in re.findall(r"```[a-z]*\n(.*?)```", text, re.S):
        found += [(ln.strip(), True) for ln in block.splitlines() if ln.strip().startswith("rpp ")]
    found += [(c, False) for c in re.findall(r"(?<!`)`(rpp [^`\n]+)`(?!`)", re.sub(r"```.*?```", "", text, flags=re.S))]
    out = []
    for c, copied in found:
        if "|" in c or "..." in c:
            continue
        c = c.replace("[", " ").replace("]", " ").replace("FIRST LAST", "1 2")
        args = shlex.split(c, comments=True)[1:]
        if args and (args, copied) not in out:
            out.append((args, copied))
    return out


@pytest.mark.parametrize("page", PAGES)
def test_every_documented_command_is_one_the_command_line_accepts(page, capsys):
    """A pasted line must parse as it stands.  A command named in a sentence must exist with the options shown; it
    may lack its site, folder or file."""
    from rover_photogrammetry import cli
    parser = cli.build_parser()
    cmds = documented_commands(_text(page))
    bad = []
    for args, copied in cmds:
        try:
            parser.parse_args(args)
        except SystemExit as e:
            if e.code in (0, None):                              # --version and --help leave with 0
                continue
            why = capsys.readouterr().err.strip().splitlines()[-1]
            if not copied and "the following arguments are required" in why:
                continue
            bad.append("rpp " + " ".join(args) + ":  " + why)
    assert not bad, f"{page} names commands the command line does not accept:\n  " + "\n  ".join(bad)
    if page in ("README.md", "docs/quickstart.md"):
        assert [a for a, copied in cmds if copied], f"{page} shows no rpp command to paste"


def test_the_first_commands_of_the_readme_are_there():
    """The camera-model command, the doctor and the example: the three things the README sends a new reader to."""
    cmds = [" ".join(a[:2]) for a, copied in documented_commands(_text("README.md")) if copied]
    for want in ("cmod build", "doctor", "example fetch", "run rockytop_example"):
        assert want in cmds, (want, cmds)


def test_readme_docs_and_citation_agree_on_the_released_version():
    import rover_photogrammetry
    released = re.search(r"^version:\s*(\S+)", _text("CITATION.cff"), re.M).group(1)
    # the version and its date are the first thing on the front page and on the documentation's home page
    y, m, d = map(int, re.search(r"^date-released:\s*(\d+)-(\d+)-(\d+)", _text("CITATION.cff"), re.M).groups())
    line = f"**Version {released}**, {d} {calendar.month_name[m]} {y} ("
    for page in ("README.md", "docs/index.md"):
        assert _text(page).splitlines()[2].startswith(line), f"{page}: its third line does not begin with {line!r}"
    minor = ".".join(rover_photogrammetry.__version__.split(".")[:2])
    for page in ("README.md", "docs/index.md"):
        assert f"Status in {minor} |" in _text(page), f"{page}: the camera table is not headed 'Status in {minor}'"
    if ".dev" in rover_photogrammetry.__version__:
        assert released != re.sub(r"\.dev\d+$", "", rover_photogrammetry.__version__), "CITATION.cff names a version that is not released"
    else:
        assert released == rover_photogrammetry.__version__                      # a release cites itself
        for page in ("docs/installation.md", "docs/status.md"):
            assert f"RPP {released}" in _text(page), f"{page} does not say that it describes {released}"
    # the install is the release on PyPI (the README is also PyPI's page); the repository's newest state is the other way
    for page in ("README.md", "docs/installation.md", "docs/quickstart.md"):
        assert 'pip install "rover-photogrammetry[pipeline]"\n' in _text(page), f"{page}: the install line"
    for page in ("README.md", "docs/camera-model.md"):
        assert "pip install rover-photogrammetry\n" in _text(page), f"{page}: the camera-model install line"
    for page in ("README.md", "docs/installation.md"):
        assert f'pip install "rover-photogrammetry[pipeline] @ {GITHUB}"' in _text(page), f"{page}: the newest state"
    assert not re.search(r"^pip install .*github\.com", "\n".join(_text(p) for p in PAGES), re.M), "a page installs from GitHub first"


def test_doctor_exits_0_when_a_run_can_work_and_names_the_next_step(capsys, monkeypatch):
    """1.2.0.dev1: on a fresh install with everything in place ``rpp doctor`` exited 1, because RPP_PDS and
    RPP_SCAPES were not set (the example needs neither); with torch or pycolmap missing it exited 0."""
    import importlib.util
    from rover_photogrammetry import cli
    for v in ("RPP_PDS", "RPP_SCAPES", "MPPP_PDS", "MPPP_SCAPES"):
        monkeypatch.delenv(v, raising=False)
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    have = all(importlib.util.find_spec(m) for m in ("pycolmap", "pyceres", "torch", "kornia"))
    assert rc == (0 if have else 1), out
    last = out.strip().splitlines()[-1]
    assert last.startswith("next "), last
    assert ("rpp example fetch" in last) if have else ('pip install "rover-photogrammetry[pipeline]"' in last)


def test_a_first_run_without_its_data_says_what_to_download(tmp_path):
    """1.2.0.dev1: ``rpp run rockytop_example`` before ``rpp example fetch`` ended with "no processed images"."""
    from rover_photogrammetry.pipeline import Settings, process_site
    (tmp_path / "pds" / "datadrive").mkdir(parents=True)
    s = Settings(pds_dir=tmp_path / "pds", scapes_root=tmp_path / "scapes")
    with pytest.raises(ValueError) as err:
        process_site("rockytop_example", s)
    text = str(err.value)
    assert "no PDS products of rockytop_example" in text and "sols 461-464" in text
    assert "rpp example fetch" in text and "rpp pds fetch --sols" in text
    assert not list((tmp_path / "scapes").rglob("processed"))           # nothing half made
