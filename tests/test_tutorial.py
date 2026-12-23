"""1.2.0: the tutorial's commands, the notebook command ``%rpp`` and ``rpp view``.  No network, no heavy packages."""
import json
import re
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
needs_notebooks = pytest.mark.skipif(not NOTEBOOKS.is_dir(), reason="a tree without the notebooks (the sdist)")


def cells(name):
    nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def tutorial_commands():
    return [ln[len("%rpp "):] for c in cells("van_zyl_tutorial.ipynb") for ln in c.splitlines() if ln.startswith("%rpp ")]


@needs_notebooks
def test_the_tutorial_s_commands_parse_and_fit_together():
    """Each command is one the command line accepts, and each reads the folder the one before it wrote."""
    from rpp import cli
    from rpp.notebook import split_line
    from rpp.waypoints.sites import load_site_table, work_folder
    a = [cli.build_parser().parse_args(split_line(c)) for c in tutorial_commands()]
    assert [x.cmd for x in a] == ["doctor", "pds", "run", "single-sites", "view"]
    _, fetch, run, station, view = a
    assert fetch.dest == run.pds and run.root == station.root and station.publish == view.dir
    assert not any("~" in str(v) for x in a for v in vars(x).values())
    site = load_site_table()["sites"]["van_zyl_overlook"]
    assert fetch.sols == site["sols"][0], "the tutorial downloads the sols of the block"
    # the station it makes is in the packaged list, stands in that block, and its frames are in the sols downloaded
    from rpp.ibr import single_sites as SS
    (label,) = station.labels
    st = SS.load_config()["stations"][label]
    assert st["site"] == "van_zyl_overlook"
    sols = {int(f.split("_")[1]) for f in st["frames"]["images"] + st["context"]}
    assert all(fetch.sols[0] <= s <= fetch.sols[1] for s in sols), sols
    text = "\n".join(cells("van_zyl_tutorial.ipynb"))
    assert Path(work_folder(Path("x"), "van_zyl_overlook", False, site["sols"])).name in text       # the health cell's folder


@needs_notebooks
def test_the_tutorial_page_has_the_notebook_s_commands():
    page = (ROOT / "docs" / "tutorial.md").read_text(encoding="utf-8")
    for c in tutorial_commands():
        assert f"\nrpp {c}\n" in page, c


@needs_notebooks
def test_the_step_by_step_notebook_names_a_station_of_the_list():
    """It stopped with a KeyError: the stations were renamed from Sol0052_S003D2046 to Sol0052."""
    from rpp.ibr import single_sites as SS
    text = "\n".join(cells("van_zyl_ods_example.ipynb"))
    label = re.search(r'^LABEL = "([^"]+)"', text, re.M).group(1)
    assert label in SS.load_config()["stations"]


def test_split_line_keeps_windows_paths_and_opens_the_home_folder():
    from rpp.notebook import split_line
    assert split_line(r'run X --root D:\new\blocks --pds "C:\My Data\pds"  # note') == \
        ["run", "X", "--root", r"D:\new\blocks", "--pds", r"C:\My Data\pds"]
    assert split_line("view ~/a") == ["view", str(Path.home()) + "/a"]


def test_a_failed_command_stops_the_notebook(capsys, tmp_path):
    from rpp.notebook import RppCommandFailed, run_line
    run_line("version")
    assert re.search(r"\d+\.\d+\.\d+", capsys.readouterr().out)
    with pytest.raises(RppCommandFailed, match="exit code"):
        run_line(f'single-sites Sol0052 --root "{tmp_path / "blocks"}" --out "{tmp_path / "out"}"')
    assert "Align the block first" in capsys.readouterr().out


def test_view_serves_the_page_and_its_modules(tmp_path):
    from rpp import cli
    from rpp.ibr import web
    from rpp.viewer.server import serve
    assert cli.main(["view", str(tmp_path / "none")]) == 1
    assert web.install_viewer(tmp_path / "v")
    a, b = serve(tmp_path / "v", port=0), None
    try:
        with urllib.request.urlopen(a.url, timeout=20) as r:
            assert r.status == 200 and "text/html" in r.headers["Content-Type"] and b"RPV_VERSION" in r.read()
        with urllib.request.urlopen(a.url + "vendor/three.module.min.js", timeout=20) as r:
            assert "javascript" in r.headers["Content-Type"]
        b = serve(tmp_path / "v", port=a.server_address[1])            # in use: the next free port
        assert b.url != a.url
    finally:
        for s in (a, b):
            if s:
                s.shutdown()
                s.server_close()
