"""1.1.5: every product is asked for where the PDS keeps it, and a web page is never saved as a product.

Found on 22 Dec 2026 by the first practice run that downloaded the example instead of reading an archive on disk:
the eight Mastcam-Z files of the example were asked for in the wrong collection, the server answered each wrong
address with its welcome page and "200 OK", the pages were saved as ``.IMG`` and ``.xml`` (24,999 bytes each), and
``rpp example fetch`` said "example data in ...".  The earlier tests used a stand-in server that answered any
address with data, so no address was ever tested."""
import pytest

from helpers import FakePDS, PDS_WELCOME, fake_product, real_pds_folder

JPL_Z = "ZL6_0089_0674827608_098RAD_N0040048ZCAM01000_026080J03.IMG"      # a name from the JPL collection's listing
IOF_Z = "ZL0_0464_0708130229_159IOF_N0260630ZCAM03381_0340LMA01.IMG"


def test_the_addresses_are_the_ones_the_pds_serves():
    from rover_photogrammetry import pds
    from rover_photogrammetry.example import EXAMPLE_FILES
    for n in list(EXAMPLE_FILES) + [JPL_Z, IOF_Z, "RLF_0052_0671560000_000RAD_N0032046RHAZ00000_0A0195J01.IMG"]:
        assert pds.product_folder_url(n) == real_pds_folder(n), n
    z = EXAMPLE_FILES[-1]
    assert pds.producer_of(z) == "A" and pds.product_of(z) == "RAD" and pds.producer_of(JPL_Z) == "J"
    assert pds.product_folder_url(z).endswith("/mars2020_mastcamz_sci_calibrated/data/0464/rad/")
    assert pds.folder_url("zcam", 464) == pds.product_folder_url(z)          # what --cameras zcam lists
    assert pds.folder_url("zcam", 464, product="IOF").endswith("/data/0464/iof/")
    assert pds.product_folder_url(JPL_Z).endswith("/mars2020_mastcamz_ops_calibrated/data/sol/00089/ids/rdr/zcam/")


def test_the_example_downloads_whole_from_a_server_that_behaves_like_the_pds(tmp_path):
    from rover_photogrammetry import example as E
    server = FakePDS(E.EXAMPLE_FILES)
    d = E.fetch_example(tmp_path / "ex", get=server.get)
    assert server.welcomed == []                                 # no address that the server does not have
    assert len(server.asked) == 2 * len(E.EXAMPLE_FILES)
    assert E.check_set(d) == [] and E.set_size(d)["products"] == len(E.EXAMPLE_FILES) == 44
    z = d / "zcam" / E.EXAMPLE_FILES[-1]
    assert z.read_bytes() == fake_product(z.name) and z.with_suffix(".xml").read_bytes().startswith(b"<?xml")


def test_a_web_page_is_never_saved_as_a_product(tmp_path):
    from rover_photogrammetry import pds
    from rover_photogrammetry.example import EXAMPLE_FILES
    gone = EXAMPLE_FILES[-1]
    server = FakePDS(EXAMPLE_FILES, without=(gone,))
    rep = pds.fetch_products([EXAMPLE_FILES[0], gone], tmp_path, get=server.get)
    assert rep["downloaded"] == 2 and [n for n, _ in rep["failed"]] == [gone]
    assert "web page" in rep["failed"][0][1] and "NotAProduct" in rep["failed"][0][1]
    assert server.asked.count(real_pds_folder(gone) + gone) == 1               # the same answer every time: asked once
    assert not (tmp_path / "zcam" / gone).exists() and not list(tmp_path.rglob("*.part"))
    for f in tmp_path.rglob("*"):
        assert not (f.is_file() and pds.is_web_page_file(f)), f
    with pytest.raises(pds.NotAProduct):
        pds.check_download("x.IMG", b"")
    with pytest.raises(pds.NotAProduct):
        pds.check_download("x.xml", b"not a label at all")
    pds.check_download("x.IMG", fake_product("x.IMG"))
    pds.check_download("x.xml", fake_product("x.xml"))


def test_web_pages_left_on_disk_by_older_versions_are_downloaded_again(tmp_path, caplog):
    """The state the practice run left, and every user of ``rpp example fetch`` before 1.1.5 has: real Navcam and
    Hazcam files, and sixteen web pages under the Mastcam-Z names."""
    from rover_photogrammetry import example as E, pds
    server = FakePDS(E.EXAMPLE_FILES)
    d = tmp_path / "ex"
    for n in E.EXAMPLE_FILES:
        f = pds.local_folder(d, pds.camera_of(n), pds.sol_of(n)) / n
        f.parent.mkdir(parents=True, exist_ok=True)
        for g in (f, f.with_suffix(".xml")):
            g.write_bytes(PDS_WELCOME if n[0] == "Z" else fake_product(g.name))
    bad = E.check_set(d)
    assert len(bad) == 8 and all("not a PDS product" in b for b in bad)
    rep = pds.fetch_products(E.EXAMPLE_FILES, d, get=server.get)
    assert rep["replaced"] == 16 and rep["downloaded"] == 16 and rep["kept"] == 72 and not rep["failed"]
    assert E.check_set(d) == []
    # and when the product cannot be had, the page under its name goes
    (d / "zcam" / E.EXAMPLE_FILES[-1]).write_bytes(PDS_WELCOME)
    empty = FakePDS([])
    rep = pds.fetch_products([E.EXAMPLE_FILES[-1]], d, get=empty.get)
    assert rep["failed"] and not (d / "zcam" / E.EXAMPLE_FILES[-1]).exists()


def test_example_fetch_fails_aloud_when_the_set_is_not_whole(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request
    from rover_photogrammetry import example as E
    server = FakePDS(E.EXAMPLE_FILES, without=tuple(n for n in E.EXAMPLE_FILES if n[0] == "Z"))

    def no_release(url, timeout=None):
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
    monkeypatch.setattr(urllib.request, "urlopen", no_release)
    with pytest.raises(E.ExampleNotFetched) as err:
        E.fetch_example(tmp_path / "a", get=server.get)
    assert "web page" in str(err.value) and "the release copy" in str(err.value)
    assert not list((tmp_path / "a" / "zcam").glob("*.IMG"))


def test_example_fetch_says_what_it_checked(tmp_path, monkeypatch, capsys):
    from rover_photogrammetry import cli, example as E
    server = FakePDS(E.EXAMPLE_FILES)
    real = E.fetch_example
    monkeypatch.setattr(E, "fetch_example", lambda dest, **k: real(dest, get=server.get))
    assert cli.main(["example", "fetch", "--dest", str(tmp_path / "ex")]) == 0
    out = capsys.readouterr().out
    assert "44 products" in out and "checked to begin with its PDS label" in out and "rpp run rockytop_example --zcam" in out


def test_pds_fetch_zcam_lists_the_instrument_teams_collection(tmp_path):
    from rover_photogrammetry import pds
    from rover_photogrammetry.example import EXAMPLE_FILES
    server = FakePDS(EXAMPLE_FILES)
    rep = pds.fetch_sols(tmp_path, [464], ["zcam"], match="ZCAM03381", get=server.get)
    assert len(rep["names"]) == 8 and rep["downloaded"] == 16 and not rep["failed"] and server.welcomed == []
    rep = pds.fetch_sols(tmp_path, [463], ["zcam"], list_only=True, get=server.get)     # a sol the server has nothing of
    assert rep["names"] == []


def test_a_zip_of_web_pages_is_not_built(tmp_path):
    from rover_photogrammetry import example as E, pds
    d = tmp_path / "ex"
    for n in E.EXAMPLE_FILES:
        f = pds.local_folder(d, pds.camera_of(n), pds.sol_of(n)) / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(PDS_WELCOME if n[0] == "Z" else fake_product(n))
    with pytest.raises(ValueError, match="not PDS products"):
        E.build_example(d / "datadrive", d / "zcam", tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.zip")) if (tmp_path / "out").exists() else True


def test_reading_a_web_page_saved_as_a_product_says_what_it_is(tmp_path):
    pytest.importorskip("pdr")
    from rover_photogrammetry.labels import holds_web_page, read_pds
    f = tmp_path / "ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG"
    f.write_bytes(PDS_WELCOME)
    f.with_suffix(".xml").write_bytes(PDS_WELCOME)
    assert holds_web_page(f)
    with pytest.raises(ValueError, match="holds a web page"):
        read_pds(f, load_image=False)


def test_the_test_workflow_stops_when_the_two_products_are_missing():
    """Without this step a failed download skips about 50 tests on GitHub and the run stays green."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    guard, run = text.find("ok = c.NLF.is_file() and c.ZL0.is_file()"), text.find("Unit and pipeline tests")
    assert 0 < guard < run and "sys.exit(0 if ok else 1)" in text
