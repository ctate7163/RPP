"""The Mars 2020 example data set (rover_photogrammetry.example): the explicit file list, the zip in the archive layout, the
manifest, fetch."""
import json
import zipfile

import pytest


def _archive(tmp_path, skip=()):
    from rover_photogrammetry import example as E
    pds, zc = tmp_path / "datadrive", tmp_path / "zcam"
    for n in E.EXAMPLE_FILES:
        if n in skip:
            continue
        if n[0] == "Z":
            p = zc / n
        else:
            p = pds / f"{int(n.split('_')[1]):05d}" / "ids" / "rdr" / ("ncam" if n[0] == "N" else "fcam") / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ODL_VERSION_ID = ODL3\r\n" + b"x" * 64)
    # not in the set: another Hazcam pair of sol 463, a drive image
    (pds / "00463" / "ids" / "rdr" / "fcam").mkdir(parents=True)
    (pds / "00463" / "ids" / "rdr" / "fcam" / "FLF_0463_0708057316_790RAD_N0260630FHAZ00206_0A0295J01.IMG").write_bytes(b"x")
    return pds, zc


def test_the_list():
    from rover_photogrammetry import example as E
    n = E.EXAMPLE_FILES
    assert len(n) == len(set(n)) == 32 + 4 + 8
    assert sum(x[:3] in ("FLF", "FRF") for x in n) == 4 and sum(x[0] == "Z" for x in n) == 8
    assert {x.split("_")[1] for x in n if x[0] == "F"} == {"0461", "0464"}


def test_select_and_build(tmp_path):
    from rover_photogrammetry import example as E
    pds, zc = _archive(tmp_path)
    sel = E.select_files(pds, zc)
    assert not sel["missing"] and len(sel["navcam"]) == 32 and len(sel["hazcam"]) == 4 and len(sel["zcam"]) == 8
    man = E.build_example(pds, zc, tmp_path / "out")
    with zipfile.ZipFile(man["zip"]) as zf:
        names = zf.namelist()
        m2 = json.loads(zf.read("example_manifest.json"))
    assert "datadrive/00461/ids/rdr/fcam/FLF_0461_0707870635_633RAD_N0260630FHAZ02008_0A0085J02.IMG" in names
    assert not any("FHAZ00206" in x for x in names)
    assert m2["counts"] == {"navcam": 32, "hazcam": 4, "zcam": 8}
    url = (tmp_path / "out" / f"{E.EXAMPLE_NAME}.zip").as_uri()
    d = E.fetch_example(tmp_path / "dest", url=url, source="release")
    assert (d / "zcam").is_dir() and (d / "datadrive" / "00464").is_dir()
    with pytest.raises(ValueError):
        E.fetch_example(tmp_path / "dest2", url=url, sha256="0" * 64, source="release")


def test_missing_files_are_named(tmp_path):
    from rover_photogrammetry import example as E
    gone = E.EXAMPLE_FILES[-1]
    pds, zc = _archive(tmp_path, skip=(gone,))
    with pytest.raises(FileNotFoundError, match=gone[:20]):
        E.build_example(pds, zc, tmp_path / "out")


def test_the_example_runs_with_nothing_set(tmp_path, monkeypatch):
    """0.99.5 (Christian: "make that as easy as possible for someone testing out the software for the first time"):
    after ``rpp example fetch``, ``rpp run rockytop_example`` finds ~/rpp_example and writes to ~/rpp_scapes."""
    from rover_photogrammetry import example as E
    monkeypatch.setattr(E.Path, "home", classmethod(lambda cls: tmp_path))
    assert E.example_defaults("rockytop_example", None, None) == {}               # not fetched yet
    (tmp_path / "rpp_example" / "datadrive").mkdir(parents=True)
    d = E.example_defaults("rockytop_example", None, None)
    assert d == {"pds_dir": tmp_path / "rpp_example", "scapes_root": tmp_path / "rpp_scapes"}
    assert E.example_defaults("rockytop_example", "/pds", "/out") == {}           # what is set is kept
    assert E.example_defaults("rockytop_example", "/pds", None) == {"scapes_root": tmp_path / "rpp_scapes"}
    assert E.example_defaults("rockytop", None, None) == {}                       # only the example site
    for k in ("RPP_PDS", "MPPP_PDS", "RPP_SCAPES", "MPPP_SCAPES"):
        monkeypatch.delenv(k, raising=False)
    import argparse
    from rover_photogrammetry import cli
    a = argparse.Namespace(set=[], root=None, pds=None, zcam=True, hazcam=None, settings=None, sites_file=None)
    s = cli._settings(a, "rockytop_example")
    assert s.pds_dir == tmp_path / "rpp_example" and s.scapes_root == tmp_path / "rpp_scapes" and s.include_zcam


def test_example_fetch_that_cannot_download_says_so_in_one_message(tmp_path, capsys, monkeypatch):
    """1.1.5: with the PDS out of reach and no release copy, ``rpp example fetch`` printed an HTTP 404 traceback.  It prints
    what was tried and why each try failed, and exits 1."""
    import urllib.error
    import urllib.request
    from rover_photogrammetry import cli, example as E

    def no_pds(url):
        raise OSError("the PDS is out of reach (test)")

    def no_release(url, timeout=None):
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", no_release)
    with pytest.raises(E.ExampleNotFetched) as err:
        E.fetch_example(tmp_path / "a", source="pds", get=no_pds)
    text = str(err.value)
    assert "the PDS Imaging Node" in text and "out of reach (test)" in text       # the first try and its reason
    assert "the release copy" in text and "404" in text and E.EXAMPLE_URL in text  # the second
    assert not list((tmp_path / "a").glob("*.part"))                               # no half file left
    monkeypatch.setattr(E, "fetch_example", lambda *a, **k: (_ for _ in ()).throw(E.ExampleNotFetched(text)))
    rc = cli.main(["example", "fetch", "--dest", str(tmp_path / "b")])
    out = capsys.readouterr()
    # the command returned its exit code (an exception would have left through cli.main) and printed the message
    assert rc == 1 and "rpp example fetch: the example data could not be downloaded." in out.err
    assert "the PDS Imaging Node" in out.err and "the release copy" in out.err
