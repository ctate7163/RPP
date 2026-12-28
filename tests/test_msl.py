"""0.99.4 (Christian, 16 Nov 2026: "Prepare a test msl block"): the MSL first-block study's names, archive listing and
block choice (rpp_studies.msl.first_block); the products themselves are tested on the PC."""
from __future__ import annotations

import json

import numpy as np


def test_msl_waypoint_table_and_opencv_fit(tmp_path):
    import json
    from rover_photogrammetry.waypoints.table import MISSIONS, load_waypoints, local_en, mission_url
    assert mission_url("msl").endswith("/MSL/Layers/json/MSL_waypoints.json") and "m2020" in MISSIONS
    feats = [{"type": "Feature", "properties": {"sol": s, "site": 6, "drive": 10 * s, "elev_geoid": -4500.0},
              "geometry": {"type": "Point", "coordinates": [137.44 + 1e-4 * s, -4.59]}} for s in (124, 125, 126)]
    p = tmp_path / "MSL_waypoints.json"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    w = load_waypoints(path=p, mission="msl")
    assert w["_rpp_source"]["mission"] == "msl" and w["_rpp_source"]["n_features"] == 3
    rows = local_en(w)
    assert rows[0]["E"] == 0 and abs(rows[1]["E"] - np.radians(1e-4) * 3396190.0 * np.cos(np.radians(-4.59))) < 1e-6
    assert rows[2]["site"] == 6 and rows[2]["drive"] == 1260 and rows[0]["elev"] == -4500.0
    # the OpenCV k1 k2 p1 p2 k3 camera reproduces a CAHVOR (a synthetic Navcam-like one)
    from rover_photogrammetry.calib.labelfit import opencv5_from_cahvore
    from rover_photogrammetry.cmod import CameraModel
    gcm = {"MODEL_TYPE": "CAHVOR", "MODEL_COMPONENT_1": [0.0, 0.0, 0.0], "MODEL_COMPONENT_2": [1.0, 0.0, 0.0],
           "MODEL_COMPONENT_3": [512.0, 0.0, 1225.0], "MODEL_COMPONENT_4": [512.0, -1225.0, 0.0],
           "MODEL_COMPONENT_5": [1.0, 0.0, 0.0], "MODEL_COMPONENT_6": [0.0, -0.002, 0.003]}
    cm = CameraModel.from_label(gcm, 1024, 1024)
    mc, _ = cm.camera_frame()
    p12, rep = opencv5_from_cahvore(mc, 1024, 1024, step=32)
    assert rep["rms_px"] < 0.05 and p12[9:] == [0.0, 0.0, 0.0] and abs(p12[0] - 1225) < 5


def test_pds_fetch_into_the_archive_layout(tmp_path):
    """0.99.5: rover_photogrammetry.pds - the PDS folder of a product, the local layout, a listing, the example set from the PDS."""
    from helpers import fake_product
    from rover_photogrammetry import pds
    from rover_photogrammetry.example import EXAMPLE_FILES, fetch_example
    n = "NLF_0461_0707870987_044RAD_N0260630NCAM03461_0A1195J01.IMG"
    assert pds.camera_of(n) == "ncam" and pds.sol_of(n) == 461 and pds.camera_of("ZL0_0464_0708130229_159RAD_x") == "zcam"
    assert pds.folder_url("ncam", 461) == ("https://planetarydata.jpl.nasa.gov/img/data/mars2020/"
                                           "mars2020_navcam_ops_calibrated/data/sol/00461/ids/rdr/ncam/")
    assert pds.local_folder(tmp_path, "fcam", 464) == tmp_path / "datadrive" / "00464" / "ids" / "rdr" / "fcam"
    assert pds.local_folder(tmp_path, "zcam", 464) == tmp_path / "zcam"
    asked = []

    def get(url):
        asked.append(url)
        if url.endswith("/ncam/"):
            return (f'<a href="../">up</a><a href="{n}">x</a><a href="{n[:-4]}.xml">l</a>'
                    '<a href="NRF_0461_0707870987_044EDR_N0260630NCAM03461_0A1195J01.IMG">e</a>').encode()
        return fake_product(url.rsplit("/", 1)[-1])
    rep = pds.fetch_sols(tmp_path, [461], ["ncam"], get=get)
    assert rep["names"] == [n] and rep["downloaded"] == 2 and (pds.local_folder(tmp_path, "ncam", 461) / n).is_file()
    rep = pds.fetch_sols(tmp_path, [461], ["ncam"], get=get)
    assert rep["kept"] == 2 and rep["downloaded"] == 0                       # nothing twice
    d = fetch_example(tmp_path / "ex", get=get)
    files = sorted(p.name for p in (tmp_path / "ex").rglob("*.IMG"))
    assert len(files) == len(EXAMPLE_FILES) and (d / "zcam" / EXAMPLE_FILES[-1]).is_file()


def test_example_falls_back_to_the_zip_at_the_first_pds_failure(tmp_path, monkeypatch):
    """0.99.5: with the PDS out of reach, the example asks it once (two tries) and takes the release zip at once."""
    import zipfile
    from helpers import fake_product
    from rover_photogrammetry import example as E, pds
    monkeypatch.setattr(pds.time, "sleep", lambda s: None)
    asked = []

    def get(url):
        asked.append(url)
        raise OSError("unreachable")
    zp = tmp_path / "z" / "example.zip"
    zp.parent.mkdir()
    with zipfile.ZipFile(zp, "w") as zf:
        for n in E.EXAMPLE_FILES:
            folder = "zcam" if n[0] == "Z" else f"datadrive/{int(n.split('_')[1]):05d}/ids/rdr/{'ncam' if n[0] == 'N' else 'fcam'}"
            zf.writestr(f"{folder}/{n}", fake_product(n))
    d = E.fetch_example(tmp_path / "ex", url=zp.as_uri(), get=get)
    assert len(asked) == 2 and (d / "datadrive" / "00461" / "ids" / "rdr" / "ncam" / E.EXAMPLE_FILES[0]).is_file()
    assert E.check_set(d) == []
