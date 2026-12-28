import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# 1.1.5.dev24 (14 Dec 2026: 8 of 1614 tests failed on the PC snapshot, all from the machine, none from the code): the
# tests see the package's own models and settings, never the PC's.  rpp_env.bat sets RPP_CMODS (the pf3 models in
# D:\scapes\cmods) and RPP_GPU_PY; they are taken away here, before any rpp module is imported, because some take a
# folder when they are first imported (rover_photogrammetry.sfm.project's NAVCAM_PACKAGE_CONSENSUS_DIR).  %LOCALAPPDATA% (its
# gpu_python.txt) moves to a scratch folder, with RPP_CACHE pinned to the user cache first so the mask models and
# the PDS test products are still found; the conda envs folder's GPU environment is hidden by _no_gpu_env_of_the_pc.
# Only the tests change: the code the stations run is the same, so no station step is keyed again.
from rover_photogrammetry import env as rpp_env  # noqa: E402  (rover_photogrammetry.env imports nothing of rpp's)

for _name in ("RPP_CMODS", "RPP_GPU_PY", "RPP_GPU_PYTHON", "RPP_IMAGENET_WEIGHTS"):
    for _k in rpp_env.names(_name):                     # the RPP_ and the old spelling
        os.environ.pop(_k, None)

from rover_photogrammetry import paths as _rpp_paths  # noqa: E402

if not rpp_env.is_set("RPP_CACHE"):
    os.environ["RPP_CACHE"] = str(_rpp_paths.cache_dir(create=False))
if os.environ.get("LOCALAPPDATA"):
    import atexit as _atexit
    import shutil as _shutil
    import tempfile as _tempfile
    _scratch = _tempfile.mkdtemp(prefix="rpp_tests_localappdata_")
    os.environ["LOCALAPPDATA"] = _scratch
    _atexit.register(_shutil.rmtree, _scratch, True)    # removed when the test run ends
from rover_photogrammetry.paths import checkpoints_dir  # noqa: E402


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """The source distribution has no documentation pages, workflows or environment files; a test that reads one is skipped there."""
    try:
        return (yield)
    except FileNotFoundError as e:
        f = Path(str(e.filename or ""))
        if (ROOT / "mkdocs.yml").is_file() or ROOT not in f.parents or f.relative_to(ROOT).parts[0] in ("src", "tests"):
            raise
        pytest.skip(f"{f.relative_to(ROOT).as_posix()} comes with a clone of the repository")


# 0.91: Rockytop, the waypoint of sols 461-464 (site 26 drive 630) - a Navcam tile of sol 461 and a full 34 mm Mastcam-Z
# frame of ZCAM03381 (sol 464).
# 1.1.5 (23 Dec 2026): the Navcam product is one the PDS has.  The one before it (NLF_0461_0707870987 ..._0A0195J02) was a
# copy from the mission's own server; the PDS never got it (it holds that exposure as ..._0A1195J01, 28 MB), so nobody
# but the PC could have it.  This one is in the example set: rpp example fetch downloads it, too.
# 0.99.37 (Christian, 19 Nov 2026: "Does that include any PDS data? we should remove that now. That data should be
# fetched from the PDS when needed"): the two products are no longer in the repository.  They are looked for in
# RPP_TEST_DATA, tests/data/m20 (a copy put there by hand) and the user cache (<cache>/test_data/m20); with
# RPP_TEST_FETCH=1 they are downloaded from the PDS Imaging Node into the cache first (rover_photogrammetry.pds, 19 MB).  Without them
# the tests that need them are skipped.
NLF_NAME = "NLF_0461_0707875150_237RAD_N0260630NCAM13461_0A0195J01.IMG"
ZL0_NAME = "ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG"


def _good_product(f: Path) -> bool:
    """A label that parses as XML, an image of a plausible size (not an HTML error page)."""
    try:
        if f.suffix.lower() == ".xml":
            import xml.etree.ElementTree as ET
            ET.parse(f)
            return True
        return f.stat().st_size > 100_000 if f.suffix.upper() == ".IMG" else True
    except Exception:                            # noqa: BLE001
        return False


def _test_data_dir() -> Path:
    from rover_photogrammetry.paths import cache_dir
    names = (NLF_NAME, ZL0_NAME)
    cache = cache_dir(create=False) / "test_data" / "m20"
    env = rpp_env.get("RPP_TEST_DATA")
    cands = ([Path(env)] if env else []) + [ROOT / "tests" / "data" / "m20", cache]
    for d in cands:
        if all((d / n).is_file() for n in names):
            return d
    if str(rpp_env.get("RPP_TEST_FETCH") or "").lower() in ("1", "true", "yes"):
        import shutil
        from rover_photogrammetry.pds import fetch_products
        arch = cache.parent / "pds"
        import time
        cache.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):                 # 1.1.0 (1 Dec 2026: one job got an error page for the labels - "not
            try:                                 # valid XML" in 30 tests): a bad download is dropped and fetched again
                rep = fetch_products(names, arch, labels=True)
            except Exception as e:               # noqa: BLE001 - 1.0: an archive that cannot be reached skips those tests
                print(f"conftest: the PDS test products were not fetched ({type(e).__name__}: {e})", file=sys.stderr)
                rep = {}
            bad = [f for f in rep.get("files", []) if not _good_product(Path(f))]
            for f in bad:
                Path(f).unlink(missing_ok=True)
            for f in rep.get("files", []):
                if f not in bad and (Path(f).suffix.upper() == ".IMG" or Path(f).suffix.lower() == ".xml"):
                    shutil.copyfile(f, cache / Path(f).name)
            if all((cache / n).is_file() for n in names) and all((cache / (n[:-4] + ".xml")).is_file() for n in names):
                break
            print(f"conftest: attempt {attempt + 1}: bad or missing {bad or rep.get('failed')}", file=sys.stderr)
            time.sleep(20 * (attempt + 1))
    return cache if all((cache / n).is_file() for n in names) else cands[0]


DATA = _test_data_dir()
NLF = DATA / NLF_NAME
ZL0 = DATA / ZL0_NAME


def zl0_calibration() -> str:
    """"V3" or "V6": the calibration of the Mastcam-Z test product, from its label.  The same file name holds two: the PDS
    Imaging Node serves V3.0 (28 Sep 2022, release 0003), an archive filled later has V6.0 (3 Aug 2024, release 0006;
    another sky flat and bias, about 1 % in radiance).  The tests that hold pixel values hold them for both.  A third
    one is reported as it is, and those tests are skipped and say so."""
    from rover_photogrammetry.labels import label_get, read_pds
    v = str(label_get(read_pds(ZL0)[0], "PRODUCT_VERSION_ID") or "").strip()
    return v.split(".")[0] if v[:1] == "V" else v or "?"


def _find_ckpt():
    """A mask model for the tests: RPP_TEST_CHECKPOINT, the released model if cached, or a local best."""
    env = rpp_env.get("RPP_TEST_CHECKPOINT")
    if env:
        return Path(env)
    try:
        from rover_photogrammetry.mask.hub import default_model_name, model_path
        p = model_path(default_model_name())
        if p.is_file():
            return p
    except Exception:                                                        # noqa: BLE001
        pass
    for n in ("convnext_tiny_s4_seg_best.pt", "convnext_tiny_seg_best.pt"):
        if (checkpoints_dir() / n).is_file():
            return checkpoints_dir() / n
    return checkpoints_dir() / "convnext_tiny_s4_seg_best.pt"


CKPT = _find_ckpt()

# The three selection rules (sky-pointing, saturated, local time) are off for the tests that process the two products
# (SELECTION_OFF: ``cfg_nomask``, ``config_selection_off``), so that a test of the processing does not hang on them; they
# have tests of their own, and the shipped defaults are not changed.
SELECTION_OFF = {"selection": {"max_boresight_elevation_deg": None, "max_saturated_fraction": None, "lmst_window_h": None}}

needs_data = pytest.mark.skipif(not (NLF.is_file() and ZL0.is_file()), reason="example IMGs not present")
needs_ckpt = pytest.mark.skipif(not CKPT.is_file(), reason="mask checkpoint not present")
# the 2025 checkpoint whose decoder activations overflow fp16 (the Sept-2026 failure); v0p11
LEGACY_CKPT = checkpoints_dir() / "convnext_tiny_seg_best.pt"
needs_legacy_ckpt = pytest.mark.skipif(not LEGACY_CKPT.is_file(), reason="2025 mask checkpoint not present")


def synthetic_waypoints():
    """Minimal GeoJSON with the landing frame (site 3) and the site 26 (the test products) and site 33 origins."""
    def feat(sol, site, drive, e, n, z, lon, lat):
        return {"type": "Feature",
                "properties": {"sol": sol, "site": site, "drive": drive, "easting": e, "northing": n,
                               "elev_geoid": z, "lon": lon, "lat": lat},
                "geometry": {"type": "Point", "coordinates": [lon, lat, z]}}
    return {"type": "FeatureCollection", "features": [
        feat(13, 3, 0, 4354494.0, 1093299.0, -2569.9, 77.45089, 18.44463),
        feat(14, 3, 38, 4354497.4, 1093294.0, -2569.9, 77.45095, 18.44455),
        feat(449, 26, 0, 4351987.44, 1094063.3, -2534.78, 77.40630, 18.45751),
        feat(700, 33, 0, 4350000.0, 1096000.0, -2500.0, 77.37100, 18.49020),
        feat(705, 33, 1000, 4349900.0, 1096100.0, -2499.0, 77.36920, 18.49190),
    ]}


@pytest.fixture(scope="session")
def waypoints():
    from rover_photogrammetry.waypoints import load_waypoints, snapshot_path
    return load_waypoints(snapshot_path())                                     # the packaged snapshot


def config_selection_off(over=None):
    """``rover_photogrammetry.load_config`` with the three selection rules off (the test products), plus ``over``."""
    from rover_photogrammetry import load_config
    cfg = {"selection": dict(SELECTION_OFF["selection"])}
    for k, v in (over or {}).items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return load_config(cfg)


@pytest.fixture(scope="session")
def cfg_nomask():
    return config_selection_off({"masking": {"infer_mask": False}})


@pytest.fixture(autouse=True)
def _no_old_rpp_variables(monkeypatch):
    """0.99.0: an MPPP_* variable set on the machine (setx MPPP_SCAPES ...) would stand in for the RPP_* one a test
    leaves unset (rover_photogrammetry.env falls back to it); the tests that check the fallback set it themselves."""
    for k in [k for k in os.environ if k.startswith("MPPP_")]:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def _no_gpu_env_of_the_pc(request, monkeypatch):
    """1.1.5.dev24: the conda envs folder's GPU environment beside the running python is the PC's GPU environment, not a default the
    tests may see (14 Dec: test_settings_defaults).  test_gpu_default checks that lookup itself."""
    if request.module.__name__.endswith("test_gpu_default"):
        return
    try:
        from rover_photogrammetry.sfm import gpu
    except Exception:                                            # noqa: BLE001
        return
    monkeypatch.setattr(gpu, "conda_env_python", lambda name="rpp_gpu": None)


@pytest.fixture(autouse=True)
def _coarse_top_sheet(monkeypatch):
    """1.0.5: the viewer's terrain is sampled on a 10 cm grid in the tests (2.5 cm in use: four million triangles to
    simplify in every test that makes a station's model).  A test of the sheet itself gives its own step."""
    try:
        from rover_photogrammetry.ibr import station_mesh
    except Exception:                                            # noqa: BLE001 - a test without the ibr package's needs
        return
    monkeypatch.setattr(station_mesh, "TOP_STEP_M", 0.1)


@pytest.fixture(autouse=True)
def _no_ktx2_unless_asked(monkeypatch):
    """1.0.9: the KTX2 step (rover_photogrammetry.ibr.ktx2) would find the encoder of the package in tests that finish stations."""
    monkeypatch.setenv("RPP_KTX2", "0")


@pytest.fixture(autouse=True)
def _no_zoom_ladder_unless_asked(monkeypatch):
    """1.1.0: the Mastcam-Z joints would hold the 48, 79 and 100 mm ratios at a Seitah ladder found on the machine
    (D:\\rover_blocks_f3\\camera_analysis\\zoom_ladder_seitah_*); the ladder's own tests set RPP_ZCAM_LADDER."""
    monkeypatch.setenv("RPP_ZCAM_LADDER", "none")
