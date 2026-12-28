"""
RPP - the Rover Photogrammetry Pipeline.

RPP turns Mars rover images from NASA's Planetary Data System (PDS) into aligned, true-scale
structure-from-motion blocks that combine the images of many rover stops.  It reads Mars 2020 Perseverance Navcam,
Hazcam and Mastcam-Z products (Curiosity support is experimental), converts their color, masks the rover hardware
and its shadows, applies versioned in-flight camera models, places each stop from the rover's localization, and
aligns the images with COLMAP feature matching and its own weighted bundle adjustment.  The results open in COLMAP,
Agisoft Metashape and Nerfstudio.

The parts (in the package ``rover_photogrammetry``; the command line is ``rpp``)::

    pipeline    the pipeline as functions: process_site, align, run_site (the ``rpp`` command calls these)
    process     PDS products to 16-bit images with masks, poses and a manifest
    mask        the rover mask model (downloaded from Hugging Face on first use)
    calib       the camera, rig and mast model forms and the released model files (data/cmods)
    sfm         the COLMAP project, matching, bundle adjustment, health report, exports
    ibr         station products: mesh, depth and normal maps, stereo panoramas, 3D station models
    viewer      RPV, the Rover Photogrammetry Viewer (a static web page for those products)

The camera models and the mask model that RPP uses are finished files.  The authors' research, which makes them and tries new
methods, is a repository of its own that is not public (``rpp-studies``; some docstrings name modules of its package ``rpp_studies``).
RPP never imports it (``docs/architecture.md``).

``__version__`` (PEP 440) is the single source of the version; ``VERSION_TAG`` (``v1p0``) is derived from it for
file names and output records.  Until 0.98 the package was called MPPP; the names it wrote into work folders keep
that spelling (:mod:`rover_photogrammetry.ondisk`), so earlier blocks are read as they are.
Until 1.2.0 this package was imported as ``rpp``, the name of another project on PyPI.
"""

__version__ = "1.2.2"

import logging as _logging                                       # noqa: E402
_logging.getLogger(__name__).parent = _logging.getLogger("rpp")  # RPP's loggers are named rpp.*; those named after a module too go there

from . import env as _env                                        # noqa: E402
if _env.get("RPP_CODE_TRACE_DIR"):                               # 1.1.4.dev22: a station step records the code it runs
    try:                                                         # (rover_photogrammetry.code_trace; only when the runner asks;
        from . import code_trace as _code_trace                  # never a reason for the step to fail)
        _code_trace.start()
    except Exception:                                            # noqa: BLE001 - the step runs untraced
        pass


def _tag(version: str) -> str:
    major, minor = version.split(".")[:2]
    return f"v{major}p{minor}"


VERSION_TAG = _tag(__version__)

# Light imports only: torch / timm are imported lazily inside ``rover_photogrammetry.mask``.
from .config import load_config, default_config, save_config_snapshot  # noqa: E402
from .filenames import parse_filename                                   # noqa: E402
from .waypoints import load_waypoints                                   # noqa: E402


# 1.1.3: the image classes load on first use (PEP 562), so that ``import rover_photogrammetry`` - and with it ``rpp cmod build``, which
# reads a label and fits a camera model - does not load OpenCV, colour-demosaicing, tifffile or piexif and runs
# where they are not installed (docs/camera_models_only.md).
_LAZY = {"RPPImage": ("image", "RPPImage"), "process_images": ("process", "process_images")}


def __getattr__(name):
    if name in _LAZY:
        import importlib
        mod, attr = _LAZY[name]
        value = getattr(importlib.import_module(f"{__name__}.{mod}"), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))

__all__ = [
    "__version__", "VERSION_TAG",
    "load_config", "default_config", "save_config_snapshot",
    "parse_filename", "load_waypoints", "RPPImage", "process_images",
]
