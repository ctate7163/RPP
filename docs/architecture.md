# How the code is organized

RPP is one package in two layers. The core never needs the station products to align a block.

| Layer | Where | What it is | How you get it |
|---|---|---|---|
| **Core** | `src/rover_photogrammetry`, without `ibr/` and `viewer/` | PDS products to an aligned, true-scale block: download, image processing, rover masks (inference), camera models, station placement, matching, bundle adjustment, health report, exports to COLMAP, Metashape and Nerfstudio, `rpp cmod build` | `pip install "rover-photogrammetry[pipeline]"` |
| **Station products** (experimental) | `src/rover_photogrammetry/ibr`, `src/rover_photogrammetry/viewer` | From an aligned block: the dense cloud and mesh around one rover station, depth maps, stereo panoramas, 3D station models, and the viewer page | the same package, with the extra `stations` |

## What RPP uses and does not make

RPP uses finished files. The code that makes them is not in this repository:

| File | Where it is | Made by |
|---|---|---|
| the camera, rig and mast models | `src/rover_photogrammetry/data/cmods/` | the authors' calibration study. [Camera models and calibration](calibration.md) says what the models are and how they were measured |
| the mask model | [Hugging Face](https://huggingface.co/ctate7163/rpp-mask) | the authors' mask training. [Rover masks](masks.md) gives its scores |
| the site definitions and the station list | `src/rover_photogrammetry/data/` | the authors, by hand and from the rover's localization |

You need that code only to fit new camera models or to train a mask model. It is a separate package,
`rpp_studies`, which some docstrings and comments mention. It is not public yet. If you need part of it, say so in the
[issue tracker](https://github.com/ctate7163/RPP/issues).

## Where the core reaches further

`tests/test_layers.py` holds this list: a new import against the rule fails the tests.

| File | Reaches into | Why |
|---|---|---|
| `rover_photogrammetry/cli.py` | station products | forwards their commands (`rpp single-sites`, `rpp ods` ...) when they are called |
| `rover_photogrammetry/notebook.py` | station products | `%rpp view` serves the viewer from the notebook |
| `rover_photogrammetry/sfm/dense.py`, `depth_filter.py`, `fusion_compare.py` | station products | station code that still sits in the alignment folder |
| `rover_photogrammetry/cli.py`, `rover_photogrammetry/pipeline.py` | `rpp_studies` | where that package is installed: its commands, and one calibration option (`deck_in_ba`, off by default) |

## Commands by layer

| Layer | Commands |
|---|---|
| Core | `doctor`, `pds fetch`, `example`, `sites`, `process`, `align`, `run`, `cmods`, `cmod build`, `mask`, `waypoints`, `gui`, `metashape`, `nerfstudio` |
| Station products | `dense`, `mesh`, `depthmaps`, `ods`, `single-sites`, `view`, `fusion-compare`, `hf-check` |
