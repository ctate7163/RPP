# How the code is organized

The repository holds three layers. Each one may use the layers above it in this table, never the ones below.

| Layer | Where | What it is | How you get it |
|---|---|---|---|
| **Core** | `src/rpp`, without `ibr/` and `viewer/` | PDS products to an aligned, true-scale block: download, image processing, rover masks (inference), camera models, station placement, matching, bundle adjustment, health report, exports to COLMAP, Metashape and Nerfstudio, `rpp cmod build` | `pip install "rover-photogrammetry[pipeline]"` |
| **Station products** (experimental) | `src/rpp/ibr`, `src/rpp/viewer` | From an aligned block: the dense cloud and mesh around one rover station, depth maps, stereo panoramas, 3D station models, and the viewer page | the same package, with the extra `stations` |
| **Studies** | `src/rpp_studies` | Research that uses the two layers above and makes what the core ships: camera calibration (the freeze runs), mask training, reconstruction error, Curiosity, site maps, the paper's figures | a clone of the repository (`pip install -e ".[all]"`); **not in the PyPI package** |

Two more folders belong to the studies: `scripts/dev` (one-off development scripts) and `notebooks/studies`.

## What the core ships, and who makes it

The core uses released files and never makes them:

- the camera, rig and mast models in `src/rpp/data/cmods/` come from the calibration study (`rpp_studies.calibration`);
- the mask model on Hugging Face comes from the mask-training study (`rpp_studies.mask_training`);
- the site definitions and the station list are data files in `src/rpp/data/`.

So you can run the pipeline without the studies, and you need the studies only to fit new camera models or to train
a mask model.

## Where a layer reaches the other way

Seven files, each for a stated reason. `tests/test_layers.py` holds the list: a new import against the rule fails the
tests.

| File | Reaches into | Why |
|---|---|---|
| `rpp/cli.py` | station products, studies | forwards their commands (`rpp single-sites`, `rpp calib` ...) when they are called; without the studies it says that the command needs a clone |
| `rpp/notebook.py` | station products | `%rpp view` serves the viewer from the notebook |
| `rpp/pipeline.py` | studies | one calibration option (`deck_in_ba`), off by default |
| `rpp/sfm/dense.py`, `depth_filter.py`, `fusion_compare.py` | station products | station code that still sits in the alignment folder |

## Commands by layer

| Layer | Commands |
|---|---|
| Core | `doctor`, `pds fetch`, `example`, `sites`, `process`, `align`, `run`, `cmods`, `cmod build`, `mask`, `waypoints`, `gui`, `metashape`, `nerfstudio` |
| Station products | `dense`, `mesh`, `depthmaps`, `ods`, `single-sites`, `view`, `fusion-compare`, `hf-check` |
| Studies | `calib`, `zcam-states`, `maps` |

## Planned

The station products and the studies will move to repositories of their own, so that the core can be read and
reviewed alone. The layers and the rule above stay the same; only the addresses change.
