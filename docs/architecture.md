# How the code is organized

RPP is kept lean on purpose. What someone needs to go from the archive's images to an aligned block and its 3D products is here; what makes,
checks or tries something is not. It is one package in two layers, and the core never needs the station products to align a block.

| Layer | Where | What it is | How you get it |
|---|---|---|---|
| **Core** | `src/rover_photogrammetry`, without `ibr/` and `viewer/` | PDS products to an aligned, true-scale block: download, image processing, rover masks (inference), camera models, station placement, matching, bundle adjustment, health report, exports to COLMAP, Metashape and Nerfstudio, `rpp cmod build` | `pip install "rover-photogrammetry[pipeline]"` |
| **Station products** (experimental) | `src/rover_photogrammetry/ibr`, `src/rover_photogrammetry/viewer` | From an aligned block: the dense cloud and mesh around one rover station, depth maps, stereo panoramas, 3D station models, and the viewer page | the same package, with the extra `stations` |

## RPP and its studies: two repositories

| | RPP (this repository) | `rpp-studies` (the authors', not public) |
|---|---|---|
| For | doing the work, the same way every time | research: on the data set, and on ways to process it |
| Holds | the core, the station products, the viewer page | camera calibration, mask training, the study of reconstruction errors, site maps, Curiosity blocks, trials |
| Changes | when a method has proven itself | every day; a result there may be wrong |
| Uses the other | never | as any user does: an installed RPP |

**A study cannot reach RPP.** RPP does not import the studies, starts no command of theirs, and works the same whether they are installed or
not (`tests/test_layers.py` holds all three). Two places have room for a step that RPP does not have, a survey of the rover's deck in the
adjustment and the map on the viewer's information page. Whoever has such a step adds it with `rover_photogrammetry.extra_steps`; RPP asks
nobody for it.

**How something gets from there to here:**

1. *A finished file,* a camera model or a mask, is copied in with a record of where it comes from. RPP reads it and does not know how it was made.
2. *A method* comes as a small change to RPP with a test and a page, after a trial on real blocks that shows it is better. Until that trial it is off
   by default. The changelog says what it makes again.

Some docstrings and comments name modules of `rpp_studies`, because that is where a number was measured. If you need part of it, say so in the
[issue tracker](https://github.com/ctate7163/RPP/issues).

## What RPP uses and does not make

RPP uses finished files. You need the code that makes them only to fit new camera models or to train a mask model.

The mask model itself is on [Hugging Face](https://huggingface.co/ctate7163/rpp-mask); [Rover masks](masks.md) gives its scores.
[Camera models and calibration](calibration.md) says what the camera models are and how they were measured.

| In `src/rover_photogrammetry/data/` | Layer that reads it | Made by |
|---|---|---|
| `cmods/` (camera, rig and mast models) | core | the authors' calibration study |
| `models.json` (the mask models' addresses and checksums) | core | the authors' mask training |
| `sites.json`, `exclude_images.txt` | core | by hand |
| `M20_waypoints.json` | core | NASA's list of rover stops, a snapshot |
| `M2020_taus_versus_L_s.csv` | core | a table of the dust's optical depth by season |
| `mars2020_mastcam-z_low_backlash_observations.csv`, `mars2020_mastcam-z_focus_from_below.csv` | core | the authors' calibration study, and by hand |
| `single_sites.json`, `station_notes.json` | station products | by hand |
| `skyline_points.json` | station products | by hand |
| `far_land.json` | station products | the authors, from what stations up to 13 km apart see of far crests |
| `terrain_sky_model.json`, `terrain_sky_model.npz`, `terrain_sky_model_v2.npz` | station products | the authors, from labeled panoramas |
| `rover/` (the rover's shape) | station products | the authors, from NASA's 3D model |
| `basisu_st.wasm`, `basisu_st.LICENSE.txt`, `basisu_st.README.txt` | station products | Binomial's texture encoder |
| `meshopt_encoder.wasm`, `meshopt_decoder.wasm`, `meshopt.LICENSE.txt`, `meshopt.README.txt` | station products | meshoptimizer, which packs the viewer's 3D files |

**What a model file may say.** The core has a name for every entry that a camera or rig file may hold (`rover_photogrammetry.calib.forms`:
`CAMERA_ENTRIES`, `RIG_ENTRIES`, and `ZCAM_ENTRIES` with its parts for a Mastcam-Z zoom). An entry it does not know is an error. One that
it knows and an alignment does not apply yet is in `NOT_APPLIED`, and an alignment refuses the file. The mast file has its own list
(`rover_photogrammetry.mast.KNOWN`); the mask model has no such check.

## Where the core reaches further

`tests/test_layers.py` holds this list: a new import against the rule fails the tests.

| File | Reaches into | Why |
|---|---|---|
| `rover_photogrammetry/cli.py` | station products | forwards their commands (`rpp single-sites`, `rpp ods` ...) when they are called |
| `rover_photogrammetry/notebook.py` | station products | `%rpp view` serves the viewer from the notebook |
| `rover_photogrammetry/sfm/dense.py`, `depth_filter.py`, `fusion_compare.py` | station products | station code that still sits in the alignment folder |

## Commands by layer

| Layer | Commands |
|---|---|
| Core | `doctor`, `pds fetch`, `example`, `sites`, `process`, `align`, `run`, `cmods`, `cmod build`, `mask`, `waypoints`, `gui`, `metashape`, `nerfstudio` |
| Station products | `dense`, `mesh`, `depthmaps`, `ods`, `ods-placed`, `single-sites`, `view`, `fusion-compare`, `hf-check` |

Some tools of the station products have no `rpp` command and run as modules: `python -m rover_photogrammetry.ibr.gates` (the checks of a finished
station), `python -m rover_photogrammetry.ibr.review` (stations that wait for a decision), `python -m rover_photogrammetry.ibr.skyline`, `python -m rover_photogrammetry.ibr.compact` (small
copies of the 3D files).
