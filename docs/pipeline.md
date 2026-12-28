# Pipeline

The pipeline is `rover_photogrammetry.pipeline`; the `rpp` command (`process`, `align`, `run`) calls it. Every setting of a run is
a field of [`Settings`](api.md#rover_photogrammetry.pipeline.Settings), whose defaults are the production values. Settings come
from, later ones winning: the site's `settings` in the site definitions (`rover_photogrammetry/data/sites.json`),
`<WORK>/mppp_settings.json`, a `--settings` file, and `--set NAME=VALUE` overrides.

A site's WORK folder is `<RPP_SCAPES>/mars2020_sol_<first sol>_<site>[_zcam]`. It holds `processed/` (images,
masks, manifest) and one COLMAP project per variant (`colmap/`, `colmap_<variant>/`).

```text
process_site  ->  select products  ->  process images (radiometry, masks, cameras, pose priors)
align         ->  manifest -> project -> features -> database -> match -> reconstruct -> health -> export
run_site      =   process_site, then align
```

`rpp align --stop-after STEP` (or `align(..., stop_after=STEP)`) stops after one of these steps.

## 1. Select the PDS products

`select_products` finds, under `RPP_PDS`, the Navcam RAD products (`NLF`, `NRF`) of the site's sol ranges and, with
Mastcam-Z, the `ZL0` / `ZR0` products of each of the site's zooms (34 mm unless the site lists others). By default it
also adds every waypoint station within 10 m of a station of the sol range, from any sol
(`add_nearby_waypoints`). One product is kept per exposure (the largest), Navcam tiles and sub-frames covering less
than a third of the detector are dropped, and only `NCAM` sequences are kept (plus `ZCAM` with Mastcam-Z). The
mission waypoint table is downloaded and cached for a day; without a connection the packaged snapshot is used.

The front (`FLF` / `FRF`, `FHAZ` sequences) and rear (`RLF` / `RRF`, `RHAZ` sequences) Hazcam products of the
same stations are added under the same one-product-per-exposure and one-third-of-the-frame rules (`hazcams`, by
default both since 0.93.1; `--hazcam front|rear|both|none`, or `--set HAZCAMS=F`). The results go to `colmap/` like
any block; `--variant` keeps them apart (the Hazcam-only alignments use `colmap_hazcam/`). A run with `--hazcam none` leaves
out any Hazcam images in `processed/`, and its run key leaves out the Hazcam settings.

## 2. Process the images

`process_site` writes `<WORK>/processed/`. For each product:

- **Rules before image work**: Navcam frames pointing more than 20° above the horizon, images outside 06:00-18:00
  local mean solar time, images with more than 20 % saturated valid pixels, Navcam exposures longer than 40 ms, and
  frames whose center is bluer than the edge by more than a B/R ratio of 1.2 are not processed.
- **Radiometry**: radiance from the label scaling, normalized to an overhead Sun at a reference optical depth;
  written as 16-bit linear PNG (and 8-bit previews). The PDS file name is kept.
- **Masks**: the terrain mask from the released ConvNeXt mask model named by `config["masking"]["checkpoint"]`
  (`rpp_mask_v6` since 1.1.3; see [Masks](masks.md) for the models and which runs used which), stored in the PNG
  alpha channel. The alignment keeps terrain and the ground in the rover's shadow, and leaves out the rover, its arm and mast,
  and the sky (`masking.keep_classes`).
- **Cameras**: the models of `rover_photogrammetry.calib` (Navcam, Hazcam, every Mastcam-Z zoom with a model) or the label CAHVOR start models;
  every image is padded to the full detector frame so that one camera serves all sub-frames of an eye.
- **Pose priors**: the label pose (CAHV) placed in East-North-Up meters of the landing-site frame through the
  waypoint table.

Outputs: `images_png16/`, `references.txt` for Metashape, `colmap/sparse_prior/` (cameras, poses, rig),
`mppp_manifest_<version>.json` and `mppp_config_<version>.json`. Images already processed with the same
configuration are reused. Details: [Methods](methods.md), sections 1-7.

## 3. Project, features and matching

`build_project` creates the COLMAP project: one camera per Navcam eye, one per Mastcam-Z eye, sequence and focus bin (30 focus
counts by default), and stereo rigs (Navcam left is the rig reference).

`extract_and_match` extracts SIFT features at native resolution (up to 65,536 for a Navcam image, 16,384 at 63 and 79 mm, 8,192 at
110 mm, 32,768 for the others: `max_num_features`) and matches them, at most 32,768 of an image:

| `match_mode` | matcher |
|---|---|
| `exhaustive` (default) | COLMAP's SIFT matcher over all image pairs (ratio test 0.9, cross check), in blocks of 100 images |
| `prior_pairs` | the same matcher over the pairs that the prior poses predict to overlap (`prior_overlap_pairs`) |
| `lightglue` | SIFT features matched by LightGlue (kornia); optional, best on a GPU |
| `sift+lightglue` | both: LightGlue's verified inliers added to SIFT's (0.94.4; opt-in) |

Above `max_exhaustive_images` (300) images, `exhaustive` matches the prior-overlap pairs instead: exhaustive
matching grows as n²/2 pairs (3.7 million at 2713 images). A pair is kept when at least 5 % of either image's
ground footprint (its valid pixels on a 32 × 24 grid, cast onto flat ground 1.95 m below the camera, at most 40 m
out) falls inside the other image, so a narrow zoom inside a wide Navcam frame counts as nearly 100 %; stereo
partners are always kept. The pairs only choose which images are compared: the matcher still compares all of the
features of both images. Geometric verification runs in full-resolution pixels
(6 px threshold). Features and matches are reused while the images and matching settings are unchanged.

**A block that comes out in pieces can be tied together** (`connect_pieces=true`; off by default, experimental). The list above ends at 60 m
between the cameras, so a stop farther than that from all others is never compared with them, and only its waypoint and its
label attitude hold it. When the adjusted block has stations that share fewer than 50 tie points with the rest,
`rover_photogrammetry.sfm.connect` compares each stop of such a piece with those around it that can share the most features with it, up to four
within 60 m and four beyond. It takes image pairs that look the same way, and between far stops only the features beyond 10 m,
because the ground at the wheels holds most features and no match. A piece is rigid, so
all its matches must agree on one turn and one shift; their number is held against what chance gives. The matches that agree
go into the database, and the block is adjusted once more. `connect.json` says what was tied and what stays loose, and the
health report warns of every loose station. The ties are kept in `ties.npz`, so a later run starts with them. Land
a kilometer away fixes how a piece is turned; its place stays known about as well as its waypoint. One trial has measured
how well a tied piece stands: two stops that had been cut off a whole block stood 0.39 degrees and 3.3 m from where the whole block has them,
and 0.15 degrees and 2.6 m after the step. That is better, and short of the 0.05 degrees that the trial asked for, so the step is off unless you ask for it.
Switched on for a finished block, it aligns that block again, with its features and matches.

COLMAP's matcher runs in a child process: the CUDA environment named by `RPP_GPU_PYTHON` when set, otherwise the
current Python on the CPU.

Before any of this, the images of the shipped exclusion list `src/rover_photogrammetry/data/exclude_images.txt` are left out
(Mastcam-Z movies, ZCAM01* sequences, a few Navcam stereo pairs that do not work for photogrammetry);
`EXCLUDE_LIST=false` keeps them. A WORK folder's own `exclude_images.txt` and the site's `EXCLUDE` setting add to it.

## 4. Staged bundle adjustment

`reconstruct_project` triangulates the verified matches from the rover poses and runs a weighted bundle adjustment
built on COLMAP's cost functions with pyceres:

- every observation has a standard deviation of 0.5 px in its own native pixels; Cauchy loss;
- each frame has a waypoint position prior (1 m per axis) and a weak attitude prior (2° per axis);
- the stereo baseline is held, which with the position priors fixes the scale;
- rounds of (triangulate, adjust, drop observations above a residual limit) follow `schedule`; frames that do not
  align with the majority are excluded and the block is adjusted again.

With `staged` (default), the adjustment runs in two stages:

1. **Navcam**: the Navcam block alone. Cameras are held in round 1 and refined from round 2, with the intrinsics held
   where the network is weak (`navcam_intrinsics="auto"`). At the end of stage 1 the Navcam cameras are fitted per
   camera-temperature bin.
2. **Mastcam-Z**: the Mastcam-Z frames join with the Navcam cameras and rig held. The Mastcam-Z focus-bin cameras are
   put on lines in focus count per eye, the Mastcam-Z rig rotation is refined, and pose-guided matching adds tie
   points between images whose poses are known. The Hazcam frames (0.93) join here too: their cameras (each eye
   from the median of its images' label CAHVORE fits) are held in the first round and then refine fx, fy, k1, k2
   (`hazcam_intrinsics`; an eye with fewer than 500 tie-point observations stays at its start); their position
   priors follow their station's Navcam solution to 0.1 m (the cameras are fixed to the rover body); their stereo
   rig rotations are refined (`hazcam_rig_refine = "rotation"`, 0.93.1; a pair whose eyes are both held as weak stays
   at its CAHV rig; or "hold"). The
   log reports, per round, the Hazcam frames with tie points and the Navcam-Hazcam tie points
   (`settings["reconstruction"]["hazcam"]`).

The Navcam-only stage is exported as well (`error_input_navcam/`).

## 5. Health checks

`health` evaluates the refined block in groups: registration, tie points (track lengths, cross-station fraction,
tied station blocks), reprojection (residuals per camera, left/right balance, growth toward the image edge, corner
coverage), camera-model changes, the stereo rig, and pose shifts against the priors. Each value has a warn and a fail
threshold; the verdict is the worst status. The thresholds are provisional. A `fail` verdict means the alignment
should be fixed before any error analysis. The report is written to `<project>/health/` (`health.json`,
`health.md`, `health.png`); with Mastcam-Z focus bins, the focus-breathing figure is added.

## 6. Exports

`export_for_error` writes `<project>/error_input/`:

| file | content |
|---|---|
| `native/` | COLMAP text model in each image's native pixels |
| `stations.csv` | image to station (site/drive), sol, SCLK, LMST, solar elevation, instrument, scale |
| `poses.csv` | prior versus refined camera center (ENU, m) and attitude difference (deg) |
| `residuals.npz` | per-observation residuals in native pixels |
| `summary.json` | cameras and rig before and after, track statistics, epsilon estimates |
| `camera_shifts.png` | the camera-shift figure |

Dense reconstruction, the Metashape project and the Nerfstudio export are described in
[Downstream exports](exports.md).

`run_done.json` records the run key: a hash of the settings, the camera models in use and the alignment rules. A
WORK folder whose `run_done.json` has the same key is skipped by the batch scripts; promoting a camera model changes
the key and realigns every block.

## Many sites

`rpp run SITE` skips a block that is finished with the same settings and models, so a loop over the names of
`rpp sites list` makes what is missing and can be started again at any time.
