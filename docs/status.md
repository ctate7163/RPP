# What is validated and what is experimental

RPP is a validated pipeline with an experimental viewer. This page says which parts you can rely on, how each
was checked, and which parts are still research.

!!! note "Version"
    This page describes RPP 1.2.2 (December 2026). The shipped camera models are the post-freeze-3 set
    (pf3, 2 December 2026); the freeze-3 numbers below are from the six blocks reviewed on 20 November 2026 and have
    not been redone for pf3.

## Validated

These parts have tests, have run on every block of the freeze runs, and have independent checks.

| Part | What it does | How it was checked |
|---|---|---|
| PDS import (`rpp process`) | Reads Mars 2020 Navcam, Hazcam and Mastcam-Z radiance products; writes 16-bit linear images that keep their PDS names | Pixel values are traceable to the PDS radiance; regression fixtures for a Navcam and a Mastcam-Z product |
| Rover masks (`rover_photogrammetry.mask`) | Labels rover hardware, arm and mast, rover shadow, terrain and sky | 797 held-out frames: keep/mask IoU 0.9794 for the default model `rpp_mask_v6` (16 Dec 2026, five classes), 0.9796 for `rpp_mask_v5` before it ([Rover masks](masks.md)) |
| Camera models (`rover_photogrammetry.calib`) | Navcam, and Mastcam-Z at 34 and 110 mm, as functions of temperature, sol, focus and backlash state | Fitted jointly over many blocks, then tested against data the fit did not use: the surveyed rover-deck fiducials, the Mastcam-Z stereo pairs alone, and the azimuth and elevation resolvers ([Camera models and calibration](calibration.md)) |
| Station positions | Each station placed from the rover's localization, in meters, east-north-up | Every block's health report compares its scale and orientation with these priors |
| Alignment (`rpp align`) | COLMAP matching and RPP's weighted bundle adjustment | A health report for every block: reprojection error, registered share, scale and orientation against the priors |
| Exports | COLMAP, Agisoft Metashape, Nerfstudio | Tests of the written cameras, poses and images |

**Freeze 3 so far** (six of twenty blocks, 20 November 2026): every block aligned with a warning-level health report
and none failed. The root-mean-square reprojection error is 0.40 to 0.70 pixels at full resolution, and 95 % or more
of each block's images registered, except at Seitah Overlook (89 %).

The independent checks are kept in the authors' calibration study, in a ledger with one entry per claim of the
camera and rig models, with the test, the value, its standard error and whether it agrees. For example, the shipped Navcam
stereo baseline is 423.73 mm, set so that the surveyed deck targets agree in both eyes (5 December 2026), and a length
surveyed on the rover deck gives 423.66 ± 0.07 mm.

## First models

These parts work and ship with 1.0, but rest on fewer data. Use their results with their stated uncertainty.

| Part | State |
|---|---|
| Mastcam-Z 63 mm | Close to the 34 and 110 mm models; fewer blocks |
| Mastcam-Z 48 and 79 mm | First models, from 6 blocks (677 images) and 5 blocks (322 images) |
| Mastcam-Z 26 mm | First model, from one block and 4 images; its focal length is 4 to 6 % too long. `zcam_free_f_zooms` lets a block refine it |
| Mastcam-Z 100 mm | First model (1.1.3, 9 Dec 2026): 5 blocks, 21 images of this zoom; k2, p1, p2 held at 0; the high/low ratio taken from the Seitah zoom ladder; no sequence spans 300 focus counts, so the focus slope is weakly supported; no uncertainty (its covariance was singular). Residuals 0.30 px rms |
| Front and rear Hazcam | First models of the four eyes and both rigs |
| Alignment-health thresholds | Provisional. A "warn" verdict asks you to look at the report; it does not mean that the block is wrong |

## Experimental

These parts are useful, change quickly, and have not been validated. Their file formats and options may change in a
1.x release.

| Part | State |
|---|---|
| Station products (`rpp mesh`, `depthmaps`, `ods`, `single-sites`) | Terrain mesh, depth and normal maps, stereo panoramas and 3D station models of one rover station |
| RPV, the Rover Photogrammetry Viewer | The stereo panoramas are the most tested view. The 3D terrain modes are newer. The rover drive is a simulation, shown only with `?experimental=1` |
| Color views | "Enhanced color", "enhanced tone" and the decorrelation stretch are display transforms of the 16-bit linear panoramas, not calibrated color |
| Rover model in the station products | One pose (arm stowed); the suspension is not fitted to each station |
| Curiosity (MSL) | Navcam and front Hazcam blocks align (Yellowknife Bay) with code that is not in this repository yet; first camera models ship |

## What RPP does not do

- It does not make calibrated color (I/F) for the engineering cameras; their colors are matched to Mastcam-Z.
- It does not correct for the time of day. Images of one place taken at different times keep their shadows.
- It does not align images of Mars 2020's other cameras. The image step can process one from WATSON, with a warning; SuperCam, PIXL
  and the rest are not supported. Rovers other than Perseverance and Curiosity are not either.
- It does not replace the mission's localization. It starts from it.

## Version policy

From 1.0.0 the command line, the `rover_photogrammetry.pipeline` functions, the camera-model file format and the names RPP writes
into a work folder are stable within the 1.x series, with one exception: 1.2.2 changed the import name from `rpp` to
`rover_photogrammetry`. Experimental parts may change in a minor release; the
[changelog](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md) says when they do.
