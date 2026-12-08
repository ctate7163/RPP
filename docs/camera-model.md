# Just want a camera model?

You do not need the pipeline for this. `rpp cmod build` reads one Mars 2020 product's label and writes RPP's
camera model for that frame as a CAHVOR (Mastcam-Z) or CAHVORE (Navcam, Hazcam) text file. It needs no GPU, no
PyTorch, no COLMAP and no mask model, and it does not read the image.

## Three commands

```
pip install rover-photogrammetry
rpp cmod build ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG
type ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor
```

(`cat` in place of `type` on Linux and macOS.) The base install is numpy, scipy and the Planetary Data Reader. Give
it the PDS radiance product (`.IMG`, which carries its label); several products can be named at once, and
`--out FOLDER` puts the files somewhere else. To try it without installing: `pipx run rover-photogrammetry cmod
build <product>`. There is no reason to clone the repository for this.

## What you get

`<product name>.cahvor`, a text file in PDS label syntax. The comment lines say what the model is; the group is laid
out like the `GEOMETRIC_CAMERA_MODEL` group of the product's own label:

```
/* RPP camera model for ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01 */
/* research product of the Rover Photogrammetry Pipeline (RPP); not a mission product */
/* made 2026-12-08T22:40:20Z by RPP 1.1.3.dev4 (rpp cmod build) */
/* instrument: Mastcam-Z L; sol 464 */
/* model: M2020_ZCAM034_focus_model.json: ZL034 at focus count 1128, backlash state high; from its fx, fy, k1, k2, p1, p2 lines */
/* model files: M2020_ZCAM034_focus_model.json f732cdadf193 */
/* pixels: this product's own, 1648 x 1200, (0, 0) = the center of its first pixel */
/* pose: position (C) and pointing from the label; the rotation is the one that best fits the label model's rays */
/* CAHVOR fit to RPP's model over the frame: rms 0.008 px, max 0.054 px */
/* against the label's own model, after a rotation of 4.41 arcmin: rms 5.10 px, 95 % 7.60 px, max 10.55 px */

GROUP                            = GEOMETRIC_CAMERA_MODEL
  CALIBRATION_SOURCE_ID          = "RPP_1.1.3.dev4_f732cdadf193"
  MODEL_DESC                     = "research product of the Rover Photogrammetry Pipeline (RPP); not a mission product"
  MODEL_TYPE                     = CAHVOR
  MODEL_COMPONENT_ID             = ("C","A","H","V","O","R")
  MODEL_COMPONENT_NAME           = ("CENTER","AXIS","HORIZONTAL","VERTICAL","OPTICAL","RADIAL")
  MODEL_COMPONENT_1              = (0.9322,0.552628,-1.98564)
  MODEL_COMPONENT_2              = (0.25323436976,0.966895005979,-0.0314070276387)
  MODEL_COMPONENT_3              = (-4369.17237422,2048.64399903,-56.7339382478)
  MODEL_COMPONENT_4              = (150.942462707,691.75144675,4728.05205338)
  MODEL_COMPONENT_5              = (0.254023756918,0.966893230515,-0.0242778027382)
  MODEL_COMPONENT_6              = (0,-0.46430750854,0.509861977355)
  REFERENCE_COORD_SYSTEM_INDEX   = (26,630,36)
  REFERENCE_COORD_SYSTEM_NAME    = ROVER_NAV_FRAME
END_GROUP                        = GEOMETRIC_CAMERA_MODEL
END
```

`--json` also writes `<product name>.cahvor.json` with the inputs read from the label (temperature, focus count,
backlash state), the same camera in COLMAP form, both residuals and the model files' fingerprints.

## Loading it

Any PDS3 / ODL reader takes the file. With `pvl` (installed with RPP):

```python
import pvl
g = pvl.load("ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor")["GEOMETRIC_CAMERA_MODEL"]
C, A, H, V, O, R = (g[f"MODEL_COMPONENT_{i}"] for i in range(1, 7))
```

Or as an object that projects points:

```python
from rpp.cmod_build import read_cahvor
cam = read_cahvor("ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor")
pixels = cam.project(points_in_rover_nav_frame)          # (N, 3) meters -> (N, 2) pixels
```

## What the model is, and what it is not

- **The intrinsics are RPP's.** Focal length, principal point and distortion come from RPP's in-flight calibration:
  for a Navcam or Hazcam at the camera temperature and sol in the label, for Mastcam-Z at the label's focus motor
  count and the zoom's backlash state.
- **The pose is the label's.** The camera position (C) is the label's, and the camera is pointed so that its rays
  agree as well as they can with the label's own model. So the file answers "how does RPP's lens model differ from
  the mission's for this frame", and the last comment line gives that difference in pixels. RPP's own mast, rig and
  stereo corrections are not in this file.
- **The pixels are the product's.** Downsampled products and sub-frames get the model for their own pixel grid;
  (0, 0) is the center of the product's first pixel, as in the label.
- **The frame is the label's**, normally the rover navigation frame, with the label's coordinate-system index.
- **The fit residual** says how well a CAHVOR(E) can follow RPP's model (RPP works with COLMAP's FULL_OPENCV and
  THIN_PRISM_FISHEYE forms). For Mastcam-Z it is about 0.01 px. For a Navcam at full resolution it is about 0.35 px
  rms over the whole frame, and up to 5 px in the far corners, where a CAHVORE cannot follow the fisheye model; a
  downsampled product has the same error in its own, larger pixels (a quarter of those numbers at x4). `--json` gives
  the exact COLMAP-form camera for uses that need the corners.
- **`EXTRAPOLATED`** in the comments (and a warning on the console) means the frame is outside what the model was
  fitted on: a sol after the last calibrated one, or a focus count outside the zoom's calibrated range. The model
  is still written.
- **No model, no file.** Where RPP has no model (a Mastcam-Z zoom without one, another instrument) the command says
  so and writes nothing, so a label model is never passed off as RPP's.
- It is a research product, not a mission product, and the comment in every file says so.

Which models these are: `rpp cmods list` names the model files in use and their dates; [Camera models and
calibration](calibration.md) describes how they were made, and [What is validated](status.md) how far to trust each.
