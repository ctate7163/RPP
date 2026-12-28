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

(`cat` in place of `type` on Linux and macOS.) Give
it the PDS radiance product (`.IMG`, which carries its label); several products can be named at once, and
`--out FOLDER` puts the files somewhere else. There is no reason to clone the repository for this.

`rpp cmod` needs RPP 1.1.5 or later (`rpp --version`); `pip install --upgrade rover-photogrammetry` updates an older
install.

## The smallest install

The install above also brings the packages RPP reads and writes images with (OpenCV, colour-demosaicing, tifffile,
piexif): about 570 MB in all. `rpp cmod build` uses none of them. From 1.1.3 it runs with numpy, scipy and the
Planetary Data Reader alone, about 280 MB:

```
pip install numpy scipy pdr pvl
pip install --no-deps rover-photogrammetry
rpp cmod build ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG
```

In that environment the camera-model commands work and anything that opens an image stops with
`No module named 'cv2'`; the install without `--no-deps` then adds the rest. (Sizes: a clean Linux environment,
Python 3.13, measured on 22 December 2026.)

## What you get

`<product name>.cahvor`, a text file. The comment lines say what the model is. The model follows twice with the same
numbers: first as JPL's camera-model library (`cmod`) writes and reads it, then laid out like the
`GEOMETRIC_CAMERA_MODEL` group of the product's own label. This one is a Navcam frame
(`rpp cmod build NLF_0464_0708136209_896RAD_N0260694NCAM00301_0A0295J01.IMG`):

```
/* RPP camera model for NLF_0464_0708136209_896RAD_N0260694NCAM00301_0A0295J01 */
/* research product of the Rover Photogrammetry Pipeline (RPP); not a mission product */
/* made 2026-12-28T05:17:57Z by RPP 1.2.2 (rpp cmod build) */
/* instrument: Navcam L; sol 464 */
/* model: M2020_NL_fisheye_tangential.json at -15.7796 degC, sol 464 (focal scale 1.000156 from -20 degC) */
/* model: pose: M2020_mast.json: deck joint PF3 (191 stations, sols [15.0, 2022.0]) */
/* model files: M2020_NL_fisheye_tangential.json 0c9dfd854c03, M2020_mast.json a8efa0acb60f */
/* pixels: this product's own, 1280 x 960, (0, 0) is the center of its first pixel; downsampled x4 */
/* pose: RPP's own: mast resolver angles az 181.7646 deg, el 60.8624 deg */
/* CAHVORE of type 3 fit to RPP's model over the frame: rms 0.029 px, max 0.358 px */
/* lens model against the label's own, after the best rotation: rms 0.56 px, 95 % 0.79 px, max 2.36 px */
/* pose against the label's: pointing 6.74 arcmin (1.5 px at the frame center), center (-0.693,-0.14,1.19) mm */
/* the model stands here twice: for JPL's cmod library and mrcal, and as a PDS label group */

/*
Model = CAHVORE3,0.557536201628 = general

Dimensions = 1280 960

C =      0.946940453702      0.346514987712      -1.90263674478
A =      0.860364628461    0.00941404780013      0.509592073916
H =       549.159731823       745.091418963       329.366272262
V =       41.1633063949       1.04344361717       883.372279295
O =      0.859970224309     0.0105418851831       0.51023532018
R =                 0.0    -0.0578014839507   -0.00305024926609
E =                 0.0                 0.0                 0.0

S =
 0 0 0 ...                                        (21 rows of zeros: RPP gives no covariance)

Hs    = 739.03855096
Hc    = 647.334376629
Vs    = 739.086939651
Vc    = 485.584787686
Theta = -1.57079632679 (-90.000000 deg)

S internal =
 0 0 0 0 0                                        (5 rows)
*/

GROUP                            = GEOMETRIC_CAMERA_MODEL
  CALIBRATION_SOURCE_ID          = "RPP_1.2.2_0c9dfd854c03_a8efa0acb60f"
  MODEL_DESC                     = "research product of the Rover Photogrammetry Pipeline (RPP); not a mission product"
  MODEL_TYPE                     = CAHVORE
  MODEL_COMPONENT_ID             = ("C","A","H","V","O","R","E","T","P")
  MODEL_COMPONENT_NAME           = ("CENTER","AXIS","HORIZONTAL","VERTICAL","OPTICAL","RADIAL","ENTRANCE","MTYPE","MPARM")
  MODEL_COMPONENT_1              = (0.946940453702,0.346514987712,-1.90263674478)
  MODEL_COMPONENT_2              = (0.860364628461,0.00941404780013,0.509592073916)
  MODEL_COMPONENT_3              = (549.159731823,745.091418963,329.366272262)
  MODEL_COMPONENT_4              = (41.1633063949,1.04344361717,883.372279295)
  MODEL_COMPONENT_5              = (0.859970224309,0.0105418851831,0.51023532018)
  MODEL_COMPONENT_6              = (0,-0.0578014839507,-0.00305024926609)
  MODEL_COMPONENT_7              = (0,0,0)
  MODEL_COMPONENT_8              = 3
  MODEL_COMPONENT_9              = 0.557536201628
  REFERENCE_COORD_SYSTEM_INDEX   = (26,694,6)
  REFERENCE_COORD_SYSTEM_NAME    = ROVER_NAV_FRAME
END_GROUP                        = GEOMETRIC_CAMERA_MODEL
END
```

`--json` also writes `<product name>.cahvor.json` with the inputs read from the label (temperature, focus count,
backlash state, mast angles), the same camera in COLMAP form, the residuals, the pose's difference from the label's
and the model files' fingerprints. Where the COLMAP form has an `entrance_pupil_m`, its parameters belong to it (below).

## Loading it

As an object that projects points:

```python
from rover_photogrammetry.cmod_build import read_cahvor
cam = read_cahvor("ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor")
pixels = cam.project(points_in_rover_nav_frame)          # (N, 3) meters -> (N, 2) pixels
```

`read_cahvor` also takes the `.cahvor` files of JPL's library and of mrcal, and RPP's own from before 1.2.2.

With [mrcal](https://mrcal.secretsauce.net), JPL's open camera-calibration toolkit (Linux and macOS):

```python
import mrcal
model = mrcal.cameramodel("ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor")
```

JPL's `cmod_read`, in the open [VICAR](https://github.com/NASA-AMMOS/VICAR) source, takes the file as it is. Files that
RPP wrote before 1.2.2 hold the PDS group alone: neither mrcal nor `cmod_read` opens those.

With any PDS3 / ODL reader, for example `pvl` (installed with RPP):

```python
import pvl
g = pvl.load("ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor")["GEOMETRIC_CAMERA_MODEL"]
C, A, H, V, O, R = (g[f"MODEL_COMPONENT_{i}"] for i in range(1, 7))
```

## What the model is, and what it is not

- **The intrinsics are RPP's.** Focal length, principal point and distortion come from RPP's in-flight calibration:
  for a Navcam or Hazcam at the camera temperature and sol in the label, for Mastcam-Z at the label's focus motor
  count and the zoom's backlash state. Two Mastcam-Z frames of one zoom and focus can differ: a sequence that the calibration
  measured gets its own focal length (they scatter by up to 0.19 %, 1 sigma, about the zoom's line) and the backlash state it was measured
  in, and the right eye before sol 150 its own principal point. The `model:` line says which of these the frame got.
- **The pose is RPP's too, where RPP has one.** A Navcam is placed through RPP's model of the mast (`M2020_mast.json`,
  next to the camera models) at the azimuth and elevation resolver angles in the label and the Navcam temperature;
  the right Navcam follows from the left through RPP's stereo rig at that sol, at the mean of the two cameras' temperatures and,
  where the rig file has Sun terms, at the Sun's height, hour and direction in the label (up to 15 mdeg of roll). A Hazcam sits at its
  fitted mount on the rover body. The comment lines say how far this pose is from the label's (for a Navcam,
  typically 5 to 9 arcminutes).
- **Mastcam-Z is still pointed as its label says.** RPP's mounts of the Mastcam-Z cameras on the mast head are not
  in the mast file yet, so a Mastcam-Z frame gets RPP's lens model with the label's position and pointing, and its
  `pose:` line says so. `--pose label` gives that form for any camera.
- **Latest promoted set.** The package ships the camera, rig and mast parameters RPP itself uses; `rpp cmods list`
  names them, and each `.cahvor` file names the files it came from with their fingerprints.
- **The pixels are the product's.** Downsampled products and sub-frames get the model for their own pixel grid;
  (0, 0) is the center of the product's first pixel, as in the label.
- **The frame is the rover navigation frame**, with the label's coordinate-system index (site, drive and the other
  motion counters), so the model sits in the same frame as the label's own.
- **A Navcam's CAHVORE is of the general type** (`CAHVORE3`, since 1.2.2): its linearity, about 0.558, is fitted like the other
  numbers. The labels use the fish-eye type (`CAHVORE2`), which cannot follow RPP's lens into the corners. The Hazcams keep the
  fish-eye type; the general one gains nothing there. JPL's library, mrcal and `read_cahvor` read both.
- **The fit residual** says how well a CAHVOR(E) can follow RPP's model (RPP works with COLMAP's FULL_OPENCV and
  THIN_PRISM_FISHEYE forms). For Mastcam-Z it is about 0.01 px. For a Navcam at full resolution it is about 0.12 px
  rms over the whole frame and up to 1.5 px in the far corners (0.36 and 4.8 with the labels' type); for a Hazcam 0.04 to 0.2 px
  rms and up to 0.9. A downsampled product has the same error in its own, larger pixels (a quarter of those numbers at x4).
  `--json` gives the exact COLMAP-form camera for uses that need the corners.
- **The entrance pupil, where the camera files have one.** The point that a wide lens looks from moves forward for rays away from its
  axis. A camera file says so in `entrance_pupil`, and the CAHVORE carries it as its E; it matters below about 10 m. A CAHVOR has no
  place for it, and COLMAP's, Metashape's and OpenCV's cameras have none either: a camera fitted with a pupil is worse in them than one
  fitted without. The files that RPP ships now have none.
- **`EXTRAPOLATED`** in the comments (and a warning on the console) means the frame is outside what the model was
  fitted on (a sol after the last calibrated one, a focus count outside the zoom's calibrated range, a night image), or that something
  is left out: the label lacks a value the model needs, a CAHVOR was asked of a camera with a pupil, or the mast file was fitted with
  other camera files. The model is still written.
- **No model, no file.** Where RPP has no model (a Mastcam-Z zoom without one, another instrument) the command says
  so and writes nothing, so a label model is never passed off as RPP's.
- It is a research product, not a mission product, and the comment in every file says so.

Which models these are: `rpp cmods list` names the model files in use and their dates; [Camera models and
calibration](calibration.md) describes how they were made, and [What is validated](status.md) how far to trust each.
