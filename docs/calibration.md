# Camera models and calibration

`rover_photogrammetry.calib` defines one frozen model form per camera family and ships the promoted models in
`src/rover_photogrammetry/data/cmods/`. `rpp cmods list` prints the models in use; `RPP_CMODS` points at another folder, whose
missing files fall back to the package copies.

To use a changed set of models without touching the installed package: `rpp cmods init DIR` copies the package's set into a
folder, `RPP_CMODS` points at it, `rpp cmods status` compares the two.

## Model forms

**Navcam** (eyes NL, NR). COLMAP `THIN_PRISM_FISHEYE` at the full 5120 x 3840 frame, with sx1 = sy1 = 0 held. The
focal lengths and k1 are linear in the camera temperature about T0 = -20 degC; the principal point does not change with
temperature. fx, fy, cx, cy carry offsets for the images before sol 380. NL is the rig reference. The stereo rig
(NR from NL) turns linearly in sol, with a hinge at sol 250 in pitch and yaw, and linearly in the camera temperature: in the
shipped file the yaw by -1.04 mdeg per degC, pitch and roll by less than 0.1. (This is the form `rig_T`, since 0.99.11. In
the older `pp_T` the principal points followed the temperature and the rig did not.)

**Hazcam** (front FL, FR and rear RL, RR). The same form as the Navcam: fx, fy and k1 linear in temperature, an
early-mission offset on fx, fy and a rig rotation drifting linearly with sol. The shipped models of
the four eyes and both rigs come from one joint adjustment of 15 blocks (2 Dec 2026); they are still first models, and no
offset or drift is in them. Without a model each image
starts from the `THIN_PRISM_FISHEYE` fitted by least squares to its own label CAHVORE over the whole frame
(`rover_photogrammetry.calib.labelfit`, 0.93), in the label model's own camera frame so the pose prior is unchanged. The front
Hazcams are central (E about 1e-7 m): 0.13-0.19 px rms. The rear Hazcams carry entrance-pupil terms of 3-9 mm; a
central camera cannot follow them, so the fit uses points at 2, 5 and 20 m and is good to 2-4 px rms (full-frame
pixels; the rear products are usually quarter resolution, so 0.5-1 px in the image). In a block each eye starts from
the median of its images' fits and refines fx, fy, k1, k2 (`hazcam_intrinsics = "radial"`; "focal", "all",
"hold"); the rig rotation of each pair is refined (`hazcam_rig_refine = "rotation"`, 0.93.1; a pair whose eyes are
both weak stays at the CAHV rig; or "hold"). The front
baseline is 0.25 m, the rear 0.93 m. The generic start model of 0.92 (f = 2130 px, k1 = -0.25, k2 = +0.08) was
330 px rms from the flight calibration and is replaced (f = 2148 px, k1 = +0.0145, k2 = -0.0083; used only
without a label model).

**Mastcam-Z** (zooms 26, 34, 48, 63, 79, 100, 110 mm). One calibration per zoom, `FULL_OPENCV` at 1648 x 1200, a function of
the focus count and the focus-motor backlash state only: fx and fy are lines in focus count per eye and state, k1
and k2 are constant per eye, and there is no temperature term. A model ships for every one of these zooms; how far to trust
each is on [What is validated](status.md). A zoom without a model starts from the label CAHVOR of each image.

The two backlash states are "backlash" (the default, about 0.95 % above the label focal length) and "regular" (low
backlash, near the label; the images on the low-backlash list and those a block's focal fits find). The regular
state scales the focal length only: its fx and fy are the backlash lines divided by one ratio per eye (checked to lie
in 1.004–1.016), and it has its own principal point. **110 mm has no state** ("single"): the low-backlash lists never
apply to it, no regular ratio is derived or checked for it, and its model has the one set of lines. Its frames tie
to the other zooms through the block's points without a state of their own, so they anchor the other zooms'
per-state corrections.

## What a model file may hold

The alignment has a name for every entry of a camera or rig file (`rover_photogrammetry.calib.forms`). It stops at an entry that it does not know, and at
one that it knows and does not apply, instead of aligning with other cameras than the file says.

**The rig's Sun terms** (`sun` in `M2020_N_rig.json`, since 1.2.2; the shipped file has none). The angle between the two Navcams follows
the Sun: its roll falls as the Sun rises, and depends on whether the Sun stands ahead of the rover or behind it. Each angle of the rig
can have these terms (`rover_photogrammetry.calib.constrain.sun_state`), in mdeg:

| term | is | 0 at |
|---|---|---|
| `height` | the sine of the Sun's elevation | 0.75 (49 deg) |
| `hour` | the local mean solar time, in hours | 14 h |
| `ahead` | cos(elevation) x cosine of the Sun's azimuth from the rover's heading | the Sun at the side |
| `side` | cos(elevation) x sine of the same angle, positive to the right | the Sun ahead or behind |
| `dT` | the right camera's temperature less the left one's, in degC (its term in mdeg per degC) | -1.3 degC |

A block takes the rig at the mean Sun of its Navcam images and turns the rig of each temperature bin to that bin's own mean. A rig
file without `sun` means what it meant before.

**The entrance pupil** (`entrance_pupil` in a camera file, since 1.2.2; no shipped file has one). In a wide lens the point that rays seem to
pass through moves forward with the angle off the axis. RPP writes it as CAHVORE does (`rover_photogrammetry.calib.pupil`): the ray at the angle theta starts
(theta / sin theta - 1) (e0 + e1 theta^2 + e2 theta^4) ahead of the camera's center. An alignment does not correct for it yet, and
refuses a file that has it. `rpp cmod build` writes it as the E of its CAHVORE.

## How the shipped models were measured

The models come from the authors' calibration study, not from a camera's label. In short:

1. **Blocks.** Many sites are aligned with RPP, each with its own refined cameras (see [Pipeline](pipeline.md)).
2. **Navcam.** One bundle adjustment over all Navcam blocks. Every block, temperature bin and era has a camera of its own
   that is tied to one global model: the lines in temperature, the early-mission offsets, the rig and its drift in sol.
3. **Mastcam-Z.** One adjustment per zoom over the Navcam + Mastcam-Z blocks with the Navcam held at its model: lines in
   focus count for each eye and backlash state, and one rig.
4. **Hazcam.** The same form as the Navcam, fitted to the blocks that hold Hazcam frames.
5. **Checks before a model is taken.** Convergence, residuals, the change against the model in use, and the fit with
   each block left out. Then tests against data the fit did not use: the surveyed targets on the rover deck, the
   Mastcam-Z stereo pairs alone, and the mast's azimuth and elevation resolvers.

A new set of models changes the run key, so the next batch run aligns every block again. The code of the study is not
public yet. [What is validated](status.md) says how far to trust each model.

## Promotion: `rpp cmods`

A candidate becomes the model in use when it is promoted:

```bash
rpp cmods list                                         # the models in use and their form check
rpp cmods promote <candidate folder or files> --note "why" --dry-run   # check and show, copy nothing
rpp cmods promote <candidate folder or files> --note "why"
```

`promote` validates each file against the form, copies it into the models folder and appends the note to
`cmods/CHANGES.md`; the replaced files stay in the git history. Commit `src/rover_photogrammetry/data/cmods` after a promotion.

Camera models and site definitions are the author's decisions; open an issue before proposing a change to them.
