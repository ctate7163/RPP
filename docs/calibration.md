# Camera models and calibration

`rover_photogrammetry.calib` defines one frozen model form per camera family and ships the promoted models in
`src/rover_photogrammetry/data/cmods/`. `rpp cmods list` prints the models in use; `RPP_CMODS` points at another folder, whose
missing files fall back to the package copies.

To use a changed set of models without touching the installed package: `rpp cmods init DIR` copies the package's set into a
folder, `RPP_CMODS` points at it, `rpp cmods status` compares the two.

## Model forms

**Navcam** (eyes NL, NR). COLMAP `THIN_PRISM_FISHEYE` at the full 5120 x 3840 frame, with sx1 = sy1 = 0 held. The
focal lengths, the principal point and k1 are linear in the camera temperature about a reference temperature T0;
fx, fy, cx, cy carry offsets for the images before the early-mission sol. NL is the rig reference. The stereo rig
(NR from NL) has one yaw for every temperature and a rotation drift linear in sol, with a hinge in the pitch rate.

**Hazcam** (front FL, FR and rear RL, RR). The same form as the Navcam: fx, fy and k1 linear in temperature, an
early-mission offset on fx, fy and a rig rotation drifting linearly with sol. First models of the four eyes
and both rigs ship since 0.94 (23 Oct 2026, from one to six blocks each). Without a model each image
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

**Mastcam-Z** (zooms 34, 48, 63, 79, 110 mm). One calibration per zoom, `FULL_OPENCV` at 1648 x 1200, a function of
the focus count and the focus-motor backlash state only: fx and fy are lines in focus count per eye and state, k1
and k2 are constant per eye, and there is no temperature term. Models ship for 34 mm (eight blocks) and, as first
calibrations of two blocks each, for 63 and 110 mm; 48 and 79 mm start from the label CAHVOR of each image.

The two backlash states are "backlash" (the default, about 0.95 % above the label focal length) and "regular" (low
backlash, near the label; the images on the low-backlash list and those a block's focal fits find). The regular
state scales the focal length only: its fx and fy are the backlash lines divided by one ratio per eye (checked to lie
in 1.004–1.016), and it has its own principal point. **110 mm has no state** ("single"): the low-backlash lists never
apply to it, no regular ratio is derived or checked for it, and its model has the one set of lines. Its frames tie
to the other zooms through the block's points without a state of their own, so they anchor the other zooms'
per-state corrections.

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
