# Roadmap

Where RPP and RPV are going. The [changelog](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md) says what
changed in each release, and [What is validated and what is experimental](status.md) says where each part stands
today.

The goal of the 1.x series is that someone outside the Mars 2020 team can install RPP, make a true-scale model of a
place on Mars, trust it, and show it to others.

## State on 23 Dec 2026: 1.2.0, then 1.2.1

- **1.2.0** is a cleanup release: an install that works as written, documentation and versions that agree, a
  [tutorial](tutorial.md), and first commands that say what is missing. No algorithm, default, setting or model
  changes, and nothing already made has to be made again.
- **1.2.1** is the same code with better station pictures and masks. Decided on 22 Dec 2026:
    - *Viewer:* the stereo view opens the colored rover at the Mastcam-Z stations (built).
    - *One skyline, one sky:* each station gets one skyline, set by hand points, the measured surface and the
      horizon cast from orbital terrain, in that order. Above it only a fitted sky is shown; below it nothing is
      painted. This replaces the sky repair rules, which had erased far hills at eight stations.
    - *Five checks before a station is published:* the skyline against the orbital horizon, the same line in every
      view, ground no image saw, the rover's color, and changes against the last good version. A station that fails
      keeps its last good version public; the new one goes to a review link.
    - *Masks:* the training labels cleaned automatically (set v9), hand labels kept as drawn, and a model trained on
      them (mask v6.7) with finer edges for Navcam and Hazcam frames. It becomes the default only by a separate
      decision, because a new default mask means every block is aligned again.
    - *Downloads for every sol:* `rpp pds fetch` reads a file server that ends at about sol 650 (March 2023). Later sols
      are behind the PDS Atlas, and the command learns to ask there. It also says which calibration a Mastcam-Z product
      has: the PDS serves the one of 2022 (V3.0) under a name that newer archives use for V6.0.
    - *One pass over all panoramas, after the above:* ground that no image saw, rover leftovers in the sky and on
      the ground (hardware and arm classes of the mask), the sky class of the mask in place of color rules.
- **After 1.2.1:**
    - Curiosity (MSL) through the same pipeline as Perseverance: today it is a separate study
      (`rpp_studies.msl`, Navcam and Hazcam only). Planned: Mastcam images, blocks in the core's layout, and with
      that the station products and the viewer.
    - Freeze 4: the engineering-camera joint, then the Mastcam-Z joints, each with leave-one-block-out errors beside
      the formal ones, traced back to the surveyed deck points.
    - Painted rover shadows for mask training (v6.8); a wider orbital terrain file for the far horizon.
- **Later:** this repository becomes the reusable core, from PDS products to an aligned block. The station products
  and the viewer page move to a repository of their own, and the research studies to another. Dependence runs one
  way: studies on stations on the core.

The feature list this page called "1.2: next" is headed "After 1.2" below.

## 1.0: the validated pipeline, an experimental viewer

- The pipeline from PDS products to an aligned, true-scale block, on PyPI as `rover-photogrammetry`.
- Camera, rig and mast models from the third freeze run, in which every Mars 2020 block is aligned again with one
  version of the code and the models. The model forms are close to final.
- The rover mask model `rpp_mask_v5` as the default.
- Station products and RPV as experimental parts.
- A citable release: a DOI for the software and a software paper.

## 1.1.5, released on 23 Dec 2026

1.1.5 is the version the fourth freeze and the station products of December ran on, with the download faults fixed.
It was released before the fourth freeze was finished, so that the versions are complete: the shipped camera models
are still the post-freeze-3 set. What the list below names and 1.1.5 does not have moves to the versions after it.

## State on 15 Dec 2026, and next: 1.1.5

1.1.4 did not stay a cleanup release. Its builds (to 1.1.4.dev23) added the one-surface terrain, the rover texture
at 4K then 8K, steps keyed on the code they ran, and the dense step per block. The shell is still built for every
station. The release gates below are still open, and nothing has been released since 1.0.6 (30 Nov).

Decisions of 14 and 15 Dec (Christian):

- **Two passes over every station, not one.** RPV runs now on 1.1.4, with the shell, and again after freeze 4 on
  1.1.5, without it.
- **1.1.5 is the fourth freeze and what it needs.** Every block aligned again in one root, starting from the
  third freeze's models; a model replaces one of them only after it is validated and promoted. In order: the deck
  stations, the engineering-camera blocks and their joint, the Mastcam-Z deck panoramas, the Mastcam-Z blocks and
  zoom joints, the deck panoramas again, then leave-one-out and the tests the third freeze did not run. It runs
  unattended as queue tasks of 1 to 8 hours. The calibration paper's numbers stay on the
  third freeze until the fourth is shown to be better, term by term.
- **Moved into 1.1.5 from "1.2: next" and "Later":** sub-pixel fiducial positions; the vicarious fiducials
  re-measured; the rigs' pitch and roll from stereo correspondences (rear Hazcams too); the mast's thermal pointing
  term; the zoom models completed on realigned blocks; the list of imaging activities to propose; rover position
  and attitude kernels per block, with their covariance; a first check against the mission's poses and HiRISE.
- **New in 1.1.5:** the Mastcam-Z 34 mm form tested with a vertical scale and a principal point that move with
  focus; the rear Hazcams with a free principal point, tangential terms and their own temperature slopes; a
  Navcam and 34 mm joint for the vertical-scale tension; the deck's thermal expansion fitted, not assumed; a
  backlash-state test on tiny blocks; the most valuable Mastcam-Z frames counted and rescued.
- **Station products in 1.1.5:** the shell removed (from 1.1.4's list); the rover drawn onto the terrain-only
  panoramas instead of a second full render; one terrain texture file, not two; Mastcam-Z panoramas kept at 16k
  with 8k copies for viewing; the sky from the mask's sky class; a station in under 1 hour (Navcam) or 2 hours
  (Mastcam-Z) without the depth maps; each station's longitude, latitude and elevation in `panos.json`; a page on
  using the 3D assets from Hugging Face.
- **Parked on 14 Dec:** LoMa features, the GLOMAP global mapper, the 6-point focal-length solver and GPU bundle
  adjustment (COLMAP 4.2). An environment with COLMAP 4.2.1 exists for a later test.
- **After the fourth freeze, not in 1.1.5:** the two-sided arm fit, with the wheel fits (see "Rover model" in 1.2).
- **Not moved:** the scene model, per-surface provenance, the fast first load, measurement and click to source
  stay in 1.2.

## 1.1.4 as planned on 11 Dec (a cleanup release)

1.1.4 follows 1.1.3 without a break (1.1.3 was not tagged: its last build is 1.1.3.dev18, 11 Dec 2026). It adds no
new product. Status of 11 Dec 2026 in brackets.

- **No shell.** The full 3D model is one surface with one set of textures (Christian, 11 Dec 2026: "There should be
  NO shell at all"). The surface stays true to the block mesh out to about 100 m, then fades into a sky dome at about
  300 m. In order: close the direct surface's holes inside 40 m; extend the surface past 40 m in the same mesh, joined
  to the terrain's rim with shared vertices (the shell's inner rim at 14 to 34 m lay within 5 cm of the terrain: the
  black line in the headset); texture it from the frames, with texel size following the frames' pixel scale; drop the
  horizon mesh and the viewer's shell skins; update the model check. [Step 0 done: what is not the shell's own is out
  of `rpp.ibr.shell` (`close_holes`, `terrain_faces`, `eye_azimuth_shift_deg` in `station_mesh`; `ground_joined`,
  `skyline_table` in `sky`), with no change to any product. The rest is not started.]
- **Six-class image labels** (`rpp.mask.multiclass`) as an experimental model beside the binary rover mask, with a
  command and a documentation page. [Code and a first 120-frame model exist; no command in `rpp`, no released model.]
- **Geometry in the mask network.** The per-frame vector of 1.1.0 to 1.1.3 tested inert three times, because one value
  per frame cannot say where. 1.1.4 gives every pixel its ray in the rover frame, the Sun and shadow geometry, and a
  camera embedding. [Built and tested for identity at the start; a four-way comparison on the same held-out frames is
  queued. It is kept only if it wins there.]
- **A repository someone can install and test:** the history rewrite at the tag (the clone is 1.8 GB, 1.77 GB of it
  history); one-off study scripts out of `scripts/dev`; machine paths out of the installed package; one table of the
  environment switches; the documentation's version, install commands and status page brought up to date. [Install
  commands, status note and version done; the rest is not started.]
- **Gates carried over from 1.1.3,** all still open: CI green; the default mask model on Hugging Face; the status table
  from the models' provenance; a Mastcam-Z test station; the six test stations reviewed; then the tag and PyPI.

### Course check (11 Dec 2026)

The goal of 1.x is that someone outside the Mars 2020 team can install RPP, make a true-scale model, trust it, and
show it to others. Measured against that:

- *On course:* the camera-model route for outside users (`rpp cmod build`, the light install) is built and tested;
  the pf3 models ship; the direct surface ended the spikes; the shell removal answers a defect people see in the
  headset.
- *Behind:* nothing since 1.1.2 (5 Dec) has reached a user. 1.1.3 has 18 development builds and no tag. Of the 35
  changes planned for it on 8 Dec, 14 were made by the audit of 9 Dec, and the release gates above have not moved
  since. The six test stations are not reviewed.
- *Detours since the audit,* each useful, none on the list of 8 Dec: the multi-class mask and its labeling loop, the
  rpi inspector, the deck block and zoom-joint studies, the mast-chain candidate, the sky-patch and saturation
  checks, and now the mask's geometry input. Three threads were opened on 11 Dec alone.
- *What that suggests:* close before opening. Tag what is validated (the calibration and camera-model work) with the
  gates above; give the mask's geometry input this one comparison and stop there if it does not win; do the shell
  removal as the one asset change of 1.1.4, with one remake. Estimates have run three to four times low, so each
  item above is larger than it looks.

## Done in 1.1.2

Changes that remake no station by themselves: tools, measures and named fixes with before/after numbers.  Status of
7 Dec 2026 (z110) in brackets.

- **A crop re-rendered in minutes** from a station's existing files, any setting switched, so a fix is seen the same
  day rather than after the heavy pass. [Stage 1 done: `scripts/dev/crop_loop` renders the published Full 3D model and
  shell from any eye in seconds. Stage 2, re-rendering from frames, masks and depth maps, is open.]
- **Frozen artifact test cases with numbers.** An artifact counts as closed only with a before and an after number on
  its case. [`scripts/dev/artifact_cases`: three cases measured. Chal Rocks holes 3.74 → 0 deg², Van Zyl 2.44 → 0,
  Bell Island land-in-sky 59.9 → 0 deg², offline on the published files. Five cases listed without a metric yet.]
- **The black patches in Full 3D:** [traced. They are holes in the near terrain sheet, 81 to 105 open rims inside the
  rim per station, through which the viewer's black background shows. They are not texture. Closed in the shell
  (z110).]
- **Bell Island:** [the vertical wrinkles are fixed in z110. The circle's angle jumped up to 18° per degree of
  azimuth; it is now limited to 1°/°. The east horizon is open; see 1.1.3.]
- **Every triangle tagged measured, interpolated or invented** by a script, reported per station by distance.
  [`scripts/dev/triangle_tags`: written and tested on a synthetic sheet. It runs on the PC, because it reads the
  fused cloud.]
- **The prune list:** settings that newer decisions overrode and dead switches. Those whose removal leaves every
  product the same go now. [z110 removed FLAT_EXTENSION, FILL_APRON_TO_M, TIDY_SAME_PIECE, TIDY_DROP_FILL,
  RANGE_MERGE, FLOAT_PIECES and SEED_FAR_COLOR, pinned as same products. The rest are in the 1.1.3 batch.]

## 1.1.3: one batch, one remake

The changes that make every station again land together, once, at the start of 1.1.3.

- **Limits on invented geometry in one place:** height above support, slope, distance from support, and never in front
  of measured ground as seen from the pivot, checked by one function for every product, with the triangle tags
  written by the products themselves.
- **Every face the pivot sees colored from its panorama ray;** off-disc cells only for faces the pivot cannot see.
- **The prune batch:** the remaining overridden settings.
- **CI on the frozen cases:** their inputs stored as fixtures and rendered by the crop tool on every code change.
- **The scene-model prototype** on Bell Island and Sol0474, judged against 1.1.2 on the frozen cases.
- **Rover:** Hazcam-pair points in the rover fit; the suspension posed from the steering-cap targets before texturing.
  Wheels, suspension and arm always move by the rover's kinematics, joint by joint, to match each station's images:
  rocker and bogie angles, steering, arm joints, and the high-gain antenna's two gimbal joints (fixed today: a turned
  antenna leaves a ghost box of its texture, Hippo Pools, 7 Dec). No part is translated freely. The six test stations
  are remade with the fix.
- **The Full 3D artifacts that 1.1.2 does not fix,** each handled by a rule, not by a per-station patch, and each with
  its frozen case:
  - *The cell ring:* 7.5-8 % of the terrain the pivot sees within 10 m is colored from off-disc cells, because the
    visibility test with four points is too strict. Rule: color from the disc every face whose centroid ray from the
    pivot reaches it first (the pivot-ray item above).
  - *Invented slivers and the normal skin's cyan:* faces with no measured point near them get flat normals. Rule: the
    triangle tags written by the mesh step; invented faces get the normals of their measured neighbors, or are left
    out where the pivot sees them edge-on.
  - *Bell Island's east horizon (az 115-130):* shell faces off the terrain (104 deg²) and hanging (138 deg²). Rule:
    shell geometry only where the panorama's skyline and the far field agree; elsewhere the far field's surface.
  - *The shell's azimuth step:* it falls back from 0.5° to 2° at the triangle cap. Rule: give the cap by solid angle
    of land, not one number, so that steep skylines keep the fine step.
  - *Rims left open by close_holes:* those that touch the outer radius and those that are neither simple nor compact.
    Rule: the scene model's unknown state. A hole is unknown, not background, and is drawn as such.
  - *FILL_RIM_BOUND:* it is off, but its rim bound still applies when a station has no measured triangle
    (`fill_height_bounds` returns the rim early). Decide, then delete.
- **Special studies:** a study runner of its own beside the heavy pass (see "Special studies after the heavy pass"
  below).

### Special studies after the heavy pass (review of 7 Dec 2026)

Since z88, a study rides on a code bundle: SPECIAL_TASKS in the runner is started once, at the start of the next heavy
pass. Record of 5 to 7 Dec:

- It worked for publish_sol1454, two pointing-split runs, the thermal split and the Z34 pointing test. Each started
  within seconds of its pass, ran in 3 to 20 minutes and left a status line.
- It got in the way four times:
  - The PromptDA deck study ran three times with no result. The model did not load (a state_dict error), then it
    found 0 pairs, then it exited with 2. Each retry cost a bundle and a pass.
  - pointing_split waited 75 minutes behind it ("waiting for deck_promptda_large_2").
  - A study waits for the running pass to end. stereo_roll (z108, 09:52) still waits behind the z105 pass, which
    takes 3 to 14 hours.
  - Every study needs a new bundle, so the heavy pass's code changes for a study that changes no product.
- For 1.1.3: a separate study runner on its own checkout. Christian starts it once. It polls `_transfer\studies\`
  for task files every 10 minutes and runs one at a time, at low priority, with 4 cores. It never touches the heavy
  pass's checkout. A failed study writes its error and is not retried until its file changes. A short dry run, such
  as loading the model and counting pairs, comes before any long run. The heavy pass keeps only the tasks that need
  its products: publish and remake.

## Audit of the 1.1.3 rebuild (9 Dec 2026)

Of 35 planned changes: 14 made, 7 partly (code or launcher only), 14 not started. The calibration work and the
camera-model route for outside users are built and tested; the asset batch, the foundation cleanup and the release
gates are not. Not ready for PyPI.

**Built in 1.1.3 (Christian, 9 Dec 2026: "Some need to be built in this version"),** not moved to a 1.1.4:

- Release: every gate below; per-step keys; the prune and the `RPP_SKY_MODEL` removal; make_figures (every figure
  regenerated from the stamped set, its tag printed on it).
- Station assets: Hazcam-pair rover points; the rover texture (an indexed mesh unwrapped with xatlas, texels where
  frames see, one 8K texture); invented-geometry limits in one function with the triangle tags and pivot-ray
  coloring; rover kinematics (suspension, steering, antenna gimbal, joint by joint).
- Camera models: `rpp cmod build` by product ID; the Mastcam-Z head mounts in the mast file; `rpp cmod stereo`.
- Left for freeze 4: the Navcam roll Sun / time-of-day term.
- The asset items remake every station: they land together as one batch and one remake. Retire the v1p10 code line.

**Gates before the 1.1.3 tag**

- The GitHub push (refused so far).
- `rpp_mask_v6` uploaded, or `rpp_mask_v5p2` kept as the default until it is: an unpinned run cannot fetch v6, and
  blocks masked under v5.2 would be masked again.
- The spelling test green (25 hits).
- The status table from the models' provenance: Z63, and 100 mm, which has no shipped model.
- A Mastcam-Z test station: the PyPI gate is six stations, and the five made on 8 Dec are all Navcam.
- After the release: the reply to Jackson.

**Paper 2:** `pre_paper_tests` steps 2 to 4, then the law-hold rerun, after pf3c; Tables A and B for the 0.34 px
sub-pixel floor.

**Freeze 4**

- First realign the zoom blocks on one Navcam set (every pf3c joint fails one check: its blocks were aligned with
  other Navcam models than those in use).
- Navcam roll as a Sun / time-of-day term, not a temperature term (not in 1.1.3).
- AFT1 at 1.5 mm.
- Plan 3 to 4.5 h per 63 mm joint.

**`rpp cmod` (1.1.3):** fetch by product ID, then the Mastcam-Z mounts on the head, then `rpp cmod stereo`.

**Masks:** clean validation set v2's 179 masks; per-pixel inputs (the shadow / hardware prior channel) before more
FiLM.

**Asset batch (1.1.3):** Hazcam-pair rover points first; the free-space result into the scene model (the check
itself is in the mesh step from 1.1.3.dev6, 9 Dec).

**Per-step keys:** files that are not products (such as `obj.py`) into `NOT_IN_CODE_KEY`, so they do not change
every station's code key.

**Not started (from the audit):** freeze-4 terms in code; make_figures; `rpp cmod stereo`; one 8K texture; Hazcam-pair
rover points; terrain-step fixes, triangle tags, invented-geometry limits, pivot-ray coloring; rover kinematics
(suspension, gimbal); scene model; EOD + context station; the prune (all seven switches still there); per-step keys,
crop loop stage 2, case metrics in CI, the render_station split; `RPP_SKY_MODEL` removal; CI green.

**Lessons for planning:** time estimates run 3 to 4 times low (pf3c: 7 h estimated, over 17 h); paths never run
before fail on first use (the second pass, the held law joint); two code lines in parallel cost time.

## After 1.2: next (the list planned as "1.2" before 22 Dec)

Planned for the release after 1.1.1, in this order within each part. Each item says what it is for.

**Viewer (RPV)**

- **A fast first load.** Compressed geometry (meshopt with quantized positions), 2048 px textures shown first and the
  full ones swapped in, and the rover's duplicate textures and mesh removed. Measured on Marble Mountain: the first
  view drops from about 125 MB to about 15 MB, one minute instead of eight on a slow link. The GPU-compressed KTX2
  textures, an option since 1.1, become the default after a headset test.
- **Measurement.** Distance between two picked points first, then height and slope, each with its uncertainty, with
  the mouse, the touch screen and the headset's controllers.
- **Click to source.** Pick a pixel and see, and open, the PDS product it came from: the panoramas already keep the
  source of every pixel.
- **The next and the previous station** shown in the landscape as a small rover at its true place and size, when it
  is within about 50 m; a click goes there.

**Station products**

- **Provenance and quality for every part of a surface** (Christian, 11 Dec 2026). Each texel of the terrain (out to
  the sky dome, from 1.1.4) and the rover (or each triangle, with a texel map where it varies) records the image that colored it at the
  best resolution, the best stereo pair that measured its point, and the quantities that say how good both are: the
  image-to-surface pixel scale (mm per source pixel on the surface), the viewing angle to the surface, the stereo
  baseline-to-range ratio and the pair's expected range error, the number of images that saw it, and whether it was
  seen, filled from its rim, or invented (with the triangle tags of 1.1.3). Written as layers beside the textures and
  summarized per station. What it is for: the renderer blurs only where the data are coarse or missing and keeps
  sharp what was seen sharp (1.1.3 smooths the unseen ground under the rover as one patch, `NADIR_SMOOTH`, without
  knowing why each texel is poor); the model check and rpi can point to the frames behind a defect; the viewer's
  "click to source" and measurement get their uncertainty from the same layers.
- **Brightness that agrees between images.** One phase-angle (opposition) correction fitted over many sols, scored by
  how well overlapping images of the same ground agree after it, in place of today's conservative first estimate;
  the left and right Navcam brightness and flat fields checked in the same study; and the frames' skies matched
  before they are blended, so the skyline shows no frame edges.
- **Every station checked against its own frames.** Each frame next to the full 3D model seen through that frame's
  camera, with numbers for position, levels and sharpness, and a station flagged when they get worse.
- **Lossy source frames weighted down.** Where early-mission frames were sent with strong JPEG compression (the
  landing site), the blend prefers the better frames and takes color from a median of several.
- **A station built from its own end-of-drive frames and its context frames** as the default terrain, so a station
  does not depend on the rest of its block.

**Rover model**

- The deck's cables and connectors measured from every station's deck pairs (1.1.1 has ten, from three stations).
- The suspension's pose per station (rocker, bogie and differential from the wheels' contact with the ground), so
  the parts and cables on the rockers sit where the frames show them.
- The corrected rover, textured from good Navcam frames, as a download (GLB) for others to use, and as the version
  RPP fetches.
- **The arm and the wheels fitted to the frames, together, after the fourth freeze** (Christian, 15 Dec 2026). The
  arm's joints fitted to both sides of the rover mask (built in 1.1.4.dev19 to dev21, off by default:
  `rover_fit.ARM_FILL`), with the wheel fit: the mask outline, the suspension's kinematics and the hubcap targets.
  One change of the rover's pose per station, one remake, on the fourth freeze's cameras. Until then the stations,
  their rover masks and the left-right sways keep the arm as the labels pose it.
- **The steering angles from the cap targets.** The quadrant target on each corner wheel's steering cap sits on the
  steering axis; its rotation in the frames gives the wheel's steering angle at the station.

**Pipeline**

- **One scene model with an "unknown" state** as the production path, if the 1.1.3 prototype wins on the frozen
  cases: every frame's depth fused into one volume that also records the space the cameras saw through. What was
  seen gets a surface, what was seen through is empty, and what was never seen is "unknown" and drawn by one rule
  everywhere (the far field or the sky), never as a made-up surface. The panoramas, the viewer terrain and the full
  3D model are all made from it, and the repair passes for unseen space go.

**Masks**

- Rover shadows told from rock shadows by ray tracing the Sun through the rover model and the station's terrain,
  giving labels for every aligned frame and a measured rover-shadow detection rate.
- A sky head trained on the painted sky and terrain labels of the stations, carried into the original frames.

**Cameras**

- The Mastcam-Z zoom models of the third freeze completed on the blocks aligned again after it (26 mm with two
  blocks), and the camera models published in CAHVOR(E) form with their uncertainty.
- A list of imaging activities to propose to the rover teams that would measure what the calibration cannot yet
  pin (deck pans of more targets, a zoom ladder and a focus sweep at the deck, sky frames), ranked by what each adds
  per megabyte.
- **Sub-pixel fiducial positions.** A least-squares template fit of every deck target, in the target's own plane,
  in the standard fiducial finding, to lower the measurement floor (now 273 µrad, 0.81 px, per fiducial).
- **Vicarious fiducials re-measured,** with at least three well-spread points in every Mastcam-Z 34 mm deck frame, so
  the deck pans measure the mast's azimuth pointing as well as its elevation.
- **The rigs' pitch and roll from stereo correspondences.** The vertical disparity of simultaneous left and right
  tie points does not depend on range, so every pair measures the rig's pitch and roll; the trends against sol and
  temperature for Navcam, Mastcam-Z and the front Hazcams.
- **The mast's thermal pointing term** (about −9 µrad/°C in yaw, shared by both Navcams) in the mast model, and the
  RSM's pointing precision (224 µrad in elevation, 175 µrad in azimuth, 1σ) confirmed with Mastcam-Z 110 mm.
- **Deck frames that put the fiducials high in the frame and in its corners** proposed to the rover teams: 85 % of
  today's Navcam detections fall in the lower half of the frame.

## 1.x: make it easy to use

**Install and first run**

- Tests on Linux and Windows for every change.
- A first run that needs no settings: download, process, align, look.
- Clearer messages when a download, a GPU or a model is missing.

**Trust**

- Published validation against the mission's own terrain meshes and against orbital (HiRISE) terrain models.
- The independent checks of the camera models, with their numbers, in the documentation.
- An uncertainty for every measurement: the reconstruction-error maps as a product.

**Viewer (RPV)**

- The dip and strike of a plane fitted to picked points, with its uncertainty (after 1.2's distance, height and
  slope).
- Information per station: which cameras it is made from, and their local times.
- A map of the traverse to choose a station from.

**Data**

- Downloads for every station: the mesh, the terrain model, the panoramas and their records, as a versioned data
  release with a DOI.
- A catalog of the end-of-drive stations along the traverse.

**More cameras and rovers**

- Curiosity: the Navcam and Hazcam models from more of the mission, then the Mastcam (34 and 100 mm).
- Mastcam-Z at 26, 48, 63, 79 and 100 mm from more blocks.
- The mast as a versioned model file next to the camera models (`M2020_mast.json`, 1.1.3: the Navcams and Hazcams;
  `rpp cmod build` builds a camera pose from the mast's angles alone). Next: the Mastcam-Z mounts on the head from
  the aligned blocks, and the pose's uncertainty.

**Parked**

- Fix `open_in_metashape.bat` (the command that opens an aligned block in Agisoft Metashape).
- Add `open_in_nerfstudio.bat`, the same for Nerfstudio.
- The FiLM Sun prior in the mask model: tested twice, inert as built (per-pixel inputs come first; see the audit).
- CAHVOR(E) export: built as `rpp cmod build`; the models' covariance stays parked.
- Zoom blocks aligned on one Navcam set (the first step of freeze 4).
- A shipped Z100 model.
- Time estimates from the last run's logs, not from guesses.
- The info map as a 2.5D map (Christian, 9 Dec 2026): a circular relief model of the traverse, turned to the station's
  local north, from the same full-resolution HiRISE DTMs as the 9 Dec info map - a square mesh at 4096 px centered on
  the current map, its color the 4096 px map image, its height from a 1024 px displacement texture beneath it, cut to
  a circle in the viewer.

## Later

- Deck surfaces from monocular depth (Prompt Depth Anything) prompted by the block's tie points or the multi-view
  stereo depth rather than the few fiducials, which proved too sparse (Dec 2026).
- Appearance: separate the material of the terrain from the lighting, so that images taken at different times of
  day agree, and a model can be shown under another sun.
- Photometry products in the layout of the Mastcam-Z photometry archive (reflectance with incidence, emission, phase,
  range and normals per pixel), for the engineering cameras too, checked against that archive's Van Zyl cubes.
- The rover's positions from landing to sol 710 from one Navcam alignment, the error of the mission's waypoints
  against them, and rover position and attitude kernels from the solution.
- A phone mode in which moving the phone moves the eye, as in the headset.
- More rovers: Zhurong or a lunar rover (Yutu-2) next, then Spirit and Opportunity.
- For fun and teaching: drive the rover over a station, Mastcam-Z's zoom frame, the Sun at the station's time of day,
  a postcard of the current view.
- A viewer for whole blocks: meshes and station panoramas together, with layers for instrument, time of day and
  uncertainty.
- Overlays for science: named targets, sample sites, multispectral maps on the 3D terrain.
- Other missions with mast stereo cameras.

## How to help

Tell us what you tried and where it stopped: the [issue tracker](https://github.com/ctate7163/RPP/issues) is the
place. Requests from people who want to use RPP for their own science decide the order of the list above.
