# Roadmap of 1.0 to 1.1.5: plans and status notes as they were written

Moved here from `docs/roadmap.md` on 27 Dec 2026. Nothing below is a plan any more.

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
