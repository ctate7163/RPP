# Roadmap

Where RPP and RPV are going. The [changelog](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md) says what
changed in each release, and [What is validated and what is experimental](status.md) says where each part stands
today.

The goal of the 1.x series is that someone outside the Mars 2020 team can install RPP, make a true-scale model of a
place on Mars, trust it, and show it to others.

## 1.0: the validated pipeline, an experimental viewer

- The pipeline from PDS products to an aligned, true-scale block, on PyPI as `rover-photogrammetry`.
- Camera, rig and mast models from the third freeze run, in which every Mars 2020 block is aligned again with one
  version of the code and the models. The model forms are close to final.
- The rover mask model `rpp_mask_v5` as the default.
- Station products and RPV as experimental parts.
- A citable release: a DOI for the software and a software paper.

## Now, in 1.1.2

Changes that remake no station by themselves: tools, measures and named fixes with before/after numbers.

- **A crop re-rendered in minutes** from a station's existing frames, masks and depth maps, any setting switched, so
  a fix is seen the same day rather than after the heavy pass.
- **Frozen artifact test cases with numbers.** Crops of the Bell Island crest and east horizon, the black patches in
  the full 3D texture, the Sol0474 rock, the Rockytop rock, under the arm at Van Zyl and Marble Mountain, each with a
  number. An artifact counts as closed only with a before and an after number on its case.
- **The black patches in the full 3D texture:** small dark surfaces textured from the model's off-disc cells yet seen
  from the pivot, over ground the pivot sees. Traced on their frozen crop before any fix.
- **Bell Island:** the crest fringes that remain after the ground-plane fix, and the east horizon (checked against the
  orbital horizon from the MSR terrain mosaic).
- **Every triangle tagged measured, interpolated or invented** by a script, reported per station by distance.
- **The prune list:** settings that newer decisions overrode and dead switches such as `FLAT_EXTENSION`; those whose
  removal leaves every product the same go now, proven on the frozen crops.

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

## 1.2: next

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
  in the standard fiducial finding, to lower the measurement floor (now 149 µrad per Navcam image).
- **Vicarious fiducials re-measured,** with at least three well-spread points in every Mastcam-Z 34 mm deck frame, so
  the deck pans measure the mast's azimuth pointing as well as its elevation.
- **The rigs' pitch and roll from stereo correspondences.** The vertical disparity of simultaneous left and right
  tie points does not depend on range, so every pair measures the rig's pitch and roll; the trends against sol and
  temperature for Navcam, Mastcam-Z and the front Hazcams.
- **The mast's thermal pointing term** (about −9 µrad/°C in yaw, shared by both Navcams) in the mast model, and the
  RSM's pointing precision (241 µrad in elevation, 164 µrad in azimuth, 1σ) confirmed with Mastcam-Z 110 mm.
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
- The mast as a versioned model file next to the camera models, so that a camera pose can be built from the mast's
  angles alone.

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
