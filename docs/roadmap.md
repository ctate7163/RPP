# Roadmap

Where RPP and RPV are going. The [changelog](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md) says what
changed in each release, and [What is validated and what is experimental](status.md) says where each part stands
today.

The goal is that someone outside the Mars 2020 team can install RPP, make a true-scale model of a
place on Mars, trust it, and show it to others.

## Now

- **1.2.2** (28 Dec 2026) makes RPP a smaller repository under its own name. The package is imported as `rover_photogrammetry` (the
  command stays `rpp`), and the authors' studies - the code that makes the camera models and the mask - have left the
  repository. A station gets one skyline and one sky, its full 3D model is one surface, and its pictures are checked before they are
  published. The [changelog](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md) says what changed in each layer.
- **Better station pictures,** what is still open of the decisions of 22 Dec 2026:
    - *Two more checks before a station is published:* the rover's color, and changes against the last good version.
    - *The skyline where there is no orbital terrain:* it needs the terrain files, which are not in the package; until they, or each
      stop's horizon, can be downloaded, the older rules hold elsewhere.
    - *Measured terrain out to about 100 m* when the meshes are next rebuilt.
    - *One pass over all panoramas, after the above:* ground that no image saw, rover leftovers in the sky and on
      the ground (hardware and arm classes of the mask), the sky class of the mask in place of color rules.
- **Better masks:** a model with finer edges for Navcam and Hazcam frames, trained on cleaner labels. It becomes the
  default only by a separate decision, because a new default mask means every block is aligned again.
- **Downloads for every sol:** `rpp pds fetch` reads a file server that ends at about sol 650 (March 2023). Later sols
  are behind the PDS Atlas, and the command learns to ask there. It also says which calibration a Mastcam-Z product
  has: the PDS serves the one of 2022 (V3.0) under a name that newer archives use for V6.0.
- **After that:**
    - Curiosity (MSL) through the same pipeline as Perseverance: Navcam, Hazcam and Mastcam blocks in the core's
      layout, and with that the station products and the viewer. Today only the camera models and the reading of its
      products are here.
    - New camera models from the fourth calibration run, each with leave-one-block-out errors beside the formal ones,
      traced back to the surveyed deck points.
    - The station products and the viewer page may move to a repository of their own, so that this one is the reusable
      core, from PDS products to an aligned block.

## Next

In this order within each part. Each item says what it is for.

**Viewer (RPV)**

- **A fast first load.** Compressed geometry (built on 27 Dec: `rover_photogrammetry.ibr.compact`), 2048 px textures shown first and the
  full ones swapped in, and the rover's duplicate textures and mesh removed (the mesh: 27 Dec, at the Navcam stations). Measured on Marble Mountain: the first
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

## Easy to use

**Install and first run**

- Tests on Linux and Windows for every change.
- A first run that needs no settings: download, process, align, look.
- Clearer messages when a download, a GPU or a model is missing.

**Trust**

- Published validation against the mission's own terrain meshes and against orbital (HiRISE) terrain models.
- The independent checks of the camera models, with their numbers, in the documentation.
- An uncertainty for every measurement: the reconstruction-error maps as a product.

**Viewer (RPV)**

- The dip and strike of a plane fitted to picked points, with its uncertainty (after distance, height and slope).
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
- The covariance of the CAHVOR(E) models that `rpp cmod build` writes.
- Zoom blocks aligned on one Navcam set (the first step of freeze 4).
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
