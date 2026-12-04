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
