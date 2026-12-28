# RPP: Rover Photogrammetry Pipeline

**Version 1.2.2**, 28 December 2026 ([what is new](https://github.com/ctate7163/RPP/blob/main/CHANGELOG.md))

**New in 1.2.2:** in Python the package is imported as `rover_photogrammetry`, no longer as `rpp`. The command is still `rpp`.

[![docs](https://github.com/ctate7163/RPP/actions/workflows/docs.yml/badge.svg)](https://ctate7163.github.io/RPP/)
[![PyPI](https://img.shields.io/pypi/v/rover-photogrammetry.svg)](https://pypi.org/project/rover-photogrammetry/)
[![tests](https://github.com/ctate7163/RPP/actions/workflows/tests.yml/badge.svg)](https://github.com/ctate7163/RPP/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/ctate7163/RPP/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24408629.svg)](https://doi.org/10.5281/zenodo.24408629)

**Mars rover images to true-scale 3D, across many rover stops.**

Every time a Mars rover stops, it sees the terrain from a new viewpoint. The mission's own stereo products use one
stop at a time. RPP combines the images of nearby stops: it turns the public images of NASA's Planetary Data System
(PDS) into an aligned structure-from-motion project, in meters, with north and up known.

- **Documentation:** <https://ctate7163.github.io/RPP/>
- **See the results:** the Rover Photogrammetry Viewer (RPV), <https://ctate7163.github.io/rpv/>, in a browser or a
  VR headset
- **Rover mask model:** <https://huggingface.co/ctate7163/rpp-mask>
- **Cite:** [doi:10.5281/zenodo.24408629](https://doi.org/10.5281/zenodo.24408629) (Zenodo; resolves to the newest version); see [Citing RPP](https://ctate7163.github.io/RPP/citing/)

## Just want a camera model?

You do not need the pipeline, a GPU, COLMAP or the mask model. Three commands give RPP's camera model for one
Navcam, Hazcam or Mastcam-Z frame as a CAHVOR(E) text file that JPL's camera-model library, mrcal and PDS readers open:

```
pip install rover-photogrammetry
rpp cmod build ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG
type ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.cahvor
```

(`cat` in place of `type` on Linux and macOS.)

`rpp cmod` needs RPP 1.1.5 or later (`rpp --version`); `pip install --upgrade rover-photogrammetry` updates an older
install. The command needs only numpy, scipy and the Planetary Data Reader (`pip install numpy scipy pdr pvl`, then
`pip install --no-deps rover-photogrammetry`: about 280 MB in place of 570 MB).
The file carries the model's source, its residuals and an `EXTRAPOLATED` note where that applies. What it is and how
to load it: [Just want a camera model?](https://ctate7163.github.io/RPP/camera-model/)

## What RPP does

RPP takes a **block**, a set of rover stations within a few tens of meters of each other, through five steps:

1. **Images.** PDS radiance products (`*.IMG`) become 16-bit linear images that keep their PDS names, with the
   colors of the cameras brought into one color space.
2. **Masks.** A neural network labels every pixel as rover hardware, arm or mast, rover shadow, terrain or sky.
   The alignment matches on the terrain, the ground in the rover's shadow included, and leaves out the rover and
   the sky.
3. **Cameras and stations.** RPP applies its own in-flight camera models, which vary with temperature, focus, zoom
   and sol, or converts the mission's CAHV, CAHVOR and CAHVORE models. Each station is placed from the rover's
   localization in a local east-north-up frame.
4. **Alignment.** COLMAP features and matching, then RPP's weighted bundle adjustment with position and attitude
   priors and the stereo rigs.
5. **Health report and exports.** A report says how well the block aligned. The block opens in COLMAP, Agisoft
   Metashape and Nerfstudio.

From an aligned block, RPP can also make **station products**: a terrain mesh around one rover station, depth and
normal maps for every image, a stereo 360° panorama and a 3D station model. RPV shows them.

## Supported cameras

| Rover | Camera | Status in 1.2 |
|---|---|---|
| Mars 2020 Perseverance | Navcam (left, right) | calibrated in flight: temperature, sol, stereo rig (pf3, 2 Dec 2026; deck-scale baseline 423.731 mm) |
| Mars 2020 Perseverance | Mastcam-Z 34 mm and 110 mm | calibrated in flight: focus, focus-motor backlash state |
| Mars 2020 Perseverance | Mastcam-Z 48, 63 and 79 mm | calibrated in flight on fewer blocks; 48 and 79 mm are first models |
| Mars 2020 Perseverance | Mastcam-Z 26 mm | first model (one block, 4 images); its focal length is 4 to 6 % too long |
| Mars 2020 Perseverance | Mastcam-Z 100 mm | first model (5 blocks, 21 images, no uncertainty, narrow focus range; 9 Dec 2026) |
| Mars 2020 Perseverance | Front and rear Hazcam | first models |
| MSL Curiosity | Navcam, front Hazcam | experimental: its products are read and first camera models ship; aligning a block of them is still a study |

[What is validated and what is experimental](https://ctate7163.github.io/RPP/status/) has the details and the
numbers.

## Install

RPP needs Python 3.10 to 3.14 (3.10 to 3.13 for the station products). Install it into a conda environment of its own (Miniforge, Miniconda or Anaconda).
The commands are the same in a Windows Anaconda Prompt, PowerShell, and a Linux or macOS shell.

```bash
conda create -n rpp -c conda-forge python=3.12 -y
conda activate rpp
pip install "rover-photogrammetry[pipeline]"
rpp doctor
```

This page describes RPP 1.2.2; `rpp --version` prints the version you have.

The package is imported as `rover_photogrammetry`; the command is `rpp`. `rpp doctor` reports what is
installed and what is missing, and its last line names the next step.

To work on the code, or to run the notebooks, install from the repository instead:

```bash
conda create -n rpp -c conda-forge python=3.12 git -y
conda activate rpp
git clone --depth 1 https://github.com/ctate7163/RPP.git
cd RPP
pip install -e ".[all]"
rpp doctor
```

Notes:

- **GPU.** Install the CUDA build of PyTorch first, with the command <https://pytorch.org> gives for your system.
  pip then keeps it. RPP also runs on a CPU; masking and matching are slower.
- **Extras.** `[pipeline]` is what `rpp run` needs (masks, alignment, plots). `[stations]` adds the station products
  and the viewer. `[all]` adds the notebooks and the tests.
- **No data comes with the code.** RPP downloads PDS products, the mask model (125 MB, from Hugging Face) and the
  matcher weights when it first needs them.
- **The newest state of the repository**, which can be ahead of the release:
  `pip install "rover-photogrammetry[pipeline] @ git+https://github.com/ctate7163/RPP.git"`.
- Until version 1.2.0 the package was imported as `rpp`. Code written for it needs one change: `rpp` becomes
  `rover_photogrammetry` in its imports. The PyPI package named `rpp` is a different project.

[Installation](https://ctate7163.github.io/RPP/installation/) covers the environment variables, offline use and the
GPU setup on Windows.

## First run

This downloads a small Mars 2020 example (Rockytop, sols 461-464: 44 PDS products, about 1.2 GB) and aligns it.

```bash
rpp example fetch
rpp run rockytop_example --zcam
```

The results are in `~/rpp_scapes/`. The block folder holds the processed images, the COLMAP project
(`colmap/sparse/cahv_ba/`), the health report (`colmap/health/`) and files that open the block in the COLMAP GUI.

Next steps:

- [Tutorial](https://ctate7163.github.io/RPP/tutorial/): a notebook with six commands, from the install to one of
  Perseverance's stops in 3D in your browser
  ([`notebooks/van_zyl_tutorial.ipynb`](https://github.com/ctate7163/RPP/blob/main/notebooks/van_zyl_tutorial.ipynb)).
- [Quick start](https://ctate7163.github.io/RPP/quickstart/): your own sols and sites, and what each output is.
- [`notebooks/pipeline_example.ipynb`](https://github.com/ctate7163/RPP/blob/main/notebooks/pipeline_example.ipynb):
  the same run from Python, with figures.

## The repository

RPP is a tool for one job, from the archive's images to an aligned block and its 3D products, and this repository holds that and
nothing else. It is one package in two layers: the **core** (PDS products to an aligned block) and the **station products**
(experimental). [How the code is organized](https://ctate7163.github.io/RPP/architecture/) says what each holds.

Research goes on elsewhere. The authors study the data and try new methods in a second repository, `rpp-studies` (not public), which
uses RPP as you do. Finished camera models, a finished mask, and methods that have proven themselves on real blocks come from there. RPP never
imports it, so an experiment there cannot change what RPP does for you.

| Path | Content |
|---|---|
| `src/rover_photogrammetry/` | the installed package: the pipeline, the camera models, the station products, the viewer page |
| `notebooks/` | the tutorial, and the pipeline from Python |
| `docs/` | the documentation site |
| `tests/` | the test suite (`pytest -q`) |

The software paper is on a branch of its own, [`joss-paper`](https://github.com/ctate7163/RPP/tree/joss-paper/paper).

## Roadmap

The pipeline from PDS products to an aligned block is validated; the station products and the viewer are
experimental. The next versions improve the viewer and the rover masks. The
[roadmap](https://ctate7163.github.io/RPP/roadmap/) lists what comes after: measurement and source look-up in the viewer, downloads with a DOI, more Curiosity support, and a catalog of
stations along the traverse.

## Contributing and help

Questions, bug reports and requests are welcome in the
[issue tracker](https://github.com/ctate7163/RPP/issues). See
[CONTRIBUTING.md](https://github.com/ctate7163/RPP/blob/main/CONTRIBUTING.md) for how to set up a development
environment and run the tests.

## Citing

If you use RPP, please cite it as [CITATION.cff](https://github.com/ctate7163/RPP/blob/main/CITATION.cff)
describes. GitHub shows the citation under "Cite this repository".

## Credits and license

RPP is written by Christian Tate at Malin Space Science Systems and released as open source, under the
[Apache-2.0 license](https://github.com/ctate7163/RPP/blob/main/LICENSE), with the company's approval.

All images RPP uses are public PDS products. Image credits: Navcam and Hazcam NASA/JPL-Caltech; Mastcam-Z
NASA/JPL-Caltech/ASU/MSSS. The rover model is derived from NASA's "Mars Perseverance Rover, 3D Model"
(NASA/JPL-Caltech). The viewer includes three.js (MIT license). See
[NOTICE](https://github.com/ctate7163/RPP/blob/main/NOTICE).

Until version 0.98 the package was called MPPP (Mars Photogrammetry Preprocessing Pipeline). Work folders made by
MPPP are read as they are.
