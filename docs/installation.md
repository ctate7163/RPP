# Installation

RPP needs Python 3.10 to 3.14 (3.10 to 3.13 for the station products). It runs on Windows, on 64-bit Linux, and on a Mac with
Apple silicon and macOS 14 or later. A GPU is optional.

If all you want is RPP's camera model for a frame, the base install without the pipeline is enough: see
[Just want a camera model?](camera-model.md).

!!! note "Which version"
    This documentation describes RPP 1.2.2. `rpp --version` prints the version you have;
    `pip install --upgrade rover-photogrammetry` updates it.

## Install

Install RPP into a conda environment of its own (Miniforge, Miniconda or Anaconda). The commands are the same in a
Windows Anaconda Prompt, PowerShell, and a Linux or macOS shell.

```bash
conda create -n rpp -c conda-forge python=3.12 -y
conda activate rpp
pip install "rover-photogrammetry[pipeline]"
rpp doctor
```

- The distribution is `rover-photogrammetry`, the import name `rover_photogrammetry`, and the command `rpp`.
- `[pipeline]` is what `rpp run` needs: torch and timm (masks), pycolmap 4.2, pyceres 2.6 and kornia (the
  alignment), matplotlib (plots). Without `[pipeline]`, the same command installs the part that reads and processes
  PDS products and writes camera models.
- `rpp doctor` reports what is installed, what is missing and which camera models are in use. Its last line names
  the next step. It exits with 1 while something `rpp run` needs is missing.
- To add a group later, name it alone: `pip install "rover-photogrammetry[stations]"` keeps the version you have and
  adds what the group needs.
- [PyPI's page](https://pypi.org/project/rover-photogrammetry/) shows which release is the newest. For the newest state
  of the repository, which can be ahead of it: `pip install "rover-photogrammetry[pipeline] @ git+https://github.com/ctate7163/RPP.git"`,
  or without git, with `https://github.com/ctate7163/RPP/archive/refs/heads/main.zip` as the address.
- Until version 1.2.0 the import name was `rpp`, which is also the name of another project on PyPI (a REAPER file
  parser). Since 1.2.2 both can be installed. In code written for earlier versions, `rpp` becomes `rover_photogrammetry` in the imports.
  Two batch files that an earlier version wrote into a block (`dense_reconstruct.bat`, `open_in_metashape.bat`) start the
  package by its old name: `rpp gui WORK` writes them again.

**GPU.** PyTorch is the largest download. For a CUDA build, install torch first with the command
<https://pytorch.org> gives for your system; pip then keeps the torch that is there. See also
[GPU on Windows](#gpu-on-windows).

## From the repository

Install from a clone to change the code or to run the notebooks.

```bash
conda create -n rpp -c conda-forge python=3.12 git -y
conda activate rpp
git clone --depth 1 https://github.com/ctate7163/RPP.git
cd RPP
pip install -e ".[all]"
rpp doctor
```

- `--depth 1` downloads the current files only instead of the whole history.
- `envs/rpp.yml` makes the same environment in one step: `conda env create -f envs/rpp.yml`, then
  `conda activate rpp` and `pip install -e .` in the clone.

## Data

No PDS data comes with the code. RPP downloads what it needs from the PDS Imaging Node:

- `rpp example fetch` downloads the example set (Rockytop, sols 461-464);
- `rpp pds fetch --sols FIRST LAST` downloads the products of other sols into `RPP_PDS`;
- the tests download two products when `RPP_TEST_FETCH=1` is set.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The two PDS products some tests read (a Navcam frame of sol 461 and a Mastcam-Z frame of sol 464, 19 MB) are not in
the repository. Set `RPP_TEST_FETCH=1` (`set RPP_TEST_FETCH=1` in a Windows prompt) once to download them from the
PDS into the user cache, or `RPP_TEST_DATA` to a folder that holds them; without them those tests are skipped.

## Optional dependency groups

The base install reads and processes PDS products. The other parts of the pipeline are optional groups in
`pyproject.toml`:

| group | packages | used for |
|---|---|---|
| `pipeline` | the groups `mask`, `sfm` and `plots` | PDS products to an aligned block: `rpp run` |
| `mask` | torch, timm, safetensors | mask inference |
| `sfm` | pycolmap 4.2, pyceres 2.6, torch, kornia | the COLMAP alignment; kornia for SIFT + LightGlue |
| `plots` | matplotlib, pillow | health and camera plots |
| `stations` | open3d, huggingface_hub, xatlas, wasmtime | station products and the viewer (`ibr` is the name of this group before 1.0) |
| `notebooks` | jupyterlab, matplotlib, pillow | the notebooks in `notebooks/` |
| `dev` | pytest, flake8, nbformat, pillow | tests and static checks |
| `docs` | mkdocs, mkdocs-material, mkdocstrings | this documentation site |
| `all` | pipeline, stations, notebooks, dev | everything except `docs` |

For example, `pip install "rover-photogrammetry[pipeline,stations]"` installs the pipeline and the station products.

## Models downloaded on first use

- The mask model (`rpp_mask_v6`, 125 MB) comes from Hugging Face,
  [`ctate7163/rpp-mask`](https://huggingface.co/ctate7163/rpp-mask), into the user cache. `rpp mask fetch`
  downloads it ahead of time, and `rpp mask list` shows which models are cached. `RPP_CACHE` overrides the
  location; `rpp mask install <file.safetensors>` installs it offline.
- The LightGlue weights (45 MB) are fetched by kornia the same way; `RPP_LIGHTGLUE_WEIGHTS` names a local file.

## Environment variables

| variable | meaning |
|---|---|
| `RPP_PDS` | the folder of PDS products (searched recursively) |
| `RPP_SCAPES` | where the block (WORK) folders are written |
| `RPP_GPU_PYTHON` | optional: the `python` of a CUDA pycolmap environment used for SIFT extraction and matching |
| `RPP_CACHE` | optional: the cache folder for the mask model and the waypoint table |
| `RPP_CMODS` | optional: another camera-model folder (missing files fall back to the package copies) |
| `COLMAP_BAT` | optional: the `COLMAP.bat` that `rpp align --gui` uses |

`rpp doctor` reports which of these are set, which dependencies are missing, and the state of the models and the
waypoint table.

## GPU on Windows

The pip `pycolmap` wheel for Windows is CPU-only, and the conda-forge CUDA build cannot be combined with the pip
`pyceres` that the bundle adjustment needs. Keep the main environment on the pip wheels and create
`envs/rpp_gpu.yml` for SIFT extraction and dense stereo; point `RPP_GPU_PYTHON` at its `python.exe` and extraction runs there as
a subprocess. LightGlue matching runs on the main environment's torch GPU when there is one.

## The GPU for station products

Station products (`rpp single-sites`, `rpp dense`) start with dense stereo, which COLMAP computes on an NVIDIA GPU
only. The pip `pycolmap` wheel has no CUDA, so RPP runs this step with the Python of a second environment:

```bash
conda env create -f https://raw.githubusercontent.com/ctate7163/RPP/main/envs/rpp_gpu.yml
```

Then tell RPP where its Python is: set `RPP_GPU_PYTHON` to that environment's `python.exe` (Windows) or `bin/python`
(Linux); `conda run -n rpp_gpu python -c "import sys; print(sys.executable)"` prints it. On Windows, an environment
named `rpp_gpu` beside RPP's own conda environment is found without the variable. RPP does not need to be installed
in that environment: it runs its own code there.

`rpp doctor` has a line `station products` that names the Python it will use and its pycolmap, or says that this
computer has none. The pipeline up to the aligned block (`rpp run`) does not need this.

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve                   # preview at http://127.0.0.1:8000
mkdocs build --strict          # what the docs workflow runs
```
