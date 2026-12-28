# Changelog

All notable changes to RPP from 1.0 on. The format follows [Keep a Changelog](https://keepachangelog.com/), and the
versions follow [Semantic Versioning](https://semver.org/): within 1.x the command line, the `rpp.pipeline`
functions, the camera-model file format and the names RPP writes into a work folder stay compatible. The one exception
is 1.2.2, from which on the package is imported as `rover_photogrammetry` and no longer as `rpp`. Parts marked
experimental in the documentation may change in a minor release.

Three versions before 1.2.2 are on PyPI: 1.0.6, 1.1.5 and 1.2.0. The diary of every development step between them is in the
repository as it was at version 1.2.0 ([`CHANGELOG.md`](https://github.com/ctate7163/RPP/blob/v1.2.0/CHANGELOG.md)), and so is the history
before 1.0 ([`docs/history/`](https://github.com/ctate7163/RPP/tree/v1.2.0/docs/history)).

## Unreleased

**Layer: documentation.**

- The software paper has a branch of its own, `joss-paper`. GitHub's zip file and a shallow clone are 43 MB smaller.

## 1.2.2 - RPP and its studies are two repositories; one skyline and one surface for a station (28 Dec 2026)

**`import rpp` no longer works: the package is imported as `rover_photogrammetry`.** The command is still `rpp`. In your own code change the
imports, for example `from rpp.pipeline import run_site` to `from rover_photogrammetry.pipeline import run_site`; `pip install -U` does not
say so. Two batch files that an earlier version wrote into a block (`dense_reconstruct.bat`, `open_in_metashape.bat`) start the package by
its old name; the first then goes on without the rover masks. `rpp gui WORK` writes them again. A saved copy of 1.2.0's tutorial notebook
installs the newest version and then stops at `rpp.notebook`: take the new one.

**Layers: core, station products, documentation and tests**, in this order below. The development steps in between were numbered 1.2.1 and
were not released.

No block is aligned again: with the shipped camera models and the default settings a block comes out as in 1.2.0. No mesh or depth map is
made again. The sky, the views and the full 3D model of a finished station are made again from what the station has
(`rpp single-sites --finish-made VERSION --fast`), and a few Mastcam-Z stations make their panoramas again.

*The repository*

- **The package's name in Python is `rover_photogrammetry`,** the name it has on PyPI. Until 1.2.0 it was `rpp`, which is another project's
  package there. The environment variables (`RPP_...`), the loggers, the settings and every name in a work folder stay as they were. There
  is no alias, because an alias would be the other project's name again.
- **RPP is the tool, and research has a repository of its own.** The authors' studies are not here any more: camera calibration, mask
  training, the reconstruction-error study, the site maps, the Curiosity block runner, the batch files and one-off scripts, and their
  tests. They make the camera models and the mask that RPP ships, and nobody needs them to use RPP. Their repository, `rpp-studies`, is not
  public. Up to 1.2.0 they can be read in this repository's history.
- **RPP never imports the studies.** Where they were installed, every `rpp` command loaded two of their files, so a fault in a study could stop
  RPP, and publishing a station started a command of theirs. `rpp calib`, `rpp zcam-states` and `rpp maps` are gone from the `rpp` command.
  Another package can add a step at two named places (`rover_photogrammetry.extra_steps`); a run that asks for a missing one says so at its
  start and no longer after the alignment.
- **The notes in the code, the station lists and the tests say what the code does and why.** Many had quoted the author's messages. No block and
  no station is made again for it: the new notes' stamps count as the earlier ones (`rover_photogrammetry.code_trace.SAME_CODE`).
- The extras `error`, `maps`, `rover` and `release` are gone; `all` is the pipeline, the station products, the notebooks and the tests.
- Gone as well: the logs from before 1.0 (`docs/history`), the check of a mission's waypoints over many blocks (`rover_photogrammetry.sfm.waypoint_check`) and
  a diagnosis of one station's wall (`rover_photogrammetry.ibr.wall_sources`).

*Core*

- **An alignment refuses a camera or rig file that says something it does not apply.** Every entry has a name in `rover_photogrammetry.calib.forms`; an
  unknown entry, a number under an unknown name and an unknown word for the rig's translation stop the run and are named. A term that
  is known and not applied yet (`NOT_APPLIED`: the entrance pupil) stops it too.
- **The Navcam rig can follow the Sun.** A rig file may hold Sun terms for its three angles, and one for the difference of the two
  cameras' temperatures; a block turns its rigs by them. No shipped file has them.
- **`rpp cmod build`:**
    - The file begins with the model in the form of JPL's `cmod` library, so mrcal and JPL's own reader open it. The PDS label group follows,
      as before.
    - A Navcam's CAHVORE is of the general type, with its linearity fitted: 0.12 px rms from RPP's camera and at most 1.5 px in the far
      corners, where it was 0.36 and 4.8.
    - The right Navcam stands at the mean of the two cameras' temperatures, as the calibration fits it. Mastcam-Z frames have the
      right eye's early principal point and the backlash state that the calibration found.
    - The comparison with the label's own model is made at far points, over the whole frame.
- `rpp cmods promote` and `rpp cmods ship` take the mast file along.
- **Stations that no tie point holds are named** in the health report (`loose_stations`): only their waypoints and label attitudes place them.
  The setting `connect_pieces` (off, experimental) looks for ties through far land and adjusts the block once more. In its trial two stops that
  had been cut off a whole block stood 0.39 degrees and 3.3 m from their places, and 0.15 degrees and 2.6 m after the step: better, and short of
  the 0.05 degrees that the trial asked for.
- `zcam_free_f_zooms` (none by default): a Mastcam-Z zoom with few images may refine its focal length. The shipped 26 mm model is 4 to 6 % too
  long.
- Two health limits are wider: a block fails below 0.4 % of points seen from more than one station (0.5 % before) and above 3 degrees of
  pointing scatter at the 95th percentile (2 before). The warnings are where they were.

*Station products* (experimental)

- **One skyline for a station** (`rover_photogrammetry.ibr.skyline`), from hand points, the step from sky to land in the frames, the horizon cast from orbital
  terrain and the measured surface close by. It replaces the rules that told sky from land by color, which had erased far hills. It needs
  the orbital terrain files; without them the older rules hold.
- **One sky.** Above the line the views show a smooth sky fitted to what the frames saw, never white; below it every pixel is as the frames
  colored it. Far land under a frame's glare follows its sky.
- **The full 3D model is one surface,** without a shell behind it: the near terrain as measured, and the far land sewn to its rim and cut
  along the skyline. What was sewn over ground nobody measured is counted in the model's record.
- **A station is checked before it is published** (`python -m rover_photogrammetry.ibr.gates`): sky over land, land the frames saw, both eyes, one line
  for all products, ground no frame saw, and the skyline's shape. A station that fails, or whose check breaks, keeps its public version, and the
  new one goes to a review list (`python -m rover_photogrammetry.ibr.review`).
- **A hill that the frames cut off** is taken from the Mastcam-Z panorama of the same spot where there is one, and the viewer says so.
- **`rpp ods-placed`:** Mastcam-Z frames that the alignment left out are placed at the station's position, and only their pointing is found.
- **The viewer** loads small copies of the 3D files (about half their size) and takes JPEG pictures in a headset; headsets and
  phones get 8192 px terrain pictures and color views. Stereo opens the colored rover at the Mastcam-Z stations.
- A run of named stations takes those and no others. A station takes the block of its own site.

*Documentation and tests*

- [`docs/cli.md`](https://github.com/ctate7163/RPP/blob/main/docs/cli.md) is made from the program: 8 of its commands and about 150 options had
  been missing. "Camera models and calibration" says how the shipped models were measured, and
  [How the code is organized](https://github.com/ctate7163/RPP/blob/main/docs/architecture.md) who made each shipped file. The pages
  on running the studies left with them.
- This changelog holds the released versions.
- **Corrected in the pages** after a review against the code: how the viewer's terrain is made since 1.1.3
  ([The 3D assets of a station](https://github.com/ctate7163/RPP/blob/main/docs/3d-assets.md)), how many views must agree on a depth, how many
  images the 26 mm and 100 mm models rest on (4 and 21), and which images RPP reads.
- `NOTICE` names all third-party software that the package holds, with Basis Universal's own notice, which had been missing since 1.1.
- Python 3.10 to 3.13; on 3.14 without the station products.
- A plain `pytest` passes in PyPI's source archive. The install check on macOS is a workflow of its own (`wheel-macos.yml`).

## 1.2.0 - a tutorial, an install that works as written, and the code's layers (23 Dec 2026)

A cleanup release on top of 1.1.5. No algorithm, setting, default or model changes, and no product already made has to
be made again. The faults that stopped a first download were fixed in 1.1.5 (below).

- **New: a tutorial**, `notebooks/van_zyl_tutorial.ipynb` and `docs/tutorial.md`: install, check, download from the
  PDS, align Van Zyl Overlook (sols 49-71), make the stop of sol 52 in 3D, open it in the viewer; one command each.
- **New: `%rpp` in notebooks** (`%load_ext rpp.notebook`): runs an `rpp` command in the notebook's own Python, shows
  its output as it comes, and raises when it fails, so that "Run All" stops there.
- **New: `rpp view DIR`** serves a local copy of the viewer to this computer's browser (`rpp.viewer.server`). It sets
  the types of the page's files itself: Windows often serves `.js` as plain text, which a browser does not run.
- **The layers are written down and tested:** `docs/architecture.md` (core, station products, studies; what each
  holds, which commands, where they touch) and `tests/test_layers.py`.
- **`rpp doctor` exits 0 when a run can work.** It returned 1 whenever `RPP_PDS` or `RPP_SCAPES` was unset, which
  is a fresh and complete install, and 0 with torch or pycolmap missing. It returns 1 when a pipeline package is
  missing or the camera models are not in form. Its last line always names the next step, and it says whether this
  computer can make station products (it asks the GPU Python for its pycolmap).
- **A first run without its data says what to download.** `rpp run rockytop_example` before `rpp example fetch`
  ended with "no processed images" from the alignment. It stops at the selection and names `rpp example fetch` and
  `rpp pds fetch`.
- **`rpp single-sites STATION` exits 1 when nothing was made** because the station's block is not aligned; it ended
  with 0. Runs with `--wait-for-blocks`, `--dry-run` or no station named are as before.
- **The example data has a release copy.** `rpp example fetch` takes it when the PDS cannot be reached. The address
  was in the code since October and never had a file. The release workflow now downloads the 44 products, checks
  them, attaches the zip to the GitHub release v1.2.0 and reads it back (job `example-data`, after the upload to
  PyPI). It is an asset of the release and not a release of its own, which Zenodo would archive as a version of RPP.
- **The documentation says one thing about the install:** `pip install "rover-photogrammetry[pipeline]"`, the release
  on PyPI. The address on GitHub is named as the newest state of the repository.
- **New test, in CI's quick job:** `tests/test_docs_commands.py`. Every `rpp ...` command in the README, the home
  page, the installation page, the quick start, the camera-model page and the tutorial must be one the command line
  accepts (a pasted line as it stands), and those pages and `CITATION.cff` must agree on which version is released.
- **CI's wheel job** runs `rpp doctor` on the wheel alone and the help of each command the README names.
- **`notebooks/van_zyl_ods_example.ipynb` finds its station again:** it asked for the station under the name it had
  before the rename (`Sol0052_S003D2046`) and stopped with a KeyError. A test now holds both notebooks to the station
  list.
- **No station key changes against 1.1.5.** A station step's key holds the command line's code (`rpp.code_trace`), so
  `rpp view` is added outside it (`rpp.viewer.server`); `tests/test_station_keys.py` holds it there.
- **Known: `rpp pds fetch` reaches sols up to about 650.** The PDS file server it reads was last filled in March 2023.
  Later sols are behind the PDS Atlas, which RPP does not read yet. The quick start says so and what to do.
- The camera tables are headed "Status in 1.2", the viewer page says 1.2.0, and `docs/roadmap.md` says what comes in
  1.2.1 and after it (the list headed "1.2: next" is headed "After 1.2").
- `rpp_studies.calibration.freeze.REQUIRED_VERSION` is "1.2" (the freeze driver runs on the package's own minor
  version; the freeze-4 chain does not use this driver and stays on its pinned 1.1.5 bundles).
- `VERSION_TAG` becomes `v1p2`, so a block processed on 1.2 writes `mppp_manifest_v1p2.json`; a block of 1.1 is found
  by its older manifest and reused when its configuration is the same, as at every minor version.

## 1.1.5 - one code line, a five-class rover mask, and downloads that work (23 Dec 2026)

The release of the December line: the code that the fourth
camera calibration and the station products of December run on, with the faults fixed that stopped a new user at the
first download. It is released before the fourth calibration is finished, so that the versions are complete; the
shipped camera models are still the post-freeze-3 set (pf3, 2 Dec 2026). The release before it on PyPI is 1.0.6.

**New since 1.1.4**

- The default mask, `rpp_mask_v6`, labels five classes (rover hardware, arm or mast, rover shadow, terrain, sky). The
  alignment keeps terrain and rover shadow and leaves out the rover and the sky (`masking.keep_classes`). A block
  aligned with an earlier default is processed and aligned again.
- Station products: no black holes in the sky, dark slabs of a frame's sky cleaned, far hills left alone, and holes
  in the terrain closed as the mast sees them. `mars2020_stations.json` says where each station is and which version
  made each of its products.
- Studies (a clone only): the freeze-4 deck-joint code and the lists of its blocks.

**Fixed for this release**

- **The example's Mastcam-Z files were never downloaded; web pages were saved in their place.** Every
  Mastcam-Z product was asked for in JPL's collection (`mars2020_mastcamz_ops_calibrated`). The products RPP uses
  are the instrument team's (names like `..._0340LMA01`), which the PDS keeps in
  `mars2020_mastcamz_sci_calibrated/data/<sol4>/rad/`. For a wrong address the server answers with its welcome
  page and no error, and that page was saved under the product's name: eight `.IMG` and eight `.xml` files of
  24,999 bytes in the example set, after which `rpp example fetch` said "example data in ...". Nothing that read
  them could work (`rpp cmod build`, `rpp run rockytop_example --zcam`). Found by the first practice run that
  downloaded instead of reading an archive already on disk (22 Dec 2026). Now:
    - the address follows the product's name (`rpp.pds.product_folder_url`: collection by producer letter,
      folder by product type), and `rpp pds fetch --cameras zcam` lists the instrument team's collection;
    - a web page is never saved as a product or a label (`rpp.pds.check_download`), and is not asked for twice;
    - a web page found on disk under a product's name is downloaded again (`rpp pds fetch`, `rpp example fetch`):
      whoever ran `rpp example fetch` before has sixteen of them, and the same command repairs the set;
    - `rpp example fetch` ends by checking that every file of the set begins with its PDS label, says how many
      it checked, and fails otherwise; `rpp example build` refuses to zip files that are not products;
    - reading such a file says what it is ("holds a web page ... download the product again").
  Tests: `tests/test_pds_addresses.py`, against a stand-in server that behaves as the real one does (the old
  stand-in answered every address with data, so no address was ever tested).
- **A product with its PDS4 label (`.xml`) beside it could not be read.** `rpp pds fetch` and `rpp example fetch`
  download every `.IMG` with its `.xml`. The reader then chose the PDS4 label, which RPP cannot use:
  `rpp cmod build`, `rpp process` and `rpp run` failed on freshly downloaded data ("no attribute 'IMAGE'"), while an
  archive of `.IMG` files alone worked. `rpp.labels.read_pds` now asks for the product's own attached label. Test:
  `tests/test_labels_pds4.py`.
- **The GPU environment with a pip-installed RPP.** The GPU Python was given the main environment's whole
  `site-packages` folder first on its path, so it imported that environment's pycolmap, which has no CUDA, in place
  of its own: GPU feature extraction and the dense step stopped with "has no CUDA". From a checkout it worked,
  which is how every run so far was made. The GPU Python now loads this `rpp` alone (`rpp.sfm.gpu._BOOT`). Test:
  `tests/test_gpu_python.py`.
- **`rpp example fetch` says why it failed.** With the PDS out of reach it fell back to a release copy that does not
  exist (HTTP 404) and ended in a traceback. It now prints what was tried and why each try failed, and exits 1.
  `rpp pds fetch` names the files that failed, and says that running it again goes on.
- **The tests that read real PDS products run again.** About 50 tests need one Navcam and one Mastcam-Z product
  (`RPP_TEST_FETCH=1`). Neither could be fetched: the Mastcam-Z one was asked for at the wrong address (above), and
  the Navcam one was a copy from the mission's own server that the PDS never had. Those tests were skipped on every
  machine, GitHub's included, without a failed run. The Navcam product is now one of the example set
  (`..._NCAM13461_0A0195J01`), and the test workflow stops when the two cannot be had (five rounds, because the PDS
  server can be slow; the files are kept between runs).
    - Nine tests failed when they ran: seven held numbers from before 1.0.1 and 1.0.2 (the Sun-distance term, the
      16-bit scale 1.76e5, the Navcam eyes' own factors), one reached for the default mask model, and one held the
      wrong address. None was a fault of the processing: with those settings set back, today's code gives the 2025
      pipeline's pixels to one count (`tests/test_legacy_regression.py`). The references of the new Navcam product
      and of the PDS's Mastcam-Z product were made with that pipeline itself, from the repository's history; it gave
      the two references stored before bit for bit.
- **Known: two calibrations of Mastcam-Z go by one file name.** The PDS Imaging Node serves the instrument team's
  products of these sols as calibrated in 2022 (V3.0, release 0003). An archive filled later can hold the same name
  as calibrated in 2024 (V6.0, release 0006). On the example's test frame the two differ by 0.6 % in radiance (median;
  blue 1.6 %, 1st to 99th percentile -4 to +2 %); the camera models are the same. The label's `PRODUCT_VERSION_ID` says
  which one a file is.
- **A station step's key holds the command line's code** (`rpp.code_trace`), so a changed help text would make every
  station again. New test, in the workflow's quick job: `tests/test_station_keys.py`. No station key changes in this
  release but those of steps that read a PDS product themselves (`rpp/labels.py`).
- `tests/test_joss_figures.py` no longer reads the computer's own RPV stations.
- **Documentation.** The masks page, the README and the home page described `rpp_mask_v5` as the default and the sky
  as kept. The status page said PyPI had 1.1.2, and `CITATION.cff` named it; 1.1.2 was never published.

**Known, and fixed in 1.2.0:** `rpp doctor` returns 1 while `RPP_PDS` or `RPP_SCAPES` is unset, although the example
needs neither; `rpp run` on a site without its data ends with "no processed images" instead of naming the download;
`notebooks/van_zyl_ods_example.ipynb` asks for its station under an old name.

## 1.0.7 to 1.1.4 - development versions, not released (24 November to 16 December 2026)

What else is new for someone who comes from 1.0.6. Only the main changes are named.

*Core*

- **`rpp cmod build PRODUCT.IMG`** writes RPP's camera model of one Navcam, Hazcam or Mastcam-Z image to a text file, from the calibration and
  the mast's angles. It runs on the base install.
- **The package ships the camera models measured after the third calibration freeze:** the Navcams and Hazcams with their stereo rigs,
  Mastcam-Z at 26, 34, 48, 63, 79, 100 and 110 mm, and the mast. A block made with the older models is aligned again.
- **WATSON** has a white balance and a brightness scale of its own. Pixels cut at the 16-bit top count as saturated.
- **The opposition effect** (terrain is brighter with the Sun behind the camera) can be taken out of the images. It is off by default and each
  image records what was done, so that it can be undone.
- `outlier_thresholds {"keep": [...]}` keeps named frames through the outlier tests, and `zcam_line_skip` leaves a sequence off the focus lines.
- The health report's warning limits come from 28 aligned blocks, so that a good block passes.
- **The rover-deck block** (`rover_deck`): frames that look at the rover's deck on many sols, aligned at once in the rover's own frame.

*Station products* (experimental)

- The measured terrain reaches 40 m and fades into the horizon (20 m before).
- A fused point that two cameras see through is dropped before the mesh. `rpp mesh` stops when the dense cloud is empty.
- Every full 3D model is checked, and it carries the measured surface's normals.
- Pictures of range, normals, incidence, emission and phase for every frame, and the full 3D model seen through every frame's camera.
- `rpp single-sites --finish-made VERSION` makes the finishing steps of finished stations again and leaves their meshes alone.
- The horizon a station should see, cast through the orbital terrain model.
- The hosted viewer counts visits without cookies, and not at all when the browser asks not to be tracked. A local copy counts nothing.

## 1.0.6 (22 November 2026)

The first version on PyPI: Navcam, Hazcam and Mastcam-Z images from the PDS to a processed block, a bundle-adjusted alignment on the mission's
waypoints, exports to COLMAP, Metashape and Nerfstudio, and experimental 3D products of a rover stop.
