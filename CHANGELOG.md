# Changelog

All notable changes to RPP from 1.0 on. The format follows [Keep a Changelog](https://keepachangelog.com/), and the
versions follow [Semantic Versioning](https://semver.org/): within 1.x the command line, the `rpp.pipeline`
functions, the camera-model file format and the names RPP writes into a work folder stay compatible. The one exception
is 1.2.2, from which on the package is imported as `rover_photogrammetry` and no longer as `rpp`. Parts marked
experimental in the documentation may change in a minor release.

The development history before 1.0 is in the repository as it was at version 1.2.0:
[`docs/history/`](https://github.com/ctate7163/RPP/tree/v1.2.0/docs/history).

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

The release of the December line (the entries 1.1.5.dev24 to dev35 below, on 1.1.4.dev23): the code that the fourth
camera calibration and the station products of December run on, with the faults fixed that stopped a new user at the
first download. It is released before the fourth calibration is finished, so that the versions are complete; the
shipped camera models are still the post-freeze-3 set (pf3, 2 Dec 2026). The release before it on PyPI is 1.0.6.

**New since 1.1.4** (details in the development entries below)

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

## 1.1.5.dev35 - one code line: the RPV line and the freeze-4 line merged (22 Dec 2026)

Christian, 21 Dec 2026: "Go with the recommended methods" (the 1.2.0 build list, row 0: one code line on GitHub,
the base of the split into core, station products and studies).

- **Merged:** the RPV line (dev24 bundle f, `12d218a2`) into the freeze-4 line (dev34, `85b923cc`). They split at
  dev24 bundle d. The freeze-4 line's `rpp.ibr.sky` and its two sky tests were byte-identical to bundle e's, so the
  merge takes bundle f's three files; nothing else conflicted but this file.
- **No product change against either line:** `src/rpp/ibr` is bundle f's (the RPV runners' code) but for two
  words in comments of `sky.py` (below), and `src/rpp` outside `ibr` is identical to dev34's except this version
  number. Against dev30 (the freeze-4 ECAM
  alignments and joints) the only other differences are dev31-34's figure code in `rpp_studies.paper` and
  `rpp_studies.calibration.fiducials` (`RPP_VF_POINTS`, one VF style). No setting, default, model or rule changed:
  run keys and processing keys are the same.
- **New: `src/rpp_studies/calibration/f4_deck_v1`**, the freeze-4 deck-joint code as the f4 queue runs it from
  `D:\rover_blocks\_transfer\f4_deck_v1`, copied byte for byte (41 files; `SNAPSHOT.json` has each file's SHA-256,
  `tests/test_f4_deck_snapshot.py` holds the copy to it). It was in no repository before. Its package imports
  `mppp.*` through its own shim and has British spellings; `test_rename` and `test_spelling` leave that one folder
  out, and it is ported when the deck joint moves into `rpp_studies.calibration` after freeze 4. Four data files
  (19.7 MB) stay on the PC, recorded by checksum.
- **CI's quick tests pass again.** Both lines had been failing two of them: `test_spelling` since bundle e
  ("grey" in two comments of `rpp/ibr/sky.py`, in this file and in `test_sky_holes.py`; since dev32 "metres" in a
  `joss_figures` docstring), and `test_rename` since dev32 (`rpp_studies.calibration.fiducials` read
  `RPP_VF_POINTS` with `os.environ.get`; it goes through `rpp.env` now). Text only: no name, key, print or
  `SKY_VERSION` changes. Christian's own words "to fix the grey rover", quoted in the station list, stay as he
  wrote them, so `single_sites.json` is byte for byte the runners' file.
- Not for the runners: the RPV queue stays on bundle f and the freeze-4 chain on its pinned bundles.

## 1.1.5.dev34 - the paper's figures 3 and 4 from Rockytop and Sol0518_Z34; Rockytop view 5 m north (21 Dec 2026)

- `paper/figure3.png` is now `joss_figure3c_block_rockytop.png` (was 3b, Van Zyl Overlook) and `paper/figure4.png`
  `joss_figure4b_station_sol0518_z34.png` (was 4c, Sol0052); the captions in `paper/paper.md` are not changed.
- Rockytop: panels C and D moved 5 m north (`view_shift_m`), the terrain shown to 56 m (`rmax_m`).
- `_rpv_station_mesh`: the figure block's station record is the same station's (it could take another label's).

## 1.1.5.dev33 - Rockytop view pitched up further; figure 4b is Sol0518_Z34; one VF style (21 Dec 2026)

- `joss_figure3c_block_rockytop`: the orthographic view pitched up 5 degrees (was 3).
- `joss_figure4b`: the Sol0518_Z34 Mastcam-Z RPV station replaces Sol0461 (`joss_figure4b_station_sol0518_z34.png`).
- `joss_figure4d_station_sol1454_bell_island.png`: the Bell Island station (Sol1454) added to the JOSS examples.
- Deck fiducial figures: new VFs are drawn like the others (no "new" style); the note names the f4 selection file when
  `RPP_VF_POINTS` points at one.

## 1.1.5.dev32 - JOSS figure 3 on the RPV products; orthographic Rockytop view; f4 VFs in the deck figure (21 Dec 2026)

- `joss_figures`: the RPV stations (`--rpv-stations`, `RPP_RPV_STATIONS`, default `D:\rover_stations`) come first for
  the figure 3 meshes (moved into the figure's block by the two station records) and the figure 4 station models.
- Figure 3: smaller camera dots (5 and 3), the rendered views softened by a Gaussian of 0.8 px.
- `joss_figure3c_block_rockytop`: orthographic views C and D (`View(..., ortho=m_per_px)`, `ortho_view`): pitched up
  3 degrees, about the perspective view's field of view, the top edge meeting the ground 46 m out; a 10 m scale bar.
- `fiducials.load_vf_points`: `RPP_VF_POINTS` may name an f4 VF selection (`vf_selected_f4.json`); its round-4 points
  (target corners, marked features) are drawn as new.

## 1.1.5.dev31 - a fourth deck fiducial frame in make_figures (21 Dec 2026)

- `paper_figures`: `--deck-frame-sol31` (default `RPP_DECK_FRAME_SOL31` or
  `NLF_0031_0669701705_000RAD_N0031044NCAM00600_0A00LLJ03`, sol 31, full resolution, left eye): the deck fiducial
  figures `deck_fiducials_label_vs_constrained_sol0031_<tag>.png` and `deck_fiducials_and_vfs_sol0031_<tag>.png`
  (Christian, 21 Dec 2026).

## 1.1.5.dev30 - make_figures reads pf3's blocks and 34 mm joint (18 Dec 2026)

Christian, 18 Dec 2026: "Please update the make_figures.bat. Does this use the final pf3 values?"

- `make_figures.bat`: the blocks come from `RPP_FIG_ROOT`, default the freeze root (`RPP_FREEZE_ROOT`, else
  `D:\rover_blocks_f3`), not `RPP_SCAPES`. Since 16 Dec `D:\rover_blocks` holds the f4 alignments, so the block
  table, LMST and station maps saw one finished block. The 34 mm rig-trend figure takes the promoted 34 mm joint
  (`calib_sources --get zcam34`, pf3 `Z034_held`, 20 blocks) instead of the newest `zcam34_calibration_*`
  (20 Oct, before freeze 3).
- `fit.wls_tau`: the too-few-rows result has `Q2` and `dof` like a fit; `fit_rig_drift` makes no hinge from such
  fits. `paper_figures` skips the rig drift refit with fewer than 8 rig epochs instead of stopping
  (`KeyError: 'Q2'` stopped every later figure). Test `tests/test_rig_drift_few_blocks.py`.

## 1.1.5.dev29 - La Orotava 383-397, Pico Turquino Large on the ecam list (18 Dec 2026)

Christian, 18 Dec 2026: "for la_orotava_crater make it 383-397. Put pico_turquino_large on the ecam list." and "add
bright_angle_large too".

- `la_orotava_crater`: sols 383-397 (was 384-385): 11 waypoints over 1,219 m (was 2 over 14 m), rover sites 13-18 -
  the drive north from Chal Rocks to the delta. The widest block on the list; matched by prior-overlap pairs, as
  `delta_front_huge`. The work folder becomes `mars2020_sol_0383_la_orotava_crater` (a new alignment).
- `ecam_consensus`: `bright_angle_large` (sols 1175-1220) and `pico_turquino_large` (sols 1303-1321) added, in sol
  order: twelve blocks.

## 1.1.5.dev28 - the ecam consensus list for freeze 4 (18 Dec 2026)

Christian, 18 Dec 2026: "on the ecam concensus list add Olifants_huge from 1815 to 1889. Repalce seitah_north_large,
issole_seitah_south, artuby_ridge on that list with seitah huge. Replace threeforks_large, delta_front_ascent with
delta_front_huge." and "add hippo pools huge that include marble mountain plus sol 1947."

- `ecam_consensus` is now ten blocks: `van_zyl_overlook_huge`, `seitah_huge`, `la_orotava_crater`, `delta_front_huge`,
  `belva_crater_large`, `bell_island_large`, `taylorfjellet_large`, `origny_large`, `olifants_huge`,
  `hippo_pools_huge`.
- `olifants_huge` (sols 1815-1889, 27 waypoints over 181 m) is the site that was `vingeanne_huge`; no block of it had
  been aligned.
- New site `hippo_pools_huge`: sols 1947-2022 (Hippo Pools, Marble Mountain, the sols between and the drive in on sol
  1947), 16 waypoints over 336 m. It takes `hippo_pools`' place on the list.
- pf3's twelve blocks are kept as the group `ecam_consensus_pf3`; `rpp_studies.paper.paper_figures` takes that group
  by default (paper 2 is on pf3). The pf3 joints name their blocks in a file and are not affected.
- `navcam_baseline` and `hazcam_consensus` are unchanged.

## 1.1.5.dev27 - Van Zyl Overlook Huge and Seitah Huge enlarged (18 Dec 2026)

Christian, 18 Dec 2026: "for van zyl huge block, add 355 to 380 and from landing to sol 128. Seitah huge should
include artuby ridge and everything inbetween."

- `van_zyl_overlook_huge`: sols 0-128 and 355-380 (was 9-12, 15-99, 361-378): 50 waypoints over 731 m (was 26 over
  108 m), rover sites 3, 4, 9, 10, 11, 12. Seitah Overlook (sols 113-125) is now inside it. The two waypoints left out
  on 23 Oct (S003D0008, S003D0110) stay out. The work folder keeps its name (`mars2020_sol_0009_...`): the first visit
  still starts at sol 9.
- `seitah_huge`: sols 173-349 (was 201-340): Artuby Ridge, Rochette, Citadelle and the Seitah campaign between, 34
  waypoints over 403 m (was 20 over 193 m), rover sites 6-9. The sol 340 waypoint S009D1064 is no longer left out.
  The work folder keeps its name (`mars2020_sol_0201_seitah_huge`).
- Neither block is aligned by this change. Blocks of these sites aligned before (freeze 3's, the 17 Dec freeze 4 test
  of Van Zyl Overlook Huge) hold the old sol ranges.

## 1.1.5.dev26 - sky holes (17 Dec 2026)

- The sky-hole fix of 1.1.5.dev24 bundle e (the RPV line): `rpp.ibr.ods.SKY_FIT_RANGE` (the render's skyline fit
  stays within the brightness of the sky it was fitted to), `rpp.ibr.sky.clean_sky` fills sky rendered as 0 with the
  smooth sky, `zero_sky_deg2` in the clean-sky record, `SKY_VERSION` 8. Belva Sol0797's black ellipse, Sol0805_Z34,
  Sol0181_Z34.
- The dark-slab rule (`rpp.ibr.sky.DARK_SLAB`, Belva Sol0797 az 280) and Sol0362 made again for Sol0369_Z34's
  rover, as in 1.1.5.dev24 bundle e.

## 1.1.5.dev25 - mask v6.6b as `rpp_mask_v6`, the SfM keeps rover shadows and leaves out the sky (17 Dec 2026)

- **`rpp_mask_v6` is mask v6.6b, five classes, and the default** (Christian, 17 Dec 2026: "integrate mask_v6.6 into
  RPP and putting it on HG"; "replace the rpp_mask_v6 currently on there"). The model labels hardware, boom, rover
  shadow, terrain and sky; it started from v5.2 and keeps v5.2's keep/mask answer (IoU 0.9794 against 0.9796 on
  797 held-out Navcam and Mastcam-Z frames). It was trained with per-pixel geometry inputs, which did not help, and
  ships without them. The file replaces the v6.4 file under the same name on Hugging Face (new SHA-256 `5c683d03...`;
  the old one is recorded under `replaces` in `models.json`). Its release card is
  `scripts/dev/mask/convnext_tiny_s4_seg_20261216_v6p6b.json`; `docs/hf_model_card.md` is rewritten around the
  classes. `freeze.DEFAULT_MASK` and `train_mask.DEFAULT_BASELINE` follow the default.
- **`masking.keep_classes`** (default `["terrain", "rover_shadow"]`; Christian, 17 Dec: "Include rover shadows in the
  SfM alignments so that it has more terrain to work with"; 16 Dec: the SfM leaves out the sky): for a multi-class
  model, the include probability every step thresholds (`masks/`, `masks_tight/`, `masks_prob/`) is the summed
  softmax of these classes. Hardware and boom are always masked; null is the model's keep side (terrain + sky, the
  binary rule, bit for bit). Binary models ignore it. `rpp.mask.infer.predict_probability(keep=...)`.
- **Class maps:** each processed image of a multi-class model gets `processed/masks_multiclass/<stem>.png` (codes 0
  no data, 1 hardware, 2 boom, 3 rover shadow, 4 terrain, 5 sky), carried through padding and undistortion (nearest)
  and linked into the COLMAP project's `masks_multiclass/` (`export.write_mask_classes`, default on).
- **Run keys:** `rpp_mask_v6` hashes as its alias `rpp_mask_v6p6b`, so a block aligned with v6.4 under the name
  `rpp_mask_v6` is not taken for one aligned with v6.6b. Every block processed on this code is processed and
  aligned again (new model, new mask rule).
- **Not for RPV yet:** the station code takes a block's `masks_tight/`, which now leaves out the sky; the RPV runs
  stay on dev24 bundle d until the panorama steps read the class maps (plan of 17 Dec, step 7).
- Launchers (`D:\rover_blocks\_transfer\dev25`): `upload_mask_v6p6b_v1.cmd [dry]` (export, cache, upload, verify),
  `mask_v6p6b_install_v1.py`, `block_check_f4_v1.py`; `align_van_zyl_huge_f4_v1.cmd` (freeze 4's first block).

## 1.1.5.dev24 bundle f - the dark-slab rule leaves far hills in the haze (20 Dec 2026)

Christian, 20 Dec: "Fix this sky line effect in van zyl", "seitah overlook has the same issue", "all of the dev24 rpv
sites have this issue", Sol2022.

- `rpp.ibr.sky._dark_slabs` (bundle e) took hazy far hills for slabs of a frame's sky - they are sky-colored and smooth
  too - and the display step painted them with sky in ragged blocks: Van Zyl Sol0052 az 150-240, Seitah Overlook
  Sol0116 az 180-262, a rectangle on Hippo Pools Sol2022's hill at az 290.
- Now (`SKY_VERSION` 9): a piece as dark as far land (mean 0.26 log under the smooth sky) that rises no more than 6 deg
  over the measured land is a hill; a piece under 0.5 deg2 is no slab; the slab's growth and reach never enter far
  land (0.26 log darker than the sky, at least 2.5 deg thick, standing on the measured land).
- On the stations' own eyes: land 0.26 log darker than the sky painted over - Sol0052 142 -> 0 deg2, Sol2022 34 -> 0,
  Sol0116's two blocks gone; Belva Sol0797's slabs still cleaned (1,028 of bundle e's 1,054 deg2; about 22 deg2 of
  slab foot stays); Bell Island Sol1454 unchanged.  New record `dark_slab_as_dark_as_land_deg2`.
- Only `rpp/ibr/sky.py` changes (not in the stations' code key): meshes, depth maps and panoramas stand; each station's
  display step is made again (the sky found again, the views toned, the model's textures and the upload).

## 1.1.5.dev24 bundle e - sky holes, dark slabs, Sol0362 made again (17 Dec 2026)

- **Dark slabs of a frame's sky on the ridge are cleaned** (Christian, 17 Dec 2026: "fix the belva blemish at the 280
  az skyline"). Sol0797's gray slabs at az 280-310 reach 11 deg over a ridge measured to 4-5 deg; their sharp edges
  set the render's sky weight, so the clean sky never reached them. `rpp.ibr.sky.DARK_SLAB`: darker than the smooth
  sky, sky-colored (red/blue within 0.17 of the sky's), untextured, on no measured surface, rising 3 deg or more above
  the measured land, in columns where the measured land reaches the horizon; then 2 deg further through sky-colored
  pixels at least 1 deg above the land. On the stations' own eyes: Sol0797 1,050 deg2, Van Zyl Sol0052 280 deg2 (its
  gray floater at az 43-56; the hills kept), Bell Island Sol1454 0. Record `dark_slab_deg2`; `land_painted_deg2`
  leaves the slabs out. Not fixed: the white streaks on Sol0797's ridge crest at az 268-285 are the terrain's own
  texture (overexposed sky projected on the mesh).
- **Sol0362 (Chal Rocks, S011D0108) is made again** with the two Navcam pairs of sol 363 (Christian: "Queue the
  Sol0363 ncam and Sol0369_Z34 to fix the grey rover"): `no_navcam` is off, so Sol0369_Z34 copies its rover part.

### Earlier in bundle e: sky holes

- **No black holes in the sky** (Christian, 17 Dec 2026, Belva Sol0797: a black ellipse high in the sky; Rochette
  Sol0181_Z34's dark crescent). Where the frames saw only a low band of sky in some azimuths, the render's skyline fit
  (a cubic in elevation with three azimuth harmonics) fell through 0 below its hold elevation: Sol0797's 16-bit left
  eye was exactly 0 over 1,173 deg2 at el 37-54, az 245-336; Sol0805_Z34 over 16,154 deg2 (all of the sky above
  29 deg); Sol0181_Z34 over 875 deg2 at el 30-45. The clean-sky step read 0 as nothing rendered and left it black.
  - `rpp.ibr.ods.SKY_FIT_RANGE`: the fit stays, per channel, between its samples' 1st percentile less 0.1 and their
    99.9th percentile plus 0.1 (log1p units); inside that range it is as it was.
  - `rpp.ibr.sky.clean_sky`: a 0 pixel where the clean sky reaches takes the smooth sky in full. An eye with no 0
    pixel there is cleaned exactly as before. On the three stations' own eyes: 0 deg2 left at 0.
  - The clean-sky record has `zero_sky_deg2` (warned above 1 deg2); `SKY_VERSION` 8, so the display step makes a
    finished station's views again from its 16-bit panoramas (no rendering).

## 1.1.5.dev24 - the first build of 1.1.5 (plan of 16 Dec 2026, step 1)

- **The default mask is `rpp_mask_v5` (v5.2) again** (plan: "default mask back to v5.2 until a model beats it").
  `rpp_mask_v6` is not on Hugging Face (a launcher that named no mask stopped on it, 15 Dec), and on 16 Dec neither
  the lookup prior nor the geometry models beat v5.2 on the 797 held-out frames. The realignment and freeze 4 use
  v5.2. By design a block or station processed under 1.1.3-1.1.4's default (v6) is keyed again: a station's
  panorama step (`ods`) is made again once on this code; its mesh and depth maps stand. A block that named
  `rpp_mask_v5` (freeze 3's) keeps its key.
- **`mars2020_stations.json`** beside `panos.json` at every publish (`rpp.ibr.stations_file`; Christian, 15 Dec):
  each station's mission waypoint (site, drive, sol, lon, lat, elevation, rover attitude, odometry; exact or the
  site's nearest drive), the block its 3D model was made from, and when and with which RPP its products were made,
  step by step. Indented, short lists on one line, without the pre-1.0 version key. Every writer of the list
  (publish, Hugging Face, unpublish, viewer-only, the rover-texture swap) writes both files. The page reads
  `mars2020_stations.json`, and `panos.json` when a host has none (kept for one release). Not in the stations' code
  key.
- **Tests see the package, not the PC** (14 Dec: 8 of 1614 failed on the PC snapshot, none from the code): conftest
  takes away `RPP_CMODS` and `RPP_GPU_PY` before rpp is imported, moves `%LOCALAPPDATA%` (its `gpu_python.txt`) to
  a scratch folder with `RPP_CACHE` pinned to the user cache, and hides the conda envs folder's GPU environment; the
  ImageNet-weights test ignores the PC's checkpoint folders. Only tests changed: no station step is keyed again.
- The before / after station check (`scripts/dev/one_surface/one_surface_check.py`) fails closed: a station named
  but not found, or whose check failed, is named, and the verdict says FAILED, or NO BEFORE-RECORDS, instead of
  "nothing worse" (15 Dec: Taylorfjellet's five stations had no before-records and the verdict said nothing worse).
- From the 15 Dec patch: Butler Landing's first station (S001D0052) is made without the rover mask; the Taylorfjellet
  ZCAM09700 pairs 0810843657 / 0810843614 are excluded; the roadmap's state of 15 Dec and the arm / wheel fit item.
- The spelling test keeps the JOSS template's "Acknowledgements" heading (paper/paper.md, 15 Dec); `rpp.ibr.hf`
  lost an unused import.
- Bundle b (16 Dec, after the review of the first bundle): the test setup set `RPP_CACHE` and `%LOCALAPPDATA%`
  twice and left two scratch folders behind - once now, and the folder is removed when the run ends; the viewer
  page's own date (`RPV_PAGE`) is 16 Dec; `rpp.mask.hub.export_safetensors` refuses a checkpoint whose card says
  `"experimental": true` (`allow_experimental=True` exports it), and a test holds that no released or default mask
  model takes a geometry input or is experimental (Christian, 16 Dec, on mask v6.6: "make sure it does not ship in
  the next release").

**Bundle c (16 Dec, 13:30; Christian: "Bell island still has a sky terrain confusion for the East high standing
horizon").** The display step's bright-sky rule (`rpp.ibr.sky.station_sky`, 1 Dec: a pixel brighter than the smooth
sky, over no measured surface, is sky whatever the weight says) painted sunlit far land with sky where the land stands
high: at Sol1454 272 deg2 of far land under the sky model's own land top, east of the mast (the land rises to 15-19
deg there, the smooth sky at that height is darker than the slope).  The 16-bit eye and the sky model were right.  The
rule now leaves textured pixels alone (`textured_share`: the share of pixels with fine detail around a pixel; sky has
none, a slab's edge is one step and stays under the limit).  Sol1454 from its own files: 272 -> 0 deg2 of far land
painted, 92 % of the sky that only this rule cleaned is still cleaned.  `SKY_VERSION` 7: every station's display
step is made again.  Checked on Sol1454 only; the stations the rule was made for (Sol1968_Z34, Sol0461) are in the
synthetic tests, not rerun on their files.

**Bundle d (16 Dec, 13:30; Christian: "build the fix to the holes and black textures without adding spikes or other
problems").** Sol0116's black streak is an open hole in the full-3D terrain (1.5 x 3.3 m on the wheel tracks, 9 m
out): `station_mesh.close_holes` left a rim open when it was not one simple loop, and a fan over a rim far from flat
does not cover its gap from the mast.  After the fans, every rim inside the radius is now closed as the mast sees it
(`close_holes_in_view`: the rim's vertices triangulated on a plane across the line of sight, a triangle kept only
where the mast still sees nothing through it; then the gaps left between rims the same way).  Rim vertices only: no
vertex is made.  Sol0116's own mesh, from the mast between 3 and 30 deg below the horizon: 61.9 -> 16.5 deg2 open,
holes over 0.5 deg2 35 -> 9, the streak 89 % closed; 807 triangles, 25.8 m2, longest edge 5.2 m.  Not closed: rims
under the mast (the rover), openings wider than 12 m or spread over more than 60 deg.  Sol0116 is named "Seitah
Overlook" (Christian: few Mastcam-Z frames there).  Checked on Sol0116 only.

## 1.1.4.dev23 - no product change

- CI: `rpp.code_trace` and `rpp/__init__.py` read `RPP_CODE_TRACE_DIR` through `rpp.env` (test_rename); American
  spelling in `rpp.ibr.pair_depth` (test_spelling). Both came in today (dev18, dev22).

## 1.1.4.dev22

- **A station step is made again only when the code it ran changed** (Christian, 14 Dec 2026: speed up RPV "without
  making anything worse"). The mesh, depthmaps and ods steps were keyed on one hash of every `rpp.ibr` source
  (`single_sites.code_hash`): any change - a comment, the sway videos, a check of finished pictures - made every mesh
  and panorama again. Now each step's process (and its worker processes) records the package code it runs
  (`rpp.code_trace`, `sys.monitoring`: one call per code object; `RPP_CODE_TRACE_DIR`), the record goes into
  `step_<name>.json` ("traced"), and the step's key is made from that code in the current sources: the functions that
  ran (their syntax trees - comments, docstrings, blank lines do not count), every import of the modules that ran, the
  module- and class-level assignments those functions read (through other constants too), every other module-level
  statement, and the data files `code_hash` covers. The files with their own stamps stay out (`NOT_IN_CODE_KEY`).
  Records made before dev22 have no trace and are keyed as before, so each station is made once more and keeps its
  trace from then on. On a traced real mesh / depthmaps / ods run (the saved-block test): changing the sway's CRF, the
  arm-fit switch, a comment or whitespace leaves the key; changing `ods.GAIN_RANGE`, `raycast.DEPTH_LINEAR_MAX_M` or
  the units text written into the maps changes it. Off: `single_sites.TRACE_KEYS = False`.
- The station's terrain part copies the full 3D (scape) part's `.jpg` and `_16.png` (the same texture) instead of
  encoding them again (`station_mesh.write_part(texture_of=...)`; byte-identical, about half a minute a station). The
  file is still written, so the disk use is the same.

## 1.1.4.dev21

- The two-sided arm fit's outline is ray cast (`rover_fit.cast_silhouette`, link by link: the rays are moved by each
  link's motion, the triangles are not rebuilt), and `rover_fit.pose_silhouette` draws the whole posed model. dev19-20
  filled all the triangles in one OpenCV call, which cancels where triangles overlap: the arm came out as a net with
  holes, 12-21 % of the hardware near it looked uncovered at Sol0502, Sol0052 and Sol0474 whatever the joints did, and
  no fit was taken (the synthetic test passed only because its masks were drawn the same way). On solid ray-cast masks
  with known joint errors the fit now cuts the arm's outside share 0.66 to 0.21 % and 0.48 to 0.07 %, the uncovered
  0.58 to 0.28 % and 0.81 to 0.25 % (three frames, 35 s). Work at 640 px, at most 8 frames (`ARM_FILL_MAX_FRAMES`).
  Still OFF by default (`ARM_FILL`) until the stations' overlays are checked.

## 1.1.4.dev20

- `maps/<image>.npz` range is float16 again (dev18 made it float32): float32 nearly doubled every per-frame maps file
  (6.8 to 12.4 MB on a 1648 x 1200 Mastcam-Z frame). The depth plane is float32 and gives the exact range; the depth
  pictures (and `_depth_16.png`) are made from the cast's float32 values, so they keep their precision. The file's
  `units` say so.
- The two-sided arm fit of dev19 is OFF by default (`rover_fit.ARM_FILL = False`, with dev18's prior 0.5; its own prior
  `ARM_JOINT_PRIOR_PX2_FILL` 0.02) until Christian has seen the before / after overlays: this bundle can go to the RPV
  runners without changing their stations' 3D products.

## 1.1.4.dev19

- **Rover fit: the arm's joints are fitted to both sides of the mask** (Christian, 14 Dec 2026, NLF_0502's rover mask:
  "two parts on the drill need to come out a little to match the images ... an offset that is probably in the arm
  placement"). The joint fit only costed arm points standing out against terrain, so nothing pulled the model out
  where the frame shows arm hardware it does not cover (Sol0502's fit: 0.04 % of the arm's points outside, "not enough
  better", while the mask showed uncovered drill hardware). `rover_fit.fit_arm_joints` now also costs the mask's
  hardware within `ARM_FILL_BAND_PX` (24) of the arm's outline that the rest of the model does not cover, by its
  distance to the posed arm's outline (`_ArmFill`, the arm's triangles drawn; `ARM_FILL`). The prior's weight
  `ARM_JOINT_PRIOR_PX2` is 0.02 (was 0.5): the data term is a mean over every arm point, and 0.5 held a 1.5 degree joint
  error in place. On masks drawn from the model with known joint errors (three Navcam-like views) the arm's outline
  mismatch falls by about two thirds (outside 0.83 to 0.33 %, uncovered 1.44 to 0.46 %); the old fit moved nothing.
  Not yet checked on real stations: `arm_fit_test_v1.py` (before / after on Sol0502, Sol0052, Sol0474, in
  `D:\rover_stations_test`). The three-station check comes before the runners take it.
- Left-right sway: each eye's range from its own per-frame map (`maps/<frame>.npz`, cast from the station's
  full-resolution `mesh.ply`) where the map has a surface, the viewer's decimated model elsewhere (`MAPS_RANGE`).

## 1.1.4.dev18

- **Left-right sway: the "wrinkle" is gone** (Christian, 14 Dec 2026, the Mastcam-Z sway of Sol0518_Z34). Each eye's
  pixels were thrown onto the video frame and rounded to the nearest pixel. Where the ground's foreshortening changes,
  that rounding beat against the pixel grid: rows of pixels got two of the eye's pixels or none, and the rows moved a
  little every frame, so the ground rippled. Now only the range is thrown (`splat`); each video pixel's point at that
  range is projected into each eye and its color read from the frame at its own size, averaged over the video pixel's
  footprint (`rpp.ibr.lr_sway.sample`, `SAMPLE_COLORS`; `--splat-colors` for the old way). On the Sol0518_Z34 pair the
  frame-to-frame motion anomaly halves (0.29 to 0.15 px a frame on the same crop) and the frames between the ends keep
  the ends' sharpness. About twice the drawing time (0.6 s a frame at 824x600 on two cores).
- `rpp.ibr.pair_depth` (new, off by default; `lr_sway --pair-depth`): each eye's range refined by matching the pair
  along each pixel's ray within 10 % of the model's range. On the Sol0518_Z34 pair it agreed with the station mesh
  within 0.5 % (the mesh is not what rippled), so it is not used by default.
- **Per-frame depth pictures span the frame's own range** (Christian: "scaled between the min and max distances so that
  we don't have such bad quantization's on zcam images. save the min and max in the image metadata"):
  `photometry_jpg/<image>_depth_linear.jpg` and `_depth_log.jpg` map the frame's nearest to farthest surface (2.4 to
  3.5 m on the Sol0518_Z34 Mastcam-Z frame: 4 colors on the old 0-75 m scale, 256 now), and the new
  `_depth_16.png` holds the same range in 16 bits (0 = none, 65535 = sky; 0.02 mm a step on that frame). Each picture
  carries its min and max in its XMP `rpp:Scale`; `rpp.ibr.scales.decode` reads them back. The panoramas' depth
  pictures keep their fixed scales.
- **Units in the npz files** (Christian: "every back plain in consistent units specified somewhere in its metadata"):
  `maps/<image>.npz` and `photometry/<image>.npz` carry `units` in their `meta` (angles in degrees, distances in
  meters, the class codes).

## 1.1.4.dev17

- `rpp.ibr.lr_sway.CRF` is 23 (was 18): the left-right sway videos are H.264 at CRF 23 when ffmpeg is found (about 2.5 MB instead of 6.1 MB for a 1280x960, 4 s sway). Without ffmpeg (no `ffmpeg` on the PATH and no `imageio-ffmpeg`) the videos are still OpenCV MPEG-4, unchanged.

## 1.1.4.dev16

- `rpp.ibr.sky.SKYLINE_STEP_DEG` is 1.0: the skyline table in `panos.json` has 360 values per station instead of 720 (the viewer samples it by azimuth fraction, so it needs no change). The cached `*_station_scape_skyline.json` files are made again at the next publish.

## 1.1.4.dev15 (13 Dec 2026, 11:15) - no product change

- `rpp.example`: the example download and its checksum have timeouts (120 s, 60 s); a stalled connection no longer
  hangs the example forever (code reviews of 13 Dec). The rest of both reviews is parked
  (`claude/parked-2026-12-13-...` in the project notes).

## 1.1.4.dev14 (13 Dec 2026, 11:30) - code audit, phase 1; Bell Island's let-back

- A station taken down "until it is rebuilt" comes back when it is rebuilt by any run (Christian: "Why isn't Bell
  island live on RPV?"): `single_sites._remade_at` takes the newest of `remade.json` and the panorama steps' own
  times, and the hidden list is read with or without `--publish-passed`. Sol1454 was remade 13 Dec by the RPV runner
  (no `--remake`, so no `remade.json`) and stayed hidden.
- From an outside code audit of 1.1.4.dev0: the version test checks the form and the tag, not a number; internal
  imports of `_left_eye` (sky) and `terrain_faces` (station_mesh) from their homes, not through `shell.py`; the
  `.flake8` per-file exceptions of rpp.ibr gone (unused names removed, two lambdas marked); `docs/pipeline.md` and
  `rpp.mask.hub` name the mask model the configuration uses (`rpp_mask_v6`), not v3 / v5; pytest shows RPP's own
  deprecation warnings (other packages' stay quiet).
- Tests that dev13 missed: two more `--fill-cameras` lines (F -> FR) and the viewer-install comparison with the
  stamped version.

## 1.1.4.dev13 (13 Dec 2026, 08:30) - tests and CI only; no station product changes

From an outside review of the GitHub test runs (Christian: "Do 1-3").
- Deterministic failures fixed: the viewer page carries the release (1.1.4) and `web.install_viewer` stamps each
  bundle's own number into the installed page (`stamp_viewer_version`), so a version bump no longer touches
  `index.html`; `RPP_STATION_SURFACE`, `RPP_IMAGENET_WEIGHTS` and `RPP_CHECKPOINTS` read through `rpp.env`; American
  spelling in 29 places (comments, docs, one test name, `zcam_pointing.analyze`); the Mastcam-Z focus test takes a
  zoom out of a copy of the model (every shipped zoom has one now); the single-sites tests follow `--fill-cameras NFR`
  (rear Hazcams for context, 1.1.3) and OEB's every-Mastcam-Z-frame arguments (dev12); the rover's second coloring
  pass is tested under the 1.1.3 rule (the mask is asked within `ROVER_NEAR_PX`).
- `xatlas` declared in the `stations` extra and `envs/rpp.yml` (with `open3d`, `huggingface_hub`, `kornia`): the
  rover layout's default since 1.1.3; without it the planar charts are used, with a printed warning.
- `rpp maps` checks its step before anything else: `maps nonsense` (test_cli) had downloaded the waypoint table into
  the tracked `src/rpp_studies/sites/m20_sites/M20_waypoints.json` and made an output folder.
- `MANIFEST.in`: the code of conduct from `docs/`.
- CI: a quick job (about a minute; version, manifest, extras, spelling, renames) before the full suite; JUnit XML of
  every leg kept as an artifact, skip reasons in the log (`-rfEs`); the paper check shows as a failed step instead of
  being hidden by `|| true`.
- New `tests/test_meta.py`.

## 1.1.4.dev11 (12 Dec 2026, 16:50) - on trial: `direct_test` only, not in the runners

- `scripts/dev/one_surface/render_classes.py` (Christian: "Use the multi class mask model to understand the graphical
  output better"): the multi-class mask model labels each frame and the model's render from the same camera; the share
  of the frame's terrain the render lacks, the share of its sky the render covers, and the rover's overlap are logged
  per frame and station, with pictures of the worst frames. A log, not a gate.
- `one_surface_check.py`: stations by name, named before / after records, the render classes beside the verdict.
- The trial and the short-list launchers: 16 workers; their check records are copied to `D:\rover_stations\_checks`
  (where rpi reads).

## 1.1.4.dev10 (12 Dec 2026, 16:00) - on trial: `direct_test` only, not in the runners

- Viewer (Christian: "only load the 8k after the 4k is loaded and there is enough memory for it"): the rover wears the
  file's own 4096 px picture first, always (with mipmaps where its layout allows, dev9). The 8192 px one is fetched
  1.5 s after the rover is in the scene and put in its place only where the device takes it and reports 8 GB or more
  (a desktop that reports nothing counts; a headset or phone that reports nothing does not). `?rover=4k` never, `?rover=8k`
  always. Before, the 8192 one was loaded first and alone.

## 1.1.4.dev9 (12 Dec 2026, 15:40) - on trial: `direct_test` only, not in the runners

- **Rover texture read through mipmaps** (Christian: "reduce rover texture aliesing in the deck"): the page read the
  rover's texture at full resolution only (22 Nov, for the old layout of one piece a triangle), so the 8192 px
  picture shimmered wherever it was shown smaller than its texels. A rover laid out by xatlas (since 1.1.3.dev8:
  charts with a 4-texel gutter of bled color) is now read with mipmaps and the device's full anisotropic filtering.
  The station's entry says so (`rover_layout`, `rpp.ibr.web.rover_layout`); `?rovermip=1` / `0` forces it. No station
  is made again for this: the page and the list change at the next publish.
- AFT1's disc 5 mm more forward, by eye on the frames (`FIDUCIAL_BY_EYE_M`; Christian: "Move 1 another 5mm forward"):
  9.9 mm in all, the outline then takes in the target's white rim.
- Test fixed for the dev5 change of the headset's default to UASTC.

## 1.1.4.dev8 (12 Dec 2026, 15:20) - on trial: `direct_test` only, not in the runners

- **Antenna housing tilts with the dish** (Christian: "an extra piece that should rotate with the large flat disk"): the
  box about the elevation shaft, between the gimbal and the dish (18 pieces of NASA's file, 338 vertices), stayed
  level; it is in the tilting group now (`HGA_HOUSING_TILTS`, `scripts/build_rover_model.py`). `perseverance_rmech.npz`
  rebuilt: 286 triangles of the part "antenna" moved (up to 68 mm), every other part identical.
- **Deck target discs as the mast sees them** (Christian: AFT1 "needs to come ~4 mm toward the front"): a disc is
  moved in its own plane to where the mast head sees the surveyed point (`FIDUCIAL_EYE_M`), not to the point's foot on
  the plane. AFT1's plate is 2.5 mm high in the model, so its disc moves 5.1 mm forward (dev7: 0.3 mm).

## 1.1.4.dev7 (12 Dec 2026, 15:00) - on trial: `direct_test` only, not in the runners

- **Deck target discs on the survey** (`rover_model.FIDUCIAL_DISCS`): the model's discs of the body are moved in their
  planes onto the surveyed positions (RPFA2 by 18 mm, RPFA1 by 8 mm, AFT1 and TDF1-4 by 1 mm or less). Through the
  label cameras of Sol0461, Sol1965 and Sol2022 the moved discs lie on the targets in the frames.
- **High-gain antenna from the labels.** `frame_state` reads `HGA_ARTICULATION_STATE` (`hga_deg`, state version 2). The
  model's neutral pose is the labels' parked pose: azimuth 65.0, elevation -45.0 deg on sols 52, 461, 477, 1411, 1454,
  1965 and 2022 (model azimuth = label + 25 deg, tilt = label elevation); the dish's outline falls on the dish in the
  frames of six stations, so nothing moves there. A station whose label reads another pose gets the antenna turned to
  it (`rover_model.hga_posed`, pose move `HGA`, `data/rover/perseverance_hga.npz`); the sense of the angles away from
  the parked pose is not checked on images yet.
- `scripts/build_rover_model.py`: `hga_groups`; the rebuilt model file is identical to the shipped one.

## 1.1.4.dev6 (12 Dec 2026, 14:30) - on trial: `direct_test` only, not in the runners

- `trim_underside` keeps measured overhangs: a down-facing triangle with at least 4 measured down-facing points within
  2 cells of its center stays. On Sol0477's cloud (thinned, estimated normals, depth 10) the dev5 rule left 20 % of the
  measured down-tilted points at 0-4 m without surface (the zones 5 %); now 6 %.
- The trial's check (`one_surface_check.py`) also counts the vertical lines that cross the terrain twice or more, and
  that find none, by ring; both are judged in the verdict. The layers check sees only a second surface within 3 cm.

## 1.1.4.dev5 (12 Dec 2026, afternoon) - on trial: `direct_test` only, not in the runners

- **One surface.** `rpp.ibr.mesh.one_surface_poisson`: the station cloud meshed once, in a space where the range from
  the pivot is compressed (`range_warp`; cells about 1 cm near the rover, 5 cm across at 30 m), mapped back, without
  Poisson's underside (`trim_underside`). No zones, no overlap, nothing to cut or stitch (`ONE_SURFACE`; off: the
  zones as before). No density trim (it opened holes by the rover in the warped space) and the rubber-sheet rule by
  the cell's size at its range. This changes the code key: every station is made again from its mesh.
- **Layers check** in the model check (`layers`): the share of the view with a second surface within 3 cm behind the
  first, from the mast and three other eyes, and by ring of distance. Over 0.5 % is a flag.
- Tests: `tests/test_one_surface.py` (rough synthetic ground: no vertical line crosses the terrain twice, one
  connected sheet, no holes; the zones do cross twice; the layers check sees a second sheet).
- `scripts/dev/one_surface`: the three-station trial (`one_surface_test_v1p14.cmd`, before and after, a VERDICT line).
- Viewer: UASTC textures by default in the headset (ETC1S, then JPEG, where a station has none); `?xrscale=1.3`
  to try supersampling against the rover's shimmer.

## 1.1.4.dev4 (11 Dec 2026, evening; 12 Dec, 06:00)

- 12 Dec, 06:00: `STITCH_ZONE_SEAMS` is OFF. On rough ground the zip refused many sectors (Sol0477: 17.5 of 25.1 m
  joined at 4 m, 66 of 75 m at 12 m) while the 0.9 m band was cut away all round, so the seams opened into black
  rings: Sol0477 and Sol0484_Z34 have 309 and 319 deg2 not drawn and 3.5 % holes (Sol0477 had no flag on 9 Dec).
  Stations made with it on (bundles 585e18f1 to 731d42bb): Sol0181_Z34, Sol0204, Sol0210, Sol0477, Sol0502,
  Sol0484_Z34, Sol0209_Z34, and Sol0213_Z34 and Sol0518_Z34 (running at 06:00). It comes back only with the cut
  limited to the sectors the zip joins.


Sky (Christian, 19:21, after Sol0369_Z34's white dome):
- `rpp.ibr.sky.sky_model_sym`: when the frames saw the sky only in a thin band over the land (its top under
  `SKY_THIN_TOP_DEG` = 15 deg, median over the azimuth), the fill above the band fades toward the band's darkest
  part (its 20th percentile of brightness, in its own color) with a 12 deg e-folding, instead of carrying each
  column's band to the pole. Sol0369_Z34 (band top 7.5 deg, 603 one-degree cells of imaged sky): the fill had made
  the sky from az 65 to 295 deg as bright as the horizon toward the Sun (2 to 2.5 times its dark part, over display
  white, 22 % of the sky rows white), with steps where the widening fill doubled its reach. The model at 45 deg of
  elevation is now 19-20k (was 26-39k), and the band itself is unchanged. A sky imaged higher up keeps the fill as it
  was. The thin band's sky is also capped at `SKY_THIN_MAX_RATIO` = 1.5 times that dark part (each cell's color
  kept): Sol0369_Z34's band rose to 54k toward az 100 against 18k at az 0 (display white near the horizon); over the
  cap the frames' sky is "bright" and painted with the capped sky. Checked with RPP's own tone (`tone_pipeline` of
  the cleaned 16-bit eye, which reproduces the published panorama): display-white sky rows 22.5 % -> 0 %.
  `SKY_VERSION` 6: every station's clean sky is made again at its next run; only thin-band stations (Mastcam-Z pans)
  change.
  Not fixed: frame-shaped blocks of the frames' sky behind the far hills (az 140-290 deg, 3-7 deg up), where the
  render's sky weight is 0 (taken for land) and the frames differ in brightness (the run used `--no-gains`).
- `rpp.ibr.image_checks.sky_white` (in the model check's `images`): the share of the sky over 3 deg that is display
  white in the 8-bit left eye, by 30 deg of azimuth; a flag over 5 %, a warning over 1 %. The 16-bit saturation
  check could not see it (Sol0369_Z34: 0 at the ceiling). `CHECKS_VERSION` 2.

Mask v6.5 and scoring (Christian, 19:19):
- `rpp.mask.model.ConvNeXtSeg(prior_start=...)`: the lookup prior P(masked | camera group, azimuth, elevation)
  added to the output as a log-odds times a learned scale (starts at 1): to the masked classes' logits of a
  five-class head, subtracted from a binary keep logit; nothing where the geometry is not valid. Card key
  `prior_start`.
- `rpp.mask.multiclass.fresh`: a new five-class model on the ImageNet-22k ConvNeXt with the geometry maps, the
  camera embedding and the prior start; its head starts at zero, so at step 0 it is the prior (test to 1e-4).
- Trainer: `train --init-imagenet --prior-start [--pretrained-file]`; with a fresh model the best epoch is chosen
  by half mean recall + half side IoU (the init card's side baseline does not apply).
- `score`: binary and multi-class checkpoints (or registry names such as `rpp_mask_v5`) and the lookup prior alone
  on the same held-out binary and hand frames; pooled and per camera side IoU, each model against `--reference`
  with a 95 % interval from resampling whole sequences, frames won and lost, per-frame CSV.
- Stride 2 and spare classes (Christian, 19:48): the stride-2 refinement now takes a multi-class head (one
  correction per output, zero at the start; it sees every output's stride-4 logit; a binary stride-2 checkpoint keeps
  its shapes). `rpp.mask.multiclass.SPARE_NAMES`: up to two spare outputs for codes 6 and 7, classes to be defined -
  in neither side (the side logit, the prior and the labels use the five), starting at a bias of -9; labels with
  codes 6 and 7 train them once they exist. Trainer: `--stride2`, `--spare-classes 2` (with `--init-imagenet`);
  `score --reference` takes several models. Launcher `scripts/dev/mask/mask_v6p5s2_v1p14.cmd`: v6.5 with both, so
  its score against v6.5 is the stride-2 refinement's.
- 12 Dec, 00:40: v6.5's first start (11 Dec 21:19) failed at once: no ImageNet weights. The hub answered DNS, its
  download failed, and `create_backbone` then never looked in the cache. It now does, and its error carries the
  download's message. `rpp.mask.model.find_pretrained_file` (trainer `--pretrained-file auto`): RPP_IMAGENET_WEIGHTS,
  the checkpoints folders, any snapshot in the HF cache, then a download - and prints where it looked.
  `mask_v6p5_v1p14b.cmd` (v6.5 again with `auto`); `mask_v6p5s2_v1p14.cmd` uses `auto` too.
- Launchers: `scripts/dev/mask/mask_score_v1p14.cmd` (v5.2 against the geometry A/B) and
  `scripts/dev/mask/mask_v6p5_v1p14.cmd` (v6.5, 40 epochs, then scored). They replace the 8 Dec v6.5 recipe.

## 1.1.4.dev3 (11 Dec 2026, evening)

Shell plan step 1 (holes inside 40 m), first part: the zone seams.
- The black rings in the direct surface at 4, 12, 20 and 30 m are not holes in the data. The block mesh is meshed
  per zone (`rpp.ibr.mesh.MESH_ZONES`), each zone kept 0.3 m past its edge and never joined to the next, so every
  zone circle has two overlapping, open sheets (and each sheet's Poisson underside, 0.1 to 0.3 m below).
- `rpp.ibr.station_mesh.stitch_zone_seams` (on by default, `STITCH_ZONE_SEAMS`): at each zone circle inside the
  surface's radius, both sheets are cut 0.45 m either side of the circle and their top edges (one vertex, the
  highest, per 3 cm of arc) are zipped with a strip. A step is left open across a gap in a rim, a step over 0.30 m,
  or where a strip triangle would be steeper than 45 deg and taller than 0.15 m: a real hole or a cliff stays open.
- Sol0052 (40 m direct surface, 550k triangles): open edges seen from the mast on the zone circles 1,398 m -> 109 m;
  joined length matches the arcs (22.7/25.1, 74/75, 129/126, 188/189 m). The strip (357 m2) is 0.4 % steeper than
  45 deg (block mesh near the circles: 1.2 %). Surface check: invented steep 0, needles 0, lost share near 0.5 %
  (limit 3 %), median distance to the block mesh 0.6 mm. Other holes (mostly south, 10 to 40 m) unchanged: next.
- This changes station products. Stations already made keep theirs; a remake is Christian's call.
- `tests/test_zone_seams.py`: two overlapping zones with an underside end up covered exactly once; a real hole and
  a 1 m step are left open; `direct_surface` records the seams. `code_hash()` unchanged (dd72a34dfaa14919).
- American spelling in `station_mesh.py` (neighbor).

## 1.1.4.dev2 (11 Dec 2026, 18:00 check)

From the first geometry run's `geometry.json` (5,444 frames; every Navcam and Mastcam-Z frame got rays):
- The ray check projects 10 m along the ray, with a tolerance of 0.5 px or 0.25 deg, whichever is larger. The rear
  Hazcams' CAHVORE is not central, so at 1 m a right ray missed its pixel by up to 7 px at quarter resolution: 8
  Hazcam frames had under half their rays. The sol-461 rear Hazcam now keeps 100 % (test).
- Camera groups: the VCE Navcam frames (`NLMV0413_...`, 16 in the set) are NL / NR, not OTHER. Their products are
  not found by the training set's product lookup, so they still have no rays.
- Geometry command: a label without its subframe keywords (`FRF_0802_..._0M0195J02` raised a TypeError) is taken
  as unpadded when the image is the product's own size, and gets no geometry otherwise.
- These apply to geometry made from now on (a new `--out` folder); the running A/B keeps its files.

## 1.1.4.dev1 (11 Dec 2026)

- No geometry where there is no data: `rpp.mask.geometry_maps.blank_nodata` sets every geometry channel to 0 on the
  no-data pixels (exact zeros joined to the frame's edge: the padding to the detector frame). In the trainer and in
  inference, for models whose card has `geometry_nodata_blank` (every model `add_geometry` makes from now on); the
  models of the first geometry A/B (dev0) are fed as they were trained. The lookup prior's table already left the
  no-data pixels out (zero weight), and the hand labels' code 0 is never learned.
- Launchers: `rpv_process5.py` (after a restart a cut-off station is waited for, not recorded as made: Sol0369_Z34 at
  15:23), `rpv_process5_v1p14.cmd`, `rpv_process5_reverse_v1p14.cmd` (queue task 0017), `rpv_only_rockytop_belva_v1p14b.cmd`,
  `update_rpp_v1p14_a.cmd`. The DINOv3 probe (`dinov3_probe.py`, `dinov3_probe_v1p14.cmd`, task 0015b) is in the
  transfer folder only: DINOv3 is not under Apache-2.0.

## 1.1.4.dev0 (11 Dec 2026)

1.1.4 is a cleanup release (see the roadmap). Branch `v1p14`; the running 1.1.3 station runs do not take it.

- **Shell removal, step 0** (no product changes; `code_hash()` is unchanged): `close_holes`, `terrain_faces` and
  `eye_azimuth_shift_deg` moved from `rpp.ibr.shell` to `rpp.ibr.station_mesh`; `ground_joined`, `_left_eye` and
  `skyline_table` to `rpp.ibr.sky`. `shell.py` imports them back, so old imports work until the shell goes.
- **`rpp.mask.geometry_maps`** (new): per-pixel geometry of a frame from its label's own camera model: a validity
  channel, the unit ray in the rover frame, the ray's moment, the angle to the antisolar direction and the Sun's
  elevation, the ground point of a below-horizon ray along and across the shadow direction, camera groups, and
  `PriorTable`, the lookup P(masked | camera group, azimuth, elevation) fitted by sequence fold.
- **`ConvNeXtSeg(geo_channels=..., camera_groups=...)`**: the first convolution widened for the maps and a 1 x 1
  convolution into the decoder; a learned camera-group embedding with log(field of view) through FiLM. Every new
  weight starts at zero: at step 0 the outputs equal the base model's to 1e-5 (tested).
  `rpp.mask.multiclass.add_geometry`.
- **Trainer** (`rpp_studies.mask_training.multiclass`): commands `geometry` (each frame's maps from its PDS label) and
  `prior` (the table); `train --geometry DIR --geometry-groups ... --prior-table NPZ --holdout-from CARD
  --held-binary 0.25`; flips negate `ray_y` and swap left and right cameras; `report.json` with recall and precision
  per class and camera and the side IoU on the held-out binary frames. Launcher `mc_train_geo_v1p14.cmd`.
- Documentation: version, install commands (`cd RPP`), the status page's note, a six-class section in the masks page,
  the roadmap's 1.1.4 section and course check.

## 1.1.3.dev18 (11 Dec 2026)

- `rpp_studies.mask_training.multiclass convert`: CVAT exports to label maps with the classes drawn in a fixed order,
  boom over hardware. Every boom mask lies inside a hardware mask (about 99 %), all at z_order 0, and rpi's converter
  drew shapes in file order, so the arm was boom in some frames and hardware in others. `train --boost CLASS=FACTOR`.
- Launchers: `mc_train_all120_v1p13.cmd` (120 frames, from v5.2), `update_rpp_v1p13_q.cmd`.

## 1.1.3.dev17 (11 Dec 2026)

- `rpp.mask.multiclass` (from rpi's `mc_convnext.py`): six-class rover-image labels (0 no_data measured; 1 hardware,
  2 boom, 3 rover_shadow, 4 terrain, 5 sky) from `ConvNeXtSeg` with a five-logit head. `from_binary` starts it from a
  binary checkpoint (v5.2) with the last layer split so P(terrain + sky) equals the binary model's probability;
  `ConvNeXtSeg(num_outputs=...)` and cards with `classes` load directly, and a multi-class checkpoint serves the binary
  pipeline (`predict_probability` gives sigmoid of its side logit). `evaluate` reports per camera (Navcam, Mastcam-Z,
  Hazcam) and per frame. CLI `python -m rpp.mask.multiclass init|predict|eval`; training in
  `rpp_studies.mask_training.multiclass` (train, baseline, disagree). rpi's all80 checkpoints load as they are.
- `rpp.ibr.image_checks` (moved from rpi's measured findings): `sky_blobs` flags a darker patch hanging in the sky
  (no surface behind it, clear sky-colored span under it, against the sky step's painted sky) - catches Sol0052's
  patch at az ~50 deg, nothing on Sol2022 or Sol0474; `saturation` on the 16-bit panorama by zone. Run by the model
  check (`images` record, flags and warnings prefixed "image:"; flags are printed, not a publishing gate) and by
  `python -m rpp.ibr.image_checks STATION_DIR`. Not in the code key: no station is made again.

## 1.1.3.dev16 (11 Dec 2026, bundle q, second form)

- `station_mesh.NADIR_SMOOTH`: the full 3D texture's unseen ground under the rover (the disc's center, 0-1.5 m from
  the pivot) no longer reads the panorama's nadir, which was filled column by column and came out as a star (Sol0052).
  It is filled from its seen rim and smoothed to one even tone (`nadir_patch`, `smooth_nadir`; record
  `nadir_smoothed`). The code key does not change (the module stamps its own products): stations made on bundle q
  stand, and the RPV run goes on with the new code for the stations it has not made.

## 1.1.3.dev15 (10 Dec 2026, bundle q)

- `single_sites.ODS_STAMP`: a text in the panorama step's key alone. With it every station's panoramas and full 3D
  model are made again once (the direct surface, the sky fixes, OEB's sol 3 frames); meshes and depth maps stand. The
  render code is bundle p's.

## 1.1.3.dev14 (10 Dec 2026, bundle p)

- `sky_model.GAIN`, second form, after Sol2022's render on the PC (15:41): the band over the far ridge was gone
  (12.3-12.9 -> 14.4-14.5 thousand counts, sky 14.5-14.8) but a 1-2 px dark line stayed along its old top, and far land
  got light rectangles where the land's top line ran low. Now only a pixel whose color, the offset out, is the cleaned
  sky's loses the offset (a smooth step, 0.04-0.10 log); land keeps the frames' colors; the offset and the cleaned
  sky are read inside the sure sky and blended between columns; on the sky steps' own edge the cleaned strip takes
  the frames' sky where it is still darker. On Sol2022's saved strip: band 14.4-14.6, the ridge's rows unchanged, no
  pixel of the measured surface changed.
- `scripts/dev/rpv_fix/rpv_fix_tests2_v1p13.cmd`: Sol2022's panoramas again, and a fresh copy of Sol0086 through the
  model step (the model check's "levels off the panorama" flags of the first test are on copies two runs had touched).

## 1.1.3.dev13 (10 Dec 2026, bundle o)

- `sky_model.GAIN` checked on Sol2022's own saved strip (`_ods_left_presky_strip_16.png`, with the published eye's sure
  sky as the cleaned sky): the band over the far ridge at azimuth 131 and 136 goes from 12.4-12.9 to 14.5-14.6 against a
  sky of 14.5-14.7 (thousands of counts); no pixel of the measured surface changes; the ridge's top row +12 %, the
  next +0.5 %. `GAIN_FADE_DEG` 0.3 -> 0.15; single pixels of the sky test taken out (a 5 px median).
- `rover_fit`: `hazcam_pairs` in the record - for each pair of Hazcam frames, what the second does with the sample
  points the first sees (seen by both, outside the image, a hit nearer, a hit farther, not facing).
- `scripts/dev/rpv_fix/rpv_fix_tests_v1p13.cmd`: the direct-surface and skyline tests run as the station run does
  (`--root D:\rover_blocks_f3 --terrain regular --any-block`); the launchers of 12:26 and 13:15 used the default root
  and made nothing.

## 1.1.3.dev12 (10 Dec 2026, bundle n)

- **The second skyline over a far ridge** (`sky_model.GAIN`): the render puts the frames' colors back whole up to 0.3 deg
  over the land's top, and the sure sky takes the cleaned sky from its own edge - between them the frames' own sky
  came back, 5-20 % darker: a stepped band 0.3-0.6 deg over a ridge the mesh does not reach (Sol2022 az 120-150). The
  frames are brought to the cleaned sky first: their offset is read in the sure sky, smoothed, carried down each
  column and taken out down to the land's top (whole wherever the pixel is then the sky's color, never on the measured
  surface). Tested on a synthetic ridge; on real frames only by `skyline_test_v1p13.cmd` on the PC. A panorama is
  rendered again only when asked (`--steps ods --force`).

## 1.1.3.dev11 (10 Dec 2026, bundle l)

- **The dark outline over the skyline** (`sky.SKY_GAIN`, SKY_VERSION 5): the frames' own sky, 5-20 % darker than the
  smooth sky, showed wherever the clean sky's alpha is under 1. Its offset is now read where the picture is surely
  sky, smoothed, carried down each column and taken out of everything above the measured terrain before the blend; a
  far hill keeps its contrast against its sky. Sol2022: sky darker than the smooth sky by 4 % 614 -> 24 deg2; the
  band 0.2-1 deg over the skyline -0.03 -> 0.000 (log, median); no larger step anywhere in the sky. The views are
  toned again (no rendering).
- **`rpp cmod build` without OpenCV**: `import rpp` and `rpp.sfm` load their names on first use (PEP 562), so the
  camera-model command runs with numpy, scipy, pdr and pvl alone (`pip install --no-deps`; docs/camera-model.md). The
  base dependencies are unchanged.
- The stations bundle i made stand (`SAME_PRODUCTS`): only the full 3D model is made again and the views toned again.
  OEB's Sol0011_Z34 takes its sol 3 frames when it is made again by name (`--remake Sol0011_Z34`).

## 1.1.3.dev10 (10 Dec 2026, bundle j)

- **The full-3D terrain is the block mesh, simplified** (`station_mesh.direct_surface`, `RPP_STATION_SURFACE=direct`, the
  default; `sheet` gives the 1.0.5-1.1.2 height-map terrain).  The mesh within 40 m of the mast axis, less the fill hidden
  under measured surface and the small loose pieces, decimated by quadric error to the triangle budget in the
  range-scaled space: triangles grow with the distance from the pivot.  No height map, no view faces, wall split or wall
  guard.  Bell Island within 10 m: steep surface on no block-mesh triangle 1.10 m2 -> 0, such needles 47 -> 0, distance
  to the block mesh (99 %) 54 -> 1.5 mm; 79 s.
- **`rpp.ibr.surface_checks`**: the full-3D terrain against the block mesh (invented steep / gentle surface, needles,
  block surface not followed, uncolored share), in `<prefix>_surface_check.json` and as flags of the model check.
- **A station takes named frames of another site / drive index taken at the same place** (`cli._same_place_frames`):
  OEB's sol 3 Mastcam-Z mosaic (site 1, drive 52) joins Sol0011_Z34, which was textured from sol 11 alone.
- With it (dev9, held since 9 Dec): the arm joint fit and the 1 px rover edge rule; ZCAM03368 right eye only.
- Sky: `sky.SKY_FRINGE_DEG` (a fade above the skyline), off: the first form was no better on Hippo Pools.

## 1.1.3 — in progress

The rebuild after 1.1.2 (plan of record: 8 Dec 2026). Each code bundle has its own development number: `1.1.3.dev1` is
bundle a, `1.1.3.dev2` bundle b, and so on. Branch `v1p13`; bundles `rpp_v1p13_<date><letter>.bundle`.

### Added
- dev1 (bundle a, 8 Dec 2026), pf3c: the Mastcam-Z zoom joints as a second pass of pf3 with a gauge that puts each
  line through its data.
  - `calib zcam --zcam-seq-gauge sum_to_zero` (`ztied.SEQ_GAUGE_MODES`): the observation-weighted mean of an eye's
    fitted sequence offsets is 0, and a sequence of under 5 frames (or 500 observations) is no longer held on the
    line: it has an offset on the prior alone and stays out of the sum. In pf3 one to four such sequences set the
    48, 63 and 79 mm lines, which sat 600 to 2,600 ppm below their own data (weighted mean of the fitted offsets:
    63 mm +1649 / +599 ppm for ZL / ZR, 48 mm +2569 / +2133, 79 mm +2199 / +1675, 110 mm +340 / +192). The default
    stays `prior`, the pf3 form.
  - `calib zcam --zcam-leave-out SITE:GLOB ...`: Mastcam-Z frames left out of one joint without a change to the site
    table or the block; a site the table does not have is an error. `--zcam-no-slope-floor`: a negative focus slope
    kept as fitted (a test).
  - Every joint reports the gauge check (`sequence_gauge_check` in `zcam_joint.json`, a line per eye in `report.md`):
    the weighted mean of the fitted offsets for all sequences, those with high-state frames and those in the low
    state only.
  - `pf3 --zcam-seq-gauge`, `--zcam-leave-out ZOOM:SITE:GLOB`, `--zoom-variants` (`pf3.ZOOM_VARIANTS`: `prior_gauge`,
    `no_rockytop`, `slope_free`, `rig_rotation`, all at 63 mm, never gathered into `final_zooms`), and
    `zoom_summary.md` / `.json`: every zoom joint beside the first pass's, with fx, slope, high / low ratio, the gauge
    check and Rockytop's sequences.
  - `scripts/dev/pf3/pf3c_v1p13.cmd`: the launcher (zooms 26, 48, 63, 79, 100, 110; ZCAM08462 left out at 63 mm).
  - Tests: `tests/test_pf3c.py`; `test_zcam_joint_sum_to_zero_gauge_frees_the_line_from_a_thin_sequence`.

- dev9 (next bundle; held, Christian 9 Dec 15:22: "no need to restart rpv from the beginning stations. Let's try it in
  the next update"):
  - **The arm fix** (Christian, 15:20: "build the arm fix"):
    - The rover's second coloring pass takes a pixel only within 1 px of the mask's hardware (`station_mesh.ROVER_NEAR_PX`,
      was 4). On Van Zyl the model's arm stands out past the real arm by a median 4.6 px (p90 14 px) in NCAM00303 -
      the forearm plate's notched top edge most - so 4 px let about half of that overhang take the terrain's colors.
      Those texels now fill from their own chart (the plate's color).
    - `rover_fit.fit_arm_joints`: the stowed arm's five joint angles fitted per station to the frames' rover masks
      (NASA's chain, kinematics only - pose "moves" `ARM_JOINTS`, applied by `rover_model.apply_moves`); priors 1 deg,
      at most 3 deg, taken only when the share of arm points outside the masks falls by 20 %. `rover_fit.json` "arm_joints".
      On Van Zyl it finds nothing to correct (0.09 % of the arm's points outside, joints within 0.04 deg): the overhang
      is the model's thin edges, not the arm's pose. Changes the rover-fit stamp and every station's full 3D model.

- dev8 (bundle i, 9 Dec 2026):
  - **The rover's texture laid out by xatlas, now the default** (Christian: "please make a xatlas version of van zyl"
    and "Make the xatlas default"; `station_mesh.layout_xatlas`, `RPP_ROVER_LAYOUT=charts` for the old layout): the
    rover mesh indexed, unwrapped by xatlas, neighboring charts merged, packed with rotation and a 4-texel gutter at
    8192 (2 in the 4096 GLB), charts of 5 triangles or fewer at half density. Van Zyl (Sol0052): 21,097 -> 10,687
    charts, texture holding surface 23 % -> 57 %, texel 1.26 -> 0.82 mm, the deck's fine detail about 10 % higher.
    Without the `xatlas` package the step keeps the old charts and says so. Changes every station's full 3D model.
  - **Terrain kept off the rover's edges:** the rover's second coloring pass (the texels no frame colored inside its
    rover mask) no longer drops the mask: a pixel may color the model only where the mask calls it hardware or hardware
    lies within 4 px (`station_mesh.ROVER_NEAR_PX`). Before, any pixel could - the terrain beyond a
    plate the model draws too wide (the PERSEVERANCE plate on the arm) or an arm a few mm off landed on the model.
  - `added_hardware.py --depth priorda`: the deck pairs' depth from Prior Depth Anything with a sparse prior (the
    block's SfM points in the frame, the pair's SIFT stereo points, the surveyed targets); `deck_priorda_v1p13.cmd`.

- dev7 (bundle g, 9 Dec 2026):
  - **Mastcam-Z 100 mm promoted** (Christian: "promote pf3c's 100 mm joint model"): `M2020_ZCAM100_focus_model.json`
    ships in the package, a first model with no uncertainty (cmods CHANGES.md, docs/status.md).
  - **Viewer `?build=`**: `?build=latest` lists only the stations of the newest build in the list; `?build=1.1.3.dev6`
    one version; `?build=1.1.3` every build of 1.1.3.
  - **The info map from the full-resolution HiRISE DTMs:** `web.dtm_files` finds them as make_maps does (the
    stations' root has no `dem` folder; the map had been drawn on the ~70 m terrain). `render_info_map_v1p13.cmd`.
  - Docs: the camera tables of the README and docs/status.md for 1.1.3; the mesh step's two point filters.
  - Viewer: the info panel 3.5 m from the eyes (2 m before), the same size to the eye.
  - Roadmap: parked - the info map as a 2.5D circular relief map turned to local north.

- dev6 (bundle f, 9 Dec 2026):
  - **Free-space check in the mesh step** (`rpp.ibr.free_space`, Christian, 8 Dec: "Add the free space check"): a
    fused point within 45 m of the mast that at least two block cameras see through (their depth map farther along
    the same ray, over a 5 x 5 pixel window, by 3 % + 5 cm) and fewer see is dropped. The points the mesh step drops
    (one-place and free-space) are written to `fused_dropped.npy` beside `mesh_report.json`, and the sheet's support
    tests (`station_mesh.load_support`: the wall guard, the wall gate, the model check's unsupported-wall count) leave
    them out too - before, the one-place drops still counted as support. Changes every station's mesh key.
  - `calib zcam --zcam-ratio-free`; `law_hold_rerun_v1p13.cmd`; `free_space_test_v1p13.cmd`.

- dev5 (bundle e, 8 Dec 2026):
  - **`rpp cmod build` uses RPP's own pose** (Christian, 8 Dec 2026: "should use rpp's intrinsic and extrinsic values
    calculated from the rsm angles"). `rpp.mast` and `M2020_mast.json` in the camera-model folder: the mast's
    kinematic chain of the pf3 deck joint (191 stations), the Hazcam mounts and rigs. A Navcam is posed from the
    label's resolver angles and temperature, the right Navcam through the Navcam rig, a Hazcam at its mount; each file
    states the pose's difference from the label's (Navcam: 5 to 9 arcmin on sol 464). Mastcam-Z keeps the label's
    pose until its head mounts are fitted from the aligned blocks (`scripts/dev/pf3/zcam_mast_head_pf3_v1p13.cmd`,
    `make_mast_file.py`); `--pose label` for any camera. The studies' chain code now imports `rpp.mast`.
  - **The package ships the promoted camera models** ("we should ship pf3 models. always include the latest promoted
    camera, rig, mast, rover, and site parameters"): pf3's Navcam and Hazcam models and rigs, the Navcam rig with the
    deck-scale baseline promoted on 5 Dec (423.731 mm), the zoom models of 22 Nov (26, 34, 48, 63, 79, 110 mm) and
    the mast file. The run key of a block made with the package copy changes (the models are part of it); a folder
    named by `RPP_CMODS` is not touched.
  - **The rover-deck block** (`rpp.deck_block`, site `rover_deck`): Mastcam-Z, Navcam and 34 mm frames that look at
    the deck on 22 sols, aligned at once in the rover navigation frame (`world_frame = "rover"`), half brightness, no
    rover mask, no pose-guided rematching; on sols 692, 1155 and 1932 the whole station, terrain frames too. For the
    zoom joints' focal-length-to-focus lines at short focus. `scripts/dev/pf3/align_rover_deck_v1p13.cmd` (`dry`: the
    selection only). Not yet run on real data.
  - **Station runs (RPV):** `--out` may be outside the blocks' root (`D:\rover_stations`); the fix list
    `<out>/station_overrides.json` (per-station settings laid over the config: a fix reruns only the steps it
    touches); the full 3D model also in Wavefront OBJ form (`<model>_obj/`, not published; `rpp.ibr.obj`).
    `scripts/dev/runner`: `rpv_process.py` (stations one at a time, the newest bundle before each) and
    `rpp_queue.py` (a queue of named launchers), with their `.cmd` starters.
  - Mask geometry input version 4: version 3 and the Mastcam-Z focus motor count (`has_focus`, `focus_count`).
  - `sites.json`: Groloy without station S089D4026 and with the mask model off for ZCAM05211 and ZCAM09979.
  - Roadmap: parked `open_in_metashape.bat` (fix) and `open_in_nerfstudio.bat` (new).

- dev4 (bundle d, 8 Dec 2026):
  - **`rpp cmod build PRODUCT.IMG ...`** (`rpp.cmod_build`; Christian, 8 Dec 2026: "Make these easy giving cahvor
    model formatted like a pds header saved in a text file with the {filename}.cahvor name"): RPP's camera model for
    one Navcam, Hazcam or Mastcam-Z product, written as the `GEOMETRIC_CAMERA_MODEL` group of a PDS label in
    `<product>.cahvor`, with comment lines for the model's source, its inputs and residuals. From the label alone:
    the Navcam / Hazcam law at the label's temperature and sol, or the Mastcam-Z zoom model at the focus count and
    backlash state, in the product's own pixels (downsampling and sub-frame); a CAHVOR (Mastcam-Z) or CAHVORE
    (Navcam, Hazcam) fitted to it; placed at the label's position and pointed to agree best with the label model's
    rays. `EXTRAPOLATED` notes (a sol after the last calibrated one, a focus count outside the calibrated range). No
    model, no file. `--json` adds the inputs, the COLMAP form and both residuals; `read_cahvor` loads a file.
  - It runs on the base install: `rpp.colmap` projects THIN_PRISM_FISHEYE in numpy where pycolmap is not installed
    (equal to pycolmap's to 2e-12 px; with pycolmap installed nothing changes). The CI wheel job runs the command's
    help and a Navcam CAHVORE fit and checks that torch, pycolmap and open3d were not imported.
  - Docs: "Just want a camera model?" (`docs/camera-model.md`, in the README and the install page), `docs/cli.md`.
    `tests/test_cmod_build.py`.
  - Not in this version: the mast, rig and stereo corrections of RPP's own solution (the pose is the label's), a
    covariance, a product ID in place of a file, `rpp cmod stereo`. The package still ships the camera models of
    20 Oct to 16 Nov 2026; the pf3 set is to be shipped from the PC's models in use.

- dev3 (bundle c, 8 Dec 2026):
  - **The mask work of 7 and 8 Dec merged from `D:\code\RPP_mask`** (a working tree on 1.1.1; hand-over note of 7 Dec).
    `rpp.mask.sun_input`: the geometry input in versions 2 (33 values: the Sun, the camera and the field of view in
    the rover frame, the arm joints, the suspension) and 3 (42: also the rover, the camera class and the zoom from
    the file name), both label spellings (Mars 2020 and Curiosity), `flip_vector`, `vector_for_card`. `rpp.mask.model`:
    the FiLM layer is sized from the card's `geometry_names`. `rpp.image`: the pipeline gives a model the vector its
    card names. Training: no quadrants by default, gradual unfreezing (`--unfreeze`), every epoch kept
    (`--save-every-epoch`), four loader workers. `compare_mask_models --geometry --no-quad`; `validation_add`,
    `val_regen`, `wise_ft`; `scripts/dev/mask_rescore`. The run script is `rpp_studies.mask_training.mask_run`
    (`mask_v6p2.py` in that tree): `--compare NAME=CHECKPOINT`, new checkpoints found under `RPP_CHECKPOINTS` first.
    `tests/test_mask_geometry.py`.
  - **The default mask model is `rpp_mask_v6`**, the v6.4 run of 8 Dec 2026 (Christian: "the mask_v6.4 should be the
    new promoted model"). Registry entry with the SHA-256 of its export, `docs/hf_model_card.md`, `docs/masks.md`.
    On validation set v2 (269 frames) its exclusion IoU is 0.954 against 0.951 for `rpp_mask_v5`: higher on Mastcam-Z
    (0.874 against 0.810), lower on Navcam (0.972 against 0.977), the Hazcams and Curiosity, and lower on the 90
    hand-cleaned frames (0.958 against 0.962). A block processed with `rpp_mask_v5` as the default is processed
    again under the new default; `--set mask_checkpoint=rpp_mask_v5` (or the v5.2 checkpoint file, as the freeze-3
    blocks name it) keeps it. The Curiosity study (`rpp_studies.msl.block`) stays on `rpp_mask_v5`.
    `scripts/dev/mask/upload_mask_v6_v1p13.cmd` exports, checks the SHA-256, uploads to Hugging Face and verifies.
  - `train_mask --train-on-held-out` (`mask_run --train-on-frozen`): the held-out frames train too; they stay the
    per-epoch monitor, the last epoch is the checkpoint, and the card lists no held-out frame so that no comparison
    takes them for unseen. `scripts/dev/mask/mask_v6p5_v1p13.cmd`: v6.5 = v6.4's recipe with the frozen 479 in
    training, 15 epochs, scored with v3, v5.2, v6.1 and v6.4 on validation set v2.
  - **Fixed:** the geometry table of a mask run had no rows for the 179 frames added to validation set v2, so v6.4's
    validation scores and the geometry ablation of 8 Dec gave those frames the file-name entries only. The table now
    covers validation set v2.
  - `sites.json`: `vingeanne_huge` (sols 1815-1889: Vingeanne and Olifants and the drives between, 27 waypoints,
    181 m); `cannery_passage` with the visits of sols 427 and 646 (5 waypoints, 28.4 m; the first visit still names
    the folder). `scripts/dev/pf3/align_cannery_rose_river_v1p13.cmd`.
  - The shipped low-backlash list: `449:ZCAM03368` (Rose River Falls, 63 mm, both eyes, zoom 34 -> 63). The list's
    fingerprint is in every Mastcam-Z block's alignment settings: each such block is aligned again at its next run.
  - AFT1's survey sigma: `pf3 --target-sigma-scale AFT1=10` (1.5 / 1.5 / 3.0 mm; `FREEZE4_TARGET_SIGMA_SCALE`), the
    deck self-survey's default. pf3's own form (x2) is the default of `pf3`, so paper 2's chain is unchanged.

- dev2 (bundle b, 8 Dec 2026):
  - Merged z119 of the `v1p10` line (the zoom joint's law-hold test; Cannery Passage in `zcam_consensus`,
    `zcam48_consensus` and `zcam63_consensus`), so pf3c takes Cannery Passage at 48 and 63 mm once it is aligned.
  - `scripts/dev/pf3/deck_self_survey.py`: the self-survey of the deck targets on the sub-pixel detections
    (`T6_lsq`). Every image has its own free pose through the Navcam law; the six surveyed targets carry the survey
    as a prior (0.15 / 0.15 / 0.30 mm, AFT1 x2) and TDF4 none. Solutions: all at their priors; each target free
    against the other five; the survey's shape after a similarity; the prior solution with AFT1 at x4. With `--vf`
    the vicarious fiducials of a `vf_points_*.json` that carry Navcam observations are fitted as free points and
    filtered (detections and sols, median residual, the NL - NR difference of the mean residual, position sd), and
    the kept ones enter the adjustment. Jackknife over groups of sols. `tests/test_deck_self_survey.py`.
  - `scripts/dev/pf3/loo_lawcheck.py`: the held-out Navcam law check runs each left-out block alone with two laws
    (the full law and the law fitted without it) and merges the results; it used to hold 13 laws on 12 blocks, about
    an hour a law. `calib lawcheck --one-block-ok`; if the check does not take one block, the block runs with one
    companion. `--all-laws-all-blocks` is the old way. `scripts/dev/pf3/pre_paper_tests_v1p13.cmd` (steps 2 to 4).
    `tests/test_loo_lawcheck_per_block.py`.
  - Not changed: the shipped low-backlash list. An entry (`449:ZCAM03368`, Rose River Falls) changes the list's
    fingerprint, which is in every Mastcam-Z block's alignment settings, so each such block would be aligned again at
    its next run. Held for the freeze-4 realignment.

### Changed
- `tests/test_package.py`: a development version needs the release's changelog section, not one of its own.
- `docs/roadmap.md`: the fiducial floor is 273 µrad (0.81 px) and the RSM precision 224 / 175 µrad (were the
  superseded 149 and 241 / 164).

## 1.1.2 — 2026-12-05

(Christian, 5 Dec 2026, 09:16: "You lll need to rerun the 1.1.1 versions, so let's make this next one 1.1.2." The work
of 5 Dec on top of 1.1.1's last bundle (z78); every station is made again by `--remake-older 1.1.2`.)

### Added
- z105 (7 Dec 2026, 09:40; Christian: "a heat map of the left and right navcam where the fiducials are imaged in their
  frames" / 09:33: "the make_figures format ... include it in make_figures. The color axis can be relative and show
  zero as the lowest values. Use 128 pixel cells"): `plots.plot_fiducial_coverage` / `fiducial_coverage_rows`, made by
  make_figures (`navcam_fiducial_coverage_<tag>.png` + .json, `--deck-detections`, default pf3 test 6's
  deck_detections.csv under RPP_FREEZE_ROOT).  pf3 test 6: 15 % of each eye's detections in the top half, 3 % in the
  top third; 28 % (NL) and 32 % (NR) of the 128-px cells empty.
- z104 (6 Dec 2026, 18:40; Christian, 18:14: "Run a test using the z34 deck pans and judge if it agrees with ncam"):
  `scripts/dev/pf3/zcam_pointing.py`: each Mastcam-Z 34 mm deck frame (19 Nov targets; sol 965 deck pan with the 24 Nov
  rigid VFs) predicted through the chain at its RSM angles, the Z34 focus law and the sol 965 refit's mounts; a rotation
  fitted per frame; the RSM pointing precision from the scatter within each pan (fit noise out) and from ZL/ZR pairs,
  judged against the Navcam's 13.8 / 9.4 mdeg.  Cloud first look on the 15 frames whose labels were cached: pitch 11.5,
  yaw 9.2 mdeg (Navcam 13.8, 9.4) - agrees, but too few frames to lean on.  Special task `zcam_pointing`.
- z103 (6 Dec 2026, 18:20): thermal_split converts px <-> mdeg with the law's focal length (2952 px, 1 px = 19.4 mdeg at
  the image center), not 2305 px.  The pointing_split pixel numbers project through the real cameras and are unchanged.
- z102 (6 Dec 2026, 18:05; Christian, 18:00: "Oeb zcam should use both the z34 mosaics"): Sol0011_Z34 (Butler Landing,
  Mastcam-Z) takes sol 3's 34 mm 360 (142 pairs, sequence AUT_04096, named site 1 drive 52 from before the site counter
  moved to 3 without a drive) with sol 11's 54 pairs: `--sols 3 11` and both patterns (392 frames, checked against the
  block).  Label kept.  Added to the z98_six special remake (panorama step; its terrain is the block's).  Open: the
  automatic Z34-station rule (`zcam_companions`) still misses AUT_ sequences and frames named before a site change.
- z101 (6 Dec 2026, 17:30; Christian, 16:58: "Prepare a test to measure those [temperature terms] from both the deck and
  block joints"): `scripts/dev/pf3/thermal_split.py`.  A: the deck per-image rotations (pointing_split_z100) against
  temperature - pooled, with the sol trend held, within sol, head/rig parts.  B: every finished block's Navcam frames,
  adjusted pose vs the chain at its RSM angles with the station frame out, against T with station fixed effects.
  C: each frame's tie points fitted with a rotation and a principal-point shift together (separable over the full
  field), the shift against T with block fixed effects - tells a thermal principal-point error from a thermal mounting
  rotation.  Deck part on the full PC run (1,610 images): NL yaw -0.32 +- 0.10, NR pitch +0.38 +- 0.11 mdeg/C with the
  sol trend held (T and sol uncorrelated, r = 0.0); within-sol slopes too weak to tell.  Special task `thermal_split`.
- z100 (6 Dec 2026, 15:40; Christian, 15:22: "Does fitted correction largely remove the mast offset and rotation
  differences of the label and this parameters?"): pointing_split also fits each image's full pose (rotation + camera
  shift) through the same camera, so the label's and the model's intrinsics are scored apart from their camera
  positions (on the deck, 1-2 m, a few mm is not taken up by a rotation); it reports the camera shift and the fitted
  rotation's slope with temperature per eye.  Cloud run (531 images): label 4.33 / 1.89 / 0.63 px (as is / rotation /
  pose), RPP model 1.29 / 0.54 / 0.47 px, floor 0.42 px; label camera shift median (0.0, 2.1, -2.3) mm in camera axes,
  ours (0.1, 0.2, 0.0) mm; RPP rotation vs temperature about 0.6-1.0 mdeg/C at 3-4 sigma (NL pitch, NR pitch and yaw).
  Special task `pointing_split_2` (`_transfer\pointing_split_v1p12b.cmd`, output pointing_split_z100).
- z99 (6 Dec 2026, 14:25, Christian: "Build a test and put in the rpv run after the pda [test]"): the pointing split.
  `scripts/dev/pf3/pointing_split.py` takes every pf3 test 6 deck image with 3+ rigid targets: the targets through the
  label CAHVOR(E) and through the RPP model (promoted Navcam law + deck_joint chain at the label's RSM resolver angles),
  each as is and with the image's own rotation fitted (pointing removed, intrinsics kept); the resection is the floor.
  The fitted rotations are then explained by nested models of where the error enters the chain (camera mounting per eye
  or on the head, RSM azimuth/elevation zeros, a ROVER_NAV_FRAME rotation, cos(el) droop and temperature), each judged
  cross-validated over sols, in rotation and in pixels.  Writes pointing_split.md/.json, per-image CSV,
  pointing_corrections.json (proposals; nothing reads it) and two figures.  Special task `pointing_split`
  (`_transfer\pointing_split_v1p12.cmd`) waits for deck_promptda_large_2's exit line, then runs.  First run on the
  531 images whose RSM angles were cached: label 4.33 px as labeled, 1.89 px with each image's rotation fitted (floor
  0.42 px); RPP model 1.29 px, 0.54 px with each image's rotation fitted.  The first look's "constant -82/+99/-26 mdeg"
  compared the deck resection (law camera axes) with the label's axes and so held a camera-frame difference, not only
  pointing.
- z98 (6 Dec 2026, 14:05, Christian: "Bell Island still has the large vertical [fringes] like what appears on marble
  mountain. What is the cause?" / "Rerun the six primary ones first to prove we have a clean process"): **no ground plane
  beyond the mesh**.  The streaks above Bell Island's crest are drawn on the fitted ground plane (panorama depth label 4,
  88-280 m), not on the mesh.  0.99.20 ends the plane with the mesh (radius = inner = 75 m: it catches no ray), but
  `Scene.set_sky_sphere` (0.97.0) widened it to the 300 m sphere again, so a 75-300 m ring of a steep whole-block
  plane (Bell Island 14.9 deg, 6.7 m rms; Marble Mountain 9.3 deg, 9.4 m rms) stood above the near crests; the frames'
  crest colors were laid on it as vertical streaks, and where it rose into the sky as sky-colored slabs and arcs.  It
  also passed 300 m to `ods.far_rim_blend` as the mesh radius, so the far field never joined the rim as ground
  (Bell Island rim ground share 0.06).  Now the plane keeps the mesh's radius, and no plane ray points up.  Model check
  watch v2: `beyond_mesh` (plane share, tilt, rim ground share), warning above 0.05 % of the panorama.  Special remake
  `z98_six`: the six again, panorama step only (mesh.py unchanged since z90; depth maps and mesh.ply kept).
  `scripts/dev/remake_check/check_remakes.py`: one table of each fix's measure per station after a remake.
- Bundle z97 (6 Dec 2026). Hazcam 0 points, from the remakes' `lost_at` counts (Sol0474, Sol1454): of ~667 sample
  points a Hazcam sees, 579-614 are seen by that one frame only - the other Hazcam eye never sees the same spot, so
  no point can form (the 3 px limit of z90 never came into play). Likely cause: the visibility ray starts at the
  camera center, inside the CAD model's camera housing. `rover_fit.triangulate` starts it `VIS_START_M` (10 cm) out
  along the ray, and records `sees_by_frame` to confirm.
- Bundle z96 (6 Dec 2026). The Large Prompt Depth Anything run of 10:37 computed no pair: it read the cache the 5 Dec
  Small run had written while no model loaded (every pair SGBM). `added_hardware.py` keeps one cache per weights
  (`stereo_promptda_vitl`), records in each how many pairs the model made, and makes again a cache with none. Special
  task `deck_promptda_large_2` runs it once more. `aligning_v1p10.txt`: Chal Rocks Large, Airey Hill and Hippo Pools
  commented out (Christian, 13:23: "build this from their current alignments").
- Bundle z95 (Christian, 6 Dec 2026, 09:35-09:38: "a round two to fix the remaining side face problems"; "clarify the
  precise differences between the mesh and the surface ... compile notes about this process and terminology").
  - `docs/3d-assets.md`: the terms (MVS depth maps, fused point cloud, reconstruction mesh `mesh.ply`, rendered
    depth maps, ODS panoramas, viewer terrain mesh, rover model, full-3D model), the chain that makes each, and which
    asset a code change reaches.
  - `view_face_patches` from several viewpoints: after the mast, the other places the panorama's frames were taken
    (`VIEW_PATCH_OTHER`); a face square whose corners lie within 3 cm of an earlier patch is not made again.
    Rockytop with Sol0477's and Sol0464's frames: 47 faces (26 from the mast, 17 from 4.1 m, 4 from 5.6 m).
  - `split_held_walls` before the wall guard: unsupported walls pinned by two or three measured corners are cut
    (longest-edge bisection, edges to 6 cm), and the pieces by the mast's rocks that still carry under 25 % fused
    points are taken out (`WALL_OPEN`): an unmeasured rock side is left open, not draped to the ground. Rockytop:
    58 pinned walls, 204 pieces (1.2 m2) opened. The guard moves vertices along up only, so it could not turn a
    curtain whose foot is held straight below its top into a slope.
- Bundle z94 (Christian, 6 Dec 2026, 09:35).
  - Sol2022 was not remade because Hippo Pools is in `aligning_v1p10.txt` (waiting for an alignment after pf3), so
    the heavy pass left all four Hippo Pools stations out. A station of `SPECIAL_REMAKE` no longer waits there: it is
    remade from the alignment its block has.
  - Prompt Depth Anything: the 5 Dec run loaded no model - PromptDA builds a Large network unless told the encoder,
    so the Small weights failed ("Missing key(s) ... pretrained.blocks.12") and every pair kept SGBM.
    `added_hardware.py` now passes the encoder from the weights' name. "Load the base sized weights, not the tiny":
    PromptDA publishes Large and Small only, so both launcher modes take Large (`quick` = Large on the CPU). New
    special task `deck_promptda_large` runs it once (the GPU if there).
- Bundle z93 (Christian, 6 Dec 2026, 06:26: "along-the-view surface as real geometry: replace the draped face with a
  mesh built directly from the mast's range image, joined to the rock top along its edge"). `station_mesh.
  view_face_patches`, after `view_faces` and before the wall guard: the mast's range image (0.25 deg bins) is meshed
  as a grid - a vertex per bin at its measured range, two triangles per bin square, none across a range jump (Turk &
  Levoy's rule for range images); its steep squares in connected faces (30+ bins, 12+ cm tall) within 6 m replace
  the sheet's triangles there: those on or in front of the measured face, the steep ones up to 20 cm behind it (the
  drape inside the rock), and steep ones hanging in front within 4 bins of a face. The ring between patch and sheet
  is closed by a Delaunay triangulation of both edges in the view's angles, kept inside the hole, bridging both
  edges, edges up to 10 cm and no range jump - so a face's lower edge against the ground behind or below it stays
  open (an overhang does not reach down). Triangles behind the face (the blind side) stay for the wall guard.
  Rockytop Sol0474: 24 faces, 5,433 sheet triangles out, 14,822 patch and 1,239 ring triangles in, 5.7 s.
  `RPP_VIEW_PATCH=0` turns it off.
- Bundle z92 (Christian, 5 Dec 2026, 21:26: "Treat large rocks as both 2.5d from above and 2.5d along the view
  direction"). `station_mesh.view_faces`, before the wall guard: a second 2.5D field - the range of the nearest fused
  point along each ray from the pivot (0.25 deg bins, 10th percentile of at least 3 points) - places the sheet's rock
  faces within 6 m of the mast: a face vertex nearer than the measured surface on its ray moves back onto it, and a
  face triangle whose middle still hangs in front is cut along its longest edge (conforming bisection, up to 4
  times) with the new vertex put on the measured surface; no move beyond 0.30 m + 5 % of the range. Rockytop Sol0474
  (its own frames' depth maps): 70 faces in front -> 32, 114 vertices moved (median 8 cm, at most 19 cm), 178
  triangles added, 1.7 s. Other viewpoints (the context frames' centers) are written but off (`VIEW_OTHER_POINTS`).
- Bundle z91 (Christian, 5 Dec 2026, 21:18).
  - "Include rear hazcams only for context": every `--fill-cameras` of `single_sites.json` gains R (F -> FR,
    NF -> NFR) - the rear Hazcam frames of the station, taken within 2 h of its frames, color only ground the
    panorama's own frames do not see; their rover mask, else the posed rover model's silhouette, is applied. The
    dense clouds are not changed.
  - "Upload all remade stations once complete and checked out. Don't make me ask you to add them back in":
    `web.unhide_remade` - a station in `panos_hidden.json` that was remade after it was hidden (`remade.json`
    "finished" later than its `hidden_at`, else the file's time) and passes the publish rule is listed again.
- Bundle z90 (Christian, 5 Dec 2026, 20:44-20:46).
  - The early remake (`SPECIAL_REMAKE`, tag `z90_six`) remakes the mesh and the panoramas only; the per-image depth
    maps are kept (nothing downstream reads them). South Arm (`Sol1412_Z34`) added second.
  - "Hazcams are important and should not be dropped": in the rover fit's triangulation a Hazcam observation is
    held to its own limit (`RESID_MAX_HAZCAM_PX` = 3 px against 1.5 for the Navcams), and the observation dropped
    first is the worst against its own camera's limit. The body placement still uses Navcam points alone.
- Bundle z89 (Christian, 5 Dec 2026, 20:30).
  - "At the next update regenerate all five": `single_sites.SPECIAL_REMAKE` - Sol0474, Sol1454, Sol0052, Sol1965,
    Sol2022 made again whole (the dense cloud stays) first in the heavy pass, once for the tag `z89_five`
    (`remade.json` "tag"; a failed remake is not tried again for the tag), then finished and published.
  - "Tell me about the hazcam 0 points issue": `rover_fit.json` `hazcam_points.lost_at` counts where the Hazcam
    observations are lost (seen by one frame only, flat reference patch, match failed, dropped on residual, kept).
    Records only; the fit is unchanged.
- Bundle z88 (Christian, 5 Dec 2026, 19:28-19:29).
  - Special tasks (`single_sites.SPECIAL_TASKS`, done once each, recorded in `single_sites\special_tasks.json`), run
    at the start of the heavy pass: publish Sol1454 once it is made on 1.1.2 (live unless terribly wrong - the job of
    `publish_sol1454_when_done_v1p12.cmd`); start `deck_promptda_v1p12.cmd quick` in its own low-priority window
    unless its result is already there. A task that fails is logged and the pass goes on.
  - Prompt Depth Anything made fail-proof: no torch, no PromptDA package (the transformers port is tried), a model
    that does not load, a pair it fails on or a GPU out of memory (the next pairs on the CPU) never stops the run;
    those pairs keep SGBM and the last log line counts the pairs that really were Prompt Depth Anything. The
    launcher logs every install step and goes on, and writes `_transfer\deck_promptda_status.txt`.
- Bundle z87: `added_hardware.py --pda-device cpu` and `deck_promptda_v1p12.cmd quick` (the small model on the CPU, beside
  a dense step on the GPU; Christian, 18:17: "a lighter ... version of prompt depth anything to get initial estimates").
- Bundle z86 (Christian, 5 Dec 2026, 18:16: "Publish them as they finish unless there is something terribly wrong").
  `single_sites.terribly_wrong` holds a finished station back only for: no panorama or model check, a check that did not
  run, a fitted ground plane, the rover model away from the pivot, or check values several times past the flag limits
  (`TERRIBLE`). Other flags are published and printed. Launcher `_transfer\publish_sol1454_when_done_v1p12.cmd` waits
  for Bell Island's "Sol1454 done" and publishes it (the main launcher makes it with --no-upload).
- Bundle z85 (Christian, 5 Dec 2026, 18:07-18:10).
  - "Every finished station should go live until I ask to take it down": `single_sites.PUBLISH_EVERY_FINISHED` -
    `--publish-passed` publishes a finished station whatever its model check says and prints the flags; a station comes
    down by name only (`panos_hidden.json`).
  - `scripts/dev/rover_model_study/added_hardware.py --depth promptda`: the deck pairs' depth from Prompt Depth Anything,
    prompted with the pair's SGBM depth, the posed model and - "You can use the fiducials and VFs as the metric
    prompts" - the surveyed deck targets and vicarious fiducials of `rover_vf_points.json` visible in the picture (the
    differential bar's targets are not in it and stay a check). Writes a new file; the package's added-hardware data is
    not touched. Launcher `_transfer\deck_promptda_v1p12.cmd` (GPU; PromptDA in its own environment).
- Bundle z84 (Christian, 5 Dec 2026, 17:42).
  - **Spikes stopped where they are made** ("The 474 rock looks less spicky, but it still has spikes. Please nip those
    in the bud wherever in the processing chain those are added"; the rule of 3 Dec: not in the MVS, not real). At the
    Rockytop rock (Sol0474, azimuth 345-5 deg, 2-4 m) the station's 3-view MVS points carry none of the 147 tall
    slivers in `mesh.ply` and 29 of the 307 in the published terrain; all of them stand in the rock's blind side.
    - `rpp.ibr.mesh.clean_arrays`: the support step judged a triangle by its centroid less half its longest edge, so a
      0.6 m sliver standing on one point passed. A steep triangle longer than twice the tolerance now needs half of 10
      points on it within the tolerance of an MVS point (`SUPPORT_SLIVERS`). Sol0474: 107 of the 147 slivers dropped,
      0.07 % of the triangles within 6 m, all steep, long and unsupported.
    - The rock faces' Poisson patch in the near zone is checked the same way after its rim is snapped onto the height
      field (the snap moves vertices after the support step).
    - `rpp.ibr.station_mesh.relax_unsupported_walls` (`WALL_GUARD`): the sheet's steep, tall triangles that the fused
      points do not carry are let down - their vertices away from every point, and such vertices two rings round them,
      take their neighbors' mean height (along up only); every vertex near a point stays. Sol0474 near the rock (the
      station's MVS points standing in for the block cloud): 432 unsupported walls to 48, at most 0.97 m moved; the 48
      left have all their corners on points (a gap between the rock's top and the ground behind it). Recorded as
      `top_sheet.wall_guard`; the model check warns above 150 left.
  - **Viewer** ("Take down which hazel and Taylorfillet panaramas ... The name in the station bar should match the blue
    circle name"): `panos_hidden.json` beside `panos.json` lists stations publish leaves out and takes off the list
    (Sol1412_Z34, Sol1618_Z34). A station's blue disc is drawn again with the station list's name when its panorama was
    rendered under another (`web.disc_named`: Sol1412_Z34 "Witch Hazel Hill" -> "South Arm"), as
    `<prefix>_nadir_mark_<name>.png`.
- Bundle z83 (Christian, 5 Dec 2026, 12:22: "Take the most straight forward improvements and deliver a new rpv process
  version that the run can pick up"). The model check's record (`<label>_model_check.json`, and one line a station in
  `model_checks.json`) now carries, beside its flags, `provenance` - the RPP version, the git commit of the checkout
  (read from its git files; worktrees too), a hash of every camera-model `.json` under `RPP_CMODS` with each
  `*_rig.json` by itself (a promoted rig shows as another hash), and the sky model file in use with its sha256 - and
  `watch`/`warnings`: steps whose records say "failed" or "error" (the fallbacks the station run logged and kept), a
  rover fit with 0 Hazcam points although Hazcam frames were given, a rover shadow relit in none of its frames, a sky
  model skipped or of features other than 2, and the terrain's median brightness by phase angle about the antisolar
  point (`opposition.ratio`: 2-10 deg over 25-40 deg; a warning above 1.30). Warnings never stop publishing; the flags
  alone decide it, as before. Sol0052 on z82: ratio 0.95 (no surge), and the warning "0 Hazcam points although 2
  Hazcam frames were given". No pixel changes: `SAME_PRODUCTS` maps z83's code hash to z82's, so nothing z82 made is
  made again.
- `rpp.ibr.rover_swap` and `rpp single-sites --zcam-rovers` (Christian, 5 Dec 2026, 10:39: "the zcam Rover texture is
  ugly, so swap out with the nearest sites good texture until they are remade"): every Mastcam-Z version on the
  viewer shows its rover with the texture of the nearest good Navcam station in sol (`rover_swap.good_donor`: a
  Navcam station made by 1.1.1 or later, its own rover part, a model check without a flag). Both rovers are brought
  into the rover's frame (`rover_deck.json`, the station frame of `ods.json`), a rigid fit on the triangles' centers
  takes out what the poses leave, and a triangle takes the other's texture coordinates where the nearest triangle
  lies within 12 mm, faces the same way and is of about the same size; the rest (the arm, the head, wheels that stand
  otherwise) keeps the station's own texture. The geometry is the station's own. Sol1965 with Sol0052's texture: 96 %
  of the area (187,439 of 201,198 triangles), the poses 48 mdeg and 0.9 mm apart after the deck fits. A station made
  again by 1.1.2 keeps its own rover. After every publish with `--upload` the Mastcam-Z rovers move to a nearer good
  texture where one came in (`--no-zcam-rovers` to leave them). `--viewer-keep-zcam` with `--viewer-only`: the
  Mastcam-Z versions stay listed ("Leave the existing zcam sites and hide the rest until related remade").
- `rpp single-sites --publish-passed`: a station is published only when its model check raised no flag
  (`single_sites.passed_check`; Christian, 5 Dec: the viewer shows "the recently updated versions if they pass quality
  tests"); one with a flag, or without a check, keeps what the viewer shows. `--viewer-only LABEL ...`: the viewer
  lists these stations and no other ("For now the rpv viewer should just show the five minus Sol1454"); the list
  before is kept as `panos_before_viewer_only.json` beside `panos.json`, and a later run of a station puts it back.
- `scripts/dev/pf3/deck_baseline_fit.py` and a Navcam rig file with the baseline from the archive deck pairs
  (Christian, 5 Dec: "fix the current models to account for the resulting systematics"): with the rig rotation and the
  cameras in use held, the surveyed deck targets fit both eyes with a baseline 491 +- 35 ppm longer (629 pairs:
  423.731 mm for 423.523). Rotation and length fitted together: yaw 0 +- 3 mdeg, length - 534 +- 189 ppm in scale,
  correlation 0.97 - the yaw is held. With the new length the targets triangulate at - 18 +- 48 ppm (was - 509), the
  differential bar at + 222 +- 148 (was - 269). The file is NOT promoted by the code: `_transfer\navcam_rig_deck_scale`
  and `promote_navcam_rig_deck_scale_v1p12.cmd`.
- `scripts/dev/photometry/frame_edges.py` (Christian, 5 Dec 2026: "the disagreement between frame edges, which si
  probably visible in the wide fov ecams and possible z34. study this and keep track of it"): each frame against the
  model rendered from its own pose, on sunlit measured terrain, the frame's center taken out - the radial profile, the
  four edge strips, the slopes against the phase and emission angles. First numbers (Sol0052, Sol0474, Sol0477,
  Sol1965; 10 Navcam and 5 front Hazcam frames): a Navcam frame is 0 - 8 % under the blend beyond 0.7 of its half
  diagonal (median 2 %), a front Hazcam 8 - 21 % beyond 0.8; no consistent slope with the phase angle inside a frame
  (within 3 % per 10 deg, both signs); red against blue + 1 to 5 % at the edges.
- `scripts/dev/pf3/deck_rig_tri.py` (the audit's note of 5 Dec: "Triangulating with the deck rig would test it"): the
  surveyed deck targets triangulated from test 6's detections with the block law's rig and the deck law's. 642 pairs:
  the rig in use - 509 +- 48 ppm; with the deck joint's yaw rates (5.8 mdeg lower after sol 250) - 145 +- 52 (sol 250
  on: - 66 +- 59); with the deck law as fitted (its intercept + 2.95 mdeg: 2.4 mdeg lower) - 339 +- 49. - 67 ppm per
  mdeg of rig yaw. Against the targets' range the offset does not grow as a yaw error would (+ 275 +- 306 ppm per m;
  yaw alone - 419, a baseline error 0): a baseline 0.22 mm longer fits as well.
- `src/rpp/data/terrain_sky_model_v2.npz`: the terrain / sky model trained on every processing state of the 22
  painted strips (Christian, 5 Dec 2026: "the training set should learn the annotations of the images under several
  different processing conditions from raw un blended to patially cleaned"): the finished panorama of each, and for the
  seven strips that have one (Sol0052, Sol0474, Sol0477, Sol1454, Sol1965, Sol1968_Z34, Sol2009) the strip before the
  sky steps, after the fill, after the evening and the heal, and after the skyline fit - one set of labels, a station
  counting once whatever its states; features 2. Leave one station out, scored on the strip before the sky steps
  (what the run asks the model about), painted terrain right / painted terrain in the sure sky at 0.5 deg and 0.9:
  the recipe of 1 Dec 0.00 / 54 % (Sol0052), 0.75 / 6.5 % (Sol0474), 0.79 / 4.8 % (Sol0477); features 2 alone 0.998 /
  0, 0.854 / 1.7 %, 0.948 / 0.007 %, 0.989 / 0 (Sol1454), 0.902 / 4.1 % (Sol1965), 0.905 / 0.35 % (Sol2009); every
  state 0.998 / 0, 0.890 / 0.9 %, 0.954 / 0, 1.000 / 0, 0.923 / 0.64 %, 0.936 / 0.14 %. Painted sky right 0.977 to
  1.000 throughout. The model in use since 1.1.2 (Changed, below).
- `rpp.ibr.orbital_horizon.DemStack` (several terrain models as one: the Mars Sample Return HiRISE mosaic over the
  crater rim and the west before the Mars 2020 landing mosaic) and `range_map` (the orbital terrain's range per azimuth
  and elevation from any place; Christian, 5 Dec: "look into using the msr dtm to improve the horizon location and a
  range map from a given location"). Sol1454, Sol1965 and Sol2022 lie inside the MSR mosaic, 7 to 11 km from its
  edges. `_transfer\cut_dtm_msr_v1p11.cmd` cuts both mosaics into tiles.

### Changed
- **The sky model of 5 Dec is the model in use** (Christian, 5 Dec 2026, 09:21: "Sky model v2: promote because it
  looks better"): `sky_model.model_file` returns `terrain_sky_model_v2.npz`; `RPP_SKY_MODEL=1` gives the model of
  1 Dec. With it the sure-sky rule below is on for every station.
- **The opposition correction is off in the images a block is processed into** (`radiometry.apply_phase_correction`
  False; Christian, 5 Dec 2026, 09:21: "I agree in keeping the opposition out of the source 16 bit images and make it
  a post correction"). It was on at half strength for a block processed since 2 Dec. A block whose saved settings say
  True keeps it, and its frames say so (Fixed, below). The correction as a display step is not built yet.
- The sky model can make the sky steps clean a seam (5 Dec 2026; Christian: Bell Island's "pale sky patches should be
  smoothed", "the sky does not need to be tracible to the radiometric source images"). At Sol1454 the model called the
  slabs by the sun sky (P 1.00 from 2 to 28 deg, its land top at 0.5 deg) - but it could only lower the eye's sky
  weight, and `even_sky` took the seams between frames for a skyline at up to 19 deg. Now the model is asked before
  the sky steps (`sky_model.judge`); where it is sure of sky (`sure_sky`: 2 deg and more over its land top, smoothed
  sky chance 0.97 and more) a sharp step is no skyline for `even_sky`, the pixel is never terrain for `skyline_sky`
  and takes its fit, and `restore` does not bring back a sure-sky pixel that is far from the cleaned sky (0.06 to
  0.12 in log). The sure sky then grows down each column to 0.5 deg over the land top, as far as the chance holds
  and the strip's brightness has no step of 2 % over two rows (the 2 deg alone left the slabs' feet as a band with a
  hard upper edge along the horizon; a far hilltop the model missed is a step: leaving one station out, no painted
  terrain pixel in the grown sure sky at five stations, 86 - 96 % of the painted sky). On the eyes rebuilt at half
  size from the strips of Sol1454, Sol1965, Sol2022, Sol2009, Sol0474 and Sol0052: every painted terrain pixel as the
  frames colored it (old and new), Sol1454's slabs gone but for a patch 2 deg tall under the sun (az 285-305, where
  seams between frames stop the growth), the sky weight ending at 3 - 5 deg in place of 19 (az 240-360), Sol2009's
  dark hole and slabs gone but for teeth and a pale strip at seams (az 45-95, 108-123). What is left needs the seams told from the scene's steps -
  `..._presky_strip_frames.png` of the next station runs. Only with a model of features 2 (below): with the model
  of 1 Dec (`RPP_SKY_MODEL=1`) nothing changes.
- The sky model's features are the same on every processing state of the strip (`sky_model.features`, version 2).
  The model of 1 Dec was trained on finished panoramas and asked about the strip before the sky steps, where the
  pixels no frame colored are black: Sol0052 (frames end at 8 deg) had its reference sky color from black, and every
  painted far-terrain pixel the model was asked about came out sky (leave one station out: terrain right 0.00, 54 %
  of it "sure sky"; Sol0474 0.75, Sol0477 0.79). Now a pixel no frame colored takes the strip's reference sky color
  before any feature is computed, and a strip whose frames end below 20 deg takes the reference from its highest
  imaged far pixels. A model file says which features it was trained on (`feature_version` in its meta; 1 without).
- `rpp mesh` stops with exit 2 when the dense cloud is empty or cannot be read (`--allow-no-points` for the old
  behavior). Bell Island Sol1454's remake of 4 Dec was built from the block `mars2020_sol_1451_bell_island`, which
  has no dense cloud: "Read PLY failed", 0 points, a tilted ground plane for a terrain, exit 0 - and no flag, since the
  plane agrees with the panorama projected on it. The model check now flags a terrain record without support points
  ("the terrain has no measured surface").
- Deck fiducial figures: the pose-fitted squares are off (`fiducials.SHOW_FITTED_POSE`; Christian, 5 Dec: "turn off the
  pose fitted case"; the fit's numbers stay in the JSON); the mast chain comes from the newest pf3 deck joint's
  `eod_report.json` when there is no chain file (`fiducials.chain_from_eod_report` - the figures of 4 Dec drew the pf3
  cameras through the chain of 7 Nov); a fourth model can be drawn, a station's own camera and pose
  (`res["station_model"]`, triangles).


### Fixed
- CI gates on z82: the three pyflakes errors (`sky_model.py` unused `p` and `x`, `rover_swap.py` unused `List`) and
  `sky_model.model_file` reading `RPP_SKY_MODEL` through `os.environ` when `rpp.env` failed (the env-variable rule);
  it reads `rpp.env` only. The launcher word `sky1` still works (`rpp.env` reads the environment).
- The opposition (phase) correction is tracked with the frame and can be undone (Christian, 5 Dec 2026: "Look at he
  backscatter correction too and make sure it is tracked, tracible through the chain and reversable when needed").
  A 16-bit station frame's metadata gave "every factor between the stored values and radiance" as one factor per
  channel (`ToRadianceDivideBy`) - with the correction on, each pixel is also divided by a gain of its phase angle
  (x 0.86 to 1.13 at half strength), and the frame did not say so. Now the image's record keeps the Sun's direction
  in the camera frame with the model, the strength and the direct share (`phase_correction.sun_camera`),
  `rpp.phase.gain_from_record` rebuilds the gain map from the record and the camera model (stored value x gain = the
  value before), and the frame's XMP has `PhaseCorrection` and names the gain in `Product`. A block processed
  before 2 Dec keeps the correction off (its saved settings have no such key): the stations checked so far have none.

## 1.1.1 — 2026-12-03

(Christian, 3 Dec 2026, 14:06: "bring all the last few z48 to now versions together and double check for bugs ... the
next version will be v1.1.1".  1.1.1 is the 1.1.0 development below - never tagged on its own - with the work of 2-3
Dec.  The review of every reported issue against its fix: project doc `claude/review-2026-12-03-v1p1p1-...`.)

### Changed
- The rover's shadow is relit in the station's own frames (4 Dec 2026, evening; Christian: "Use the comparison of the
  original and rendered images to know if the process is really working and how to improve it"). Sol0474's renders
  against its frames: where the rover's shadow lies by Betty's Rock, the full 3D ground and the panorama were smeared
  streaks with the mast head's shadow as a pale "ghost" - the masks take the shadow out, and 68 context frames of four
  other stations, 10 - 20 m off and at grazing angles, colored that ground before 3 Dec's relit pass came (it found
  17 texels left to color); the front Hazcam's render was smears over most of its foreground. Now the station's own
  Navcam and front Hazcam frames are relit before the panorama is rendered (the rover masked out:
  `shadow_fill.relight_sources`, `SourceImage.relight`), so the panorama, the full 3D texture and the frame renders all
  take the frame's own ground at full resolution; the old pass is not made then (record: `rover_shadow_fill`
  `relit_in_the_frames`; `ods.json` `shadow_relit`). `relight_factors`: the modeled outline is snapped to the frame's
  own within 16 px (the brightness between the shadowed and the lit levels nearby); the gain is a harmonic field in
  log from the local lit / shadowed ratio along the snapped outline (held within 0.8 - 1.25 x its median), not one gain
  per frame; the penumbra (3 px) takes the local lit level over its own; a pixel the mask took away comes back only as
  part of the shadow and with the shadowed regolith's color (log R / B within 0.25: rover hardware the model lacks or
  misplaces is near neutral). Sol0474 NLF_0474_0709026308, relit ground inside the outline over lit ground outside, per
  tile: one gain 1.04 - 1.05 with a quarter of the tiles 12 - 15 % off; now 0.97 - 0.98 with 5 - 8 %; FLF 0.95 - 0.96,
  8 %. 0.5 s a Navcam frame, 3.6 s a 5120 px Hazcam frame; 3 - 11 MB of parameters a frame. Picture:
  `Sol0474_rover_shadow_relit_frame_vs_model.jpg`.

### Fixed
- The ground showed through the bottom of the rover's wheels (4 Dec 2026, late evening; Sol1965's front Hazcam frames
  against their renders): where the frames show the inside of the front wheels' treads, the renders showed patches of
  lit ground. The terrain under the rover is laid over ground no frame sees - under a wheel it is interpolated from the
  ground around it, which stands higher than where the wheel presses in - and it ran through the bottom of the model's
  wheels: at Sol1965 1 - 3 cm above the treads of the four wheels the rover fit did not move (the two it moved onto
  their own points sat on it, 0.5 cm), up to 5 cm at Sol0052 and Sol0477; the renders and the viewer draw the nearer
  surface. Now a terrain vertex inside a wheel's outline (along the rover's z) and above the wheel's lower surface goes
  down onto it, 3 mm under the tread (`rpp.ibr.wheel_seat`; deeper than 6 cm: left, the model's wheel is elsewhere) -
  in the scene as it is loaded (`rpp.ibr.mesh.seat_scene_wheels`, both runs: the panoramas, the rover texture's view
  tests, the photometry maps) and in the full 3D model's terrain sheet (record `wheel_seat`). Sol1965: 1,534 vertices
  of the scene's terrain moved down (at most 40 mm), 209 of the sheet's (35 mm); the model's pixels behind the terrain
  in the front Hazcam views 0.59 % -> 0.01 % (FLF) and 0.81 % -> 0.00 % (FRF). The wheels' inner bottoms, hidden by the
  terrain from every frame until now, get their color from the Hazcam frames when the rover part is made again.
- Saturated whites on the rover, the remade Sol0052 (4 Dec 2026, evening): a blue-violet strip stayed on the deck behind
  the bracket by the mast's foot (RGB 174, 177, 252), and light blue speckles and rims on the whitened deck. The red
  stops at a level that follows the flat field (NRF_0052_0671568487: 23,800 near the center, 36,000 - 37,000 toward
  the edges), so one level for the frame missed the center. `tinted_saturation_mask` now takes the level by r^2 from
  the frame's center (`TINT_RADIAL`, never falling outward), at 0.90 of it (was 0.93); the clearly tinted bright
  pixels themselves count (`TINT_CORE_CANDIDATES`); the plateau's noise inside the found pixels (`TINT_SPECKLE`) and
  the blue rims where a saturated white blurs into a black target or a hole (`TINT_FRINGE_PX` 3) join them; a band of
  15 px about bright blue-dominant pixels outside the rover is left alone (the mask's edge in the sky); a frame needs
  0.1 % of its rover pixels as candidates (was 0.02 %: FLF_0052_0671563995, not saturated, had a sky band whitened).
  Sol0052's five deck frames: visibly blue rover pixels 8,057 -> 452, 8,500 -> 2,706, 29,714 -> 12,709 (the rest:
  the deck in the arm's shade, a true blue cast), 14,295 -> 4,273, 16,192 -> 3,869.
- Station mesh, the pocket behind Betty's Rock (the remade Sol0474, 4 Dec 2026, evening): 719 needle-like triangles,
  up to 1.08 m tall and under 5 cm across, stood in the lowered pocket - the bubble's stray fused points made a few
  of its cells measured, and `membrane_fill` lowered the pocket around them. Small cells the pocket encloses
  (`MEMBRANE_ISLAND_M2` 0.02 m2) now take part: an island at most 15 cm over the membrane is seen ground and holds it
  (solved again through it; Sol0477's steep, sparsely seen slope, where the low rim's plane had cut 17 cm under its
  measured cells, is now lowered by 3 cm at most); one standing higher is lowered with the pocket when it would stand
  taller than wide (`MEMBRANE_ISLAND_TALL`), else it keeps its height (a small rock whose top was seen). Record:
  `islands`, `islands_held`, `islands_lowered`. In the remade sheet, 98 % of the pieces standing over the pocket's
  floor are within the island area.
- Tests: the rover-model test listed the removed parts exactly and failed on 1.1.1's pin and wedge.

### Added
- Which frame colored each pixel of the horizon strip before the sky steps (5 Dec 2026, a study of Bell Island
  Sol1454): `<prefix>_ods_left_presky_strip_frames.png`, 16-bit, 0 = no frame, else 1 + the frame's index in
  `ods.json`'s `sources` (`ods.PRE_SKY_FRAMES`). Nothing else changes. Bell Island's panorama has pale slabs and a
  "wave" in the bright sky by the sun (az 260-340 deg, up to 19 deg): the frames there disagree on the sky's brightness,
  their seams are sharp steps, `even_sky` takes the steps for a skyline, the sky weight ends at 19 deg and the cleaning
  keeps everything under it as land (850 deg2). Rebuilt from the station's pre-sky strip and center depth, `fill_sky` and
  `even_sky` give the saved weight back (mean difference 0.001); a step counted only where the picture stays darker down
  to the land lowers the bump to 12-16 deg, not to the horizon, and local tone or color does not tell the seams from
  real distant skylines (Sol2022's butte at az 125 deg reaches 15 deg). A seam is a step between two frames: the new
  file lets that rule be tested on the stations' own strips.
- Saturated whites on the rover (4 Dec 2026, Christian: "Add a saturation restoration making that white, meaning
  restore the approximate clipping in the red and green"): the lavender on the deck is the detector - the red
  saturates first under a white surface, then the green, while the blue still rises. `tinted_saturation_mask`
  (`rpp.ibr.linear16`) finds, within a frame's rover pixels, the level the red stops at and every pixel at it with the
  blue above the red; `SourceImage.rgb` makes them white at the blue's level and counts them as saturated (lower
  weight). Sol0052: 550,000 pixels of NRF_0052_0671564560 (the plateau test found 7,613, the 16-bit top 36,683). Only
  on the rover: the sky is blue-dominant too and was whitened by the same test over a whole frame.
- Rover model (Christian's circles of 4 Dec): the pin through the high-gain antenna's hold-down bracket is removed
  (the frames show a hole there), and the solid wedge under the antenna post's plate on the right of the deck box is
  replaced by two open bar triangles (the frames show an open triangular bracket).
- Deck fiducial figure (4 Dec 2026, Christian: "Why are the fiducial errors still on the order of 1 pixel?"): a third
  mark, the same Navcam law with the pose fitted to the frame's own rigid targets (`fit_frame_pose`), with its rms and
  how far the mast chain's pose was off - the camera's share of the residual apart from the pointing's. The json
  carries `fitted_pose`.
- Standard figures: pf3's Navcam joint (`<pf3>\N<loop>`) is found from the promotion record and tagged `pf3_N<loop>`
  (the figures of 4 Dec drew the 27 Oct joint for the Navcam although the pf3 law was in use).
- Station mesh, pockets behind rocks (4 Dec 2026, Christian on the volume behind Betty's Rock: "push it down so that
  it is continuous with the regolith on its three sides and on the fourth side not interfere with betty's rocks'
  side"): `membrane_fill` lowers every enclosed pocket of cells without a fused point (0.05 to 40 m2) to a membrane
  stretched from its ground rim - the measured rim cells within 8 cm of the plane through the low rim; the rock's rim
  cells are no support, so the sheet drops from the rock's last measured cell. Cells are only lowered; measured cells
  are unchanged; pockets joined by thin channels of unseen cells are taken apart first. Record: `top_sheet.membrane_fill`.
- Station mesh, carving (z73): the sliver rule of z71 (`CARVE_MAX_ASPECT`) is off again and a piece is carved whole or
  not at all (`CARVE_PIECE_MISSING`). Sol0477 rebuilt at 15 m (fans / wall triangles hanging by one edge / open
  edges): before z71 53 / 437 / 17,749; z71 2 / 2,059 / 40,671; now 1 / 403 / 15,410.
- Deck hardware builder (`scripts/dev/rover_model_study/added_hardware.py`): a frame whose photometry file has no pose
  (made before 1.1.0) or that has no photometry file takes its camera and pose from the block's model and its picture
  from the station's `_image.jpg` or the block's images; a station that cannot be read is left out and listed instead
  of stopping the run; a station whose points do not land on the rover body is left out (`--max-shift-mm`,
  `--max-turn-deg`, `--min-on-model`); nothing is written from fewer than `--min-stations` stations.
- Paper figures: the Bell Island block and its Sol 1454 station as `hook3` and `hook4` of `rpp_studies.paper.joss_figures`
  (made only when named with `--only`).
- Station mesh, fans (4 Dec 2026, Christian: "fix the fans of triangles"): the fans behind Sol0474's rocks were the
  dense mesh's own (46 of 82 fan apexes were mesh.ply vertices at the same valence, their rings wholly from it), put in
  by the carving. The carving now takes no sliver (`CARVE_MAX_ASPECT` 8) and no triangle of a fan (`CARVE_FAN`: a vertex
  of 12 or more triangles, half of them over aspect 4); the synthetic cells are smoothed within their slope bounds
  (`SYNTH_SMOOTH`) so the cone bounds leave no ruled fans.
- Station scape / mesh terrain texture (Christian: "make the islands larger and fewer"): the hidden triangles share
  charts (`TERRAIN_CHARTS`: connected triangles facing within 50 degrees, up to 3 m) in place of a cell each.
- Products no longer made (Christian, 4 Dec 2026): the enhanced-tone views and skins (`MAKE_ENHTONE`), the global
  enhanced view `_enh_360_3DTD.jpg` (`MAKE_GLOBAL_ENH`; the enhanced local view is the one enhanced version), and the
  `_pair_vs_model.jpg` pictures (`PAIR_PICTURES`).
- single-sites: a run that makes the photometry pictures without the model step draws the frames' `_render.jpg` from
  the station's existing full 3D model too.
- scripts/dev/rover_model_study/added_hardware.py: the cable regions (c02, c04, c09, c11) as continuous tubes along the
  skeleton of the multi-station voted volume (`--tubes`).
- Rover fit: the station's front Hazcam frames are taken from its block (station.json lists Navcam frames only, so
  the 1.1.1 remakes' rover fits had `hazcam_points.frames` empty and the arm never moved).
- Station mesh carving: a mesh triangle put in needs a fused point near each corner, not only its centroid
  (`CARVE_VERTEX_SUPPORT`): the needles hanging from every ledge of Sol0474's workspace rock came in with it.
- make_figures: `ecam_focal_vs_temperature_<tag>.png` (+ .json for the caption) - the Navcam eyes' focal length
  against temperature (the joint's temperature bins, the promoted law, a weighted fit) and, for pf3's N<k>, a second
  row with the front Hazcam eyes of H<k>; panel letters in the titles, focal length in mm on the right axis (whole
  pixels and two decimals in mm); no before / after sol 380 split (no real difference: NL 0.0, FL 1.0, NR 2.5,
  FR 2.1 sigma, the models apply no early-mission offsets); x from -70 to +20 degC in every panel; y-axis titles on the outer sides only; larger dots for the Hazcam bins; a legend in every panel; "Front Hazcam"; each panel its own y range.
- pf3's loop lines no longer judge a term whose jackknife sd is at round-off (a held rig component, 1.6e-14 mdeg):
  it made "the law's worst in jackknife sd" read 1.8e14 sd (4 Dec 2026).
- The zoom joints can leave out single Mastcam-Z images (`zcam_joint_exclude_images` in sites.json, by zoom), the
  block keeping them. The fast 100 mm joint (4 Dec 2026) leaves out the four right frames the blocks mis-registered
  (Seitah Overlook ZCAM08114 x2, Chal Rocks Large ZCAM00034, Butler ZCAM08000); the joint's result and report list them.
- pf3 never takes fewer loops than it has finished (4 Dec 2026): a restart without the first run's `--max-loops 6`
  made loop 3 the final loop, cleared the steps after the loops, renamed `tests` to `tests_L6` and began the zoom joints
  again on loop 3's models. A lower `--max-loops` now only stops new loops. Test in tests/test_pf3.py.
- `rpp_studies.calibration.rig_compare`: the Navcam stereo rig from the block joint against the deck joint (pitch,
  roll and yaw against sol, yaw against temperature; every panel -30 to +30 mdeg; generic titles, the run's numbers
  written beside the figure for the caption); `paper_figures` draws it for a pf3 Navcam loop folder
  (`navcam_rig_block_vs_deck_<tag>.png` + `.json`).  The rig trends figure also shows every temperature-bin rig.
- `single-sites --photometry-videos`: after each station, the full photometry (the depthmaps step with `--photometry`
  whatever the config says), the full 3D model through every frame's camera and the left-right sway video of every
  stereo pair.
- `rpp.ibr.lr_sway`: the left-right sway of a stereo pair as one seamless MP4 loop (the camera on a simple harmonic
  path from the left frame to the right and back, the ends the frames themselves).  The frames' padding is drawn from
  the station's full 3D model (`FILL_PADDING`; `--keep-padding` for black), and the end frames' dark rim is filled as
  the frames between have it.
- `rpp.ibr.frame_views`: the full 3D model through every frame's camera (`<frame>_render.jpg`, bilinear texels), the
  wind-sensor booms drawn as geometry, the frames' no-data areas rendered and `<frame>_filled.jpg` (the frame where it
  has data, the model elsewhere) for subframes.
- Photometry pictures: range, normal, incidence, emission and phase on every surface, the rover's included; a
  `_rover_mask.jpg`; the shadow picture with a white sky; black only where a pixel has no ray.  The rover posed per
  frame (the arm at its label's joint angles, the camera head at its RSM angles) and the booms as seen surfaces.
- The rover model's added pieces (`rover_model.PART_ADD`: visor, box, cylinder, tube, open frame), the first being the
  front Hazcams' curved sunshade, fitted to the dark band's edge in both Hazcam frames (0.2-0.6 deg rms).
- Ten of the deck's cables and connectors that NASA's model lacks, as measured meshes (`PART_ADD` kind "mesh",
  `data/rover/perseverance_added_hardware.npz`): Navcam stereo of three stations' deck pairs in the rover frame,
  carved so they hide nothing the frames see on the model; `scripts/dev/rover_model_study/added_hardware.py`
  rebuilds them from every station.
- The front Hazcam pair in the rover fit (`rover_fit.FIT_HAZCAM`: its points move the stowed arm and the wheels; the
  body stays placed on the Navcams, fiducials and targets) and in the rover's texture (`station_mesh.ROVER_HAZCAM`).
- Mask training: the Sun's direction as an input (FiLM on the decoder), a stride-2 refinement, gradient accumulation,
  the loader's speed in the log; the mask experiment's runs 1-3 (label quality, Sun geometry, opposition, the
  edge-band sweep, quadrant tests, v6.1); mask run 4 "sharp" (`python -m rpp_studies.mask_training.sharp`: the Lovasz
  hinge and quadrants switched on late in training, each against run 3's Sun model on the frozen held-out frames).
- `rpp_studies.photometry.phase_pairs` (the overlap study) and a smooth phase correction (off).

### Changed
- pf3 `--tests-pick TEST ...`: run only the named tests; the others are neither run nor marked (Christian, 4 Dec
  2026: stop the refits after the jackknife and keep what paper 2 needs).
- `sites.json`: Van Zyl Overlook Huge includes Octavia E. Butler Landing (Christian, 4 Dec 2026): sols 9-12 added
  (its Navcam 360s of sols 9, 10 and 12; sol 13's wheel tests and sol 14 stay out) and S003D0000 taken off its
  exclusion list.  The block's first sol is now 9, so its work folder is `mars2020_sol_0009_van_zyl_overlook_huge`.
- The terrain sheet of the full 3D model:
  - the MVS support gate: a cell with no point of the station's fused cloud near its height is synthetic;
  - synthetic cells kept within a 0.75 slope of the measured ones, the cones now round (a diagonal step costs
    sqrt(2): the square cones lifted holes in measured ground into the needles of Sol0477);
  - crossed bounds keep a cell's own height;
  - synthetic peaks cut from the measured heights, no lower than the floor;
  - the support spreads to nearby cells only at consistent heights;
  - the budget of 620k triangles counts the carved-in mesh.
- The scene wall gate: steep walls no fused point holds are left out of the rendered scene.
- Textures: a fill-only frame no longer sets the best resolution of a place it does not color (the blurry patches);
  context frames keep only their own rover mask (the ground under the rover gets their colors); the rover's shadow
  given back from relit frames; the sources kept under a memory budget (context frames at half scale above 24 GB).
- The standard image step: phase correction at half strength; WATSON's own white balance; pixels cut at the 16-bit
  top counted as saturated; a highlight roll-off in the standard view; the opposition correction (off by default).
- Model check: the terrain faded at its own radius; renders read the texture between texel centers.
- Sites: Airey Hill with 110 mm; Hans Amundsen Workspace without S044D3978; the zooms and exclusions of 2 Dec.

### Fixed
- Octavia E. Butler Landing's workspace discoloration: a Navcam or Hazcam frame whose chroma is blotched (the band-pass
  of its log-chroma against that of its brightness, `ods.chroma_blotch_score`, over 0.5; clean frames of seven
  stations 0.13-0.30, the purple-and-green pair NLF/NRF_0009_0667756428 0.79 and 0.84) is rendered in one color at its
  own brightness and ranked after the clean frames (`ods.rate_color`, `COLOR_RANK`); `ods.json` lists them as
  `flat_color_sources`.
- The rover model's added shapes are wound outward (a positive signed volume, as NASA's parts): the sunshade's sheet
  and the measured deck meshes came out wound inward, which the viewer, drawing front faces only, would show inside
  out (`rover_model._outward`).
- The fused cloud read with the package's Windows-safe PLY header reader (COLMAP ends header lines with `\r\n`), in
  chunks through a memory map (`station_mesh.load_support`).
- WinError 1450 (out of commit) when a Mastcam-Z station's sources exceeded memory.
- Near-black hardware joined to a frame's padding (a sunshade, a tire in shadow) no longer counts as no data
  (`raycast.NO_DATA_EDGE_REACH_PX`).
- The sway videos' dark border on the start and halfway frames.

## 1.1.0 — development (not tagged; in 1.1.1)

(Christian, 30 Nov 2026: "This is for building v1.1.0 of RPP. Pick up on the latest v1.0.9 version. Color fidelity
and 3d depth accuracy is the top priority for this build."  The plan: project doc
`claude/plan-1p1p0-2026-11-30-color-fidelity-depth-accuracy-audit-orbital-horizon-analytics.md`.)

### Added
- pf3, the post-freeze-3 calibration chain (`python -m rpp_studies.calibration.pf3`; Christian, 1 Dec): the deck
  joint and the block joints in a circle - the deck joint on the block joint's Navcam law (`joint_ba.py --nav-law`,
  deck package), the deck's rig and baseline into the Navcam joint over every ecam block, the Hazcam fit, until every
  carried parameter moves by < 0.2 sigma (at most 3 loops); then the deck joint's jackknifes and datum variants, the
  survey datum in closed form (scale 109 ppm, rotation 40 / 29 / 9 mdeg for 0.15 / 0.15 / 0.30 mm per target, AFT1
  twice), the Mastcam-Z joints 26-110 mm with held distortion terms freed where the edge of the field needs them, the
  error budget (stat, datum, variant, loop; the survey's thermal scale beside it) and report.md. Nothing is promoted.
  Write-up: `claude/pf3-chain-2026-12-01-...` in the project.
- `calib zcam --zcam-free TERM...`: distortion terms the zoom holds fitted by the joint; the candidate lists them
  (`distortion.fitted`) and blocks hold them at the model's value (`forms.apply_zcam_fixed_terms`).
- **The orbital horizon** (`rpp.ibr.orbital_horizon`): the horizon a station should see, cast through the HiRISE
  DTM mosaic of Jezero (USGS, DOI 10.5066/P9REJ9JN) from the mast pivot placed by the waypoint - 7,200 rays, the
  step growing with range, Mars' curvature exact, every nested ridge kept with its range; a heading / tilt / height
  fit to the panorama's sure horizon; a land / sky / band prior for the sky steps whose width follows the error
  budget; the far field's true distances; a skyline check that flags clipped hilltops.  Not yet wired into the
  station run (the plan's step C3).  `scripts/dev/orbital_horizon/cut_dtm_tiles.py` cuts the DTM on the PC into
  tiles under 400 MB (1 m near the traverse, 8 m to the rim) that `DemTiles` reads without GDAL.
- **The full 3D model's normal map** (`rpp.ibr.normal_bake`): the measured surface's normals (the station's
  `mesh.ply`) baked into the full 3D texture's layout, the sky dome's inward normal beyond; `<stem>_normalmap.png`,
  the `normal` skin; the viewer's normal view wears it (the triangles' flat normals and the black beyond 100 m
  where a station has none).
- **RPV visitor analytics**: visits, active time and the time on each station, sent to Umami Cloud or GoatCounter
  when the site holds `analytics.json` (`RPP_ANALYTICS`); no cookies, nothing without the file, nothing when the
  browser sends Do Not Track or Global Privacy Control.
- `rpp_studies.paper.calib_sources`: the calibration folders the camera models in use were promoted from.
- `release.yml` publishes the GitHub release after the PyPI upload (Zenodo archives releases, not tags: 1.0.6 was
  tagged but never released, so Zenodo did not archive it), and checks that the sources parse on Python 3.11.

- **Two passes over the hosted stations** (Christian, 1 Dec): `rpp single-sites --finish-made V --fast` does the post
  steps alone on what a station has (views from the 16-bit panoramas, clean sky, shell, one model and one texture,
  check, KTX2, publish); the heavy pass (`--remake-older`) makes each station again from its block. A second instance
  (`--instance`) can run the fast pass beside the heavy one: they share stations through each station's lock.
- pf3 tests for paper 2 (`rpp_studies.calibration.pf3_tests`; steps `tests`, `nztest`, `bartest`): the grouped block
  jackknife, the model form, temperature, start values, priors, the Navcam + 34 mm joint, the differential bar, and the
  Mastcam-Z thermal test (focal length and principal point against the block's optics temperature, the rig's angles
  against the lens temperature). `calib navcam --prior-scale`, `--rig-translation`, `--early-offsets`.
- `outlier_thresholds {"keep": [patterns]}`: frames with tie points kept through the outlier and mis-tie tests, each
  logged with the reason it would have gone. `zcam_line_skip ["ZCAM08114:63"]`: sequences whose bins stay off the
  Mastcam-Z focus lines (no change of the run key without it). Seitah Overlook keeps its sol 121 zoom ladder.
- `calib zcam --zcam-seq-gauge weighted`: each state's line through its observation-weighted data (not the default).
- Viewer analytics: `viewer/analytics.json` (Umami) loaded only without Do Not Track / Global Privacy Control and only
  on the listed domains; `RPP_ANALYTICS=none` leaves it out. Links use `full3d` for the full 3D mode.
- Figures: the rig trends' sol panels on rigs joined to at least 30 frames, with the stereo pointing against
  temperature drawn as the rig's yaw law; the zoom ladder on two rows; `lmst_histogram_pooled_zcam_blocks_<tag>.png`
  (Navcam, front Hazcam, Mastcam-Z 34 mm over the aligned Mastcam-Z blocks, temperatures below);
  `paper_figures --deck-frame-sol32`.

### Changed
- The full 3D model has its horizon again (Christian, 1 Dec: "show the full full-3d mesh and horizon by default so that
  you don't need to load an extra texture"): the shell on the terrain's disc, one picture, so the page loads no
  panorama behind it (shell.SHELL_IN_MODEL; POST_VERSION 7 finishes the stations already made again). The model
  checks of the seven 1.1.0 stations put the shell 0.47-1.11 levels off the panorama (limit 4), no piece wrong. The
  baked normal map is left off such a model (it is laid out on the terrain part's own coordinates); the viewer draws
  its normals from the triangles.
- The measured terrain goes out to 40 m and fades into the horizon from 36 to 40 m (Christian, 1 Dec: "fade to the
  panarama at twice the distances"; 20 m and 18-20 m before), the shell from 35 m (17 m). The land and sky together - near terrain and shell - hold at most 700,000
  triangles on the one disc texture (8192, or 16384 at Mastcam-Z and full-resolution Navcam stations): 550,000 for the
  terrain (500,000 within 20 m before), up to 150,000 for the shell, which takes a coarser azimuth step when it would
  hold more (SHELL_VERSION 8). The rover stays apart, with its own picture. A new model code: every station's model is made again.
- Alignment health warn limits set from the 28 freeze-3 and 30 Nov - 1 Dec blocks, so a good block passes
  (Christian, 1 Dec: "adjust the thresholds to prevent false alarms"). Warn limits: excluded images 0.10 (0.05),
  outlier images 0.08 (0.04), cross-station points 0.008 (0.02), p05 observations per image 100 (200), edge/centre
  residual 2.0 (1.5), corner coverage 0.25 (0.5), pointing scatter p95 1.5 deg (0.75), station-layout scale 0.75 m
  (0.5), rear Hazcam rig 0.12 deg (0.06), block heading 0.5 deg (0.3). New per-camera limits: a Mastcam-Z focus bin's
  focal change 1.5 % (0.5), a Hazcam eye's focal change 1.0 % and principal point / ray 40 px (20). Fail limits are
  unchanged except the block heading, 2.5 deg (1.0): Butler Landing's 1.81 deg is the landing site's heading
  knowledge. Re-judged: 15 of 21 warning blocks pass, Butler Landing warns, Bell Island Large still fails (2.82 deg
  pointing scatter); Taylorfjellet's +90 px ZR048 principal point would still fail.
- **Full 3D: the panorama behind a model without its shell.** Since 1.0.9 the full 3D file has no shell
  (`shell.SHELL_IN_MODEL = False`), and the viewer drew nothing behind it: a black sky over the 20 m terrain disc,
  whose edge read as a round horizon (Christian, 30 Nov: "Marble mount looks like this with a black outer").  The
  viewer now puts the station's terrain-only stereo panorama, in the chosen view, on the eye spheres behind such a
  model; the terrain fades into it.  Viewer only: the stations already made need nothing.
- **The rover texture's own highlight roll-off** (`station_mesh.rover_rolloff`): the terrain's 8-bit conversion
  clipped the sunlit deck to white (about 9 % of the texels); above the level 200 the rover's brightness now climbs
  with its logarithm up to 8 times the terrain's white, hue kept.  The terrain, panoramas and shell are unchanged.
  Made with each station's rover (the 1.1.0 run remakes every station).
- **A Mastcam-Z station shows its Navcam station's rover** (`web.rover_source`; Christian, 30 Nov 2026: "give the
  marble mountain mastcam-z station the ncam rover model and texture"): its full 3D rover was already copied from the
  Navcam station (`--rover-part-from`), but the page took the Navcam rover surface only when both stations had the same
  RPP version, so Sol1968_Z34 (1.0.8) showed its own gray rover once Sol1965 was made by 1.0.9.  The published entry
  now carries the Navcam station's rover surface and names it (`"rover_from"`); the page uses it whatever the versions.
- **Tie-point error analysis, brushed off** (Christian, 30 Nov 2026: "brush off the tie point reconstruction error
  analysis code"; `rpp_studies.error`):
  - the residuals of `residuals.npz` are matched to the native model's points by keypoint index always; the test it
    replaces passed whenever the reconstruction's point ids happened to fall in 1..N, and then every residual went
    to the wrong point (epsilon, the intra/cross split, eps by range and angle all wrong for such a block);
  - the visibility pre-check of the gate's pair sampling uses fy for the vertical (it used fx for both);
  - a dLMST cut leaves out pairs without LMST (they passed as dLMST 0);
  - `python -m rpp_studies.error.batch ... --variant navcam` reads a block's Navcam-only export
    (`error_input_navcam`); the usage lines name the current modules (`rpp_studies.error`, not `rpp.error` /
    `scripts/error_analysis_batch.py`).  Checked end to end on Tuxedo Park (0.95.4 export): eps 0.202 / 0.222 px.
- `rpp.waypoints.sites.print_scan` logs its warnings (the message had no placeholder for them).
- **The Navcam joint takes blocks of the old root** (`rpp calib navcam --blocks-file ... --drop-duplicates
  --start-dir ...`; Christian, 30 Nov 2026: "start from the ones in rover_blocks and apply the new camera model forms in
  a giant joint of f3 blocks plus the missing ones from the old blocks"): a block whose `sparse/` models have no images
  or points left is read from its saved Navcam copy (`error_input_navcam/native`), its NL / NR images paired again by
  exposure, the eye taken from the product name and the keypoints scaled from each camera's resolution to the full
  frame; images already taken from an earlier block can be left out; blocks given by hand are waited for while they
  align.  Checked on Tuxedo Park and Knob Mountain (old root): 0.126 px median, as their own runs.
- **Back returns to the station before** (Christian, 30 Nov 2026: "the back arrow on the rpv browser take me to the
  last visited site not out of the site"): a change of station is a new entry in the browser's history (`pushState`);
  a change of mode, color or rover stays in the same entry, and a station reached by Back or Forward writes none.
- **The panorama behind a full 3D model without its shell now loads**: the backdrop loader read a list of views that
  only `show()` had (a `ReferenceError` inside an async call, so the sky stayed black and nothing said why).
- `make_figures.bat` uses the promoted calibrations (the Navcam joint `navcal_tied_20261118_rigT`, the 22 Nov
  Mastcam-Z joints, the 18 Nov Hazcam fit on the PC today) instead of the newest folders (a test joint drew the
  30 Nov figures; freeze 3's own Navcam joint of 24 Nov is degenerate and was never promoted).
- RPV: the NORTH / EAST / SOUTH / WEST words 10 degrees above the horizon, measured to the words' center (24 before).
- README, `docs/citing.md`, `CITATION.cff`: the concept DOI only (the v1.0.0rc1 version DOI removed).

- The enhanced color views are as bright as the standard view over the terrain: a brightness curve half way from the
  gamma to the terrain band's histogram equalization (slope-limited), lifted to the standard view's mean; the levels
  are found on the panorama as shown (the sky painted) - before, a few bright sky pixels set the white too high
  (Sol 2022: terrain mean 91 against the standard view's 127). `DISPLAY_VERSION` 3.
- The terrain / sky model retrained on 22 painted strips (sky against terrain; held out: sky 98.7 %, terrain 98.5 %
  right). Training: `scripts/dev/sky_model/train_sky_model.py`, labels in `SKY_LABELS`.
- The clean sky keeps "land joined to the skyline" only within 3 deg of it and takes bright frame slabs as sky.
- Mastcam-Z joints: bins go on the lines from 500 observations at 48 and 63 mm and 300 at 79 mm (1000 before); at
  63 mm a negative focus slope is held at 0 and the joint fitted again.
- Mastcam-Z 360s of a block taken within 1 m of one another count once (5 m before); the site maps show the counts
  of `sites.json`.
- JOSS figure 4: the panorama with the rover first.

### Fixed
- Sky cleanup (SKY_VERSION 4): the widening of the "brighter than the smooth sky" rule of 1 Dec reached 0.6-0.7 deg down into land the depth does not reach, and painted distant ridge crests over with blurred sky (Rockytop Sol0461). It now stops at land darker than the sky; the bright sky slabs stay cleaned. Every station gets its views again in the fast pass.
- `make_figures.bat` no longer hangs on JOSS figure 3: a PLY header ended by `\r\n` (COLMAP on Windows) made
  `joss_figures.read_cloud` read Butler Landing's 13.7 M-point cloud line by line through its binary data.  One
  header reader for the package (`rpp.sfm.dense.read_ply_header`), capped at 64 kB.  Figure 3 itself
  (`paper/figure3.png`, the Van Zyl block) is drawn by the same code and settings as on 22 Nov.
- pf3: the report step stopped on the zoom ladder's record (no `report.md` at the end of a run).

## 1.0.9 — 2026-11-30

(Christian, 30 Nov 2026: "prepare for v1.0.9 which will reprocess the last v1.0.8 results from scratch"; "Prepare a
new v1.0.9 to run this new sky cleaning method".)

- The sky cleaning learns where the far land ends (`rpp.ibr.sky_model`): a small tree model, trained on 13 stations'
  painted horizon strips, finds the land's top on each eye's strip as the frames colored it, before the sky steps;
  the frames' colors are kept under it and the cleaning fades in over 0.3-4 degrees above it.  The eye's sky weight
  (which the display's and the enhanced views' sky cleaning follow) is multiplied by the same weight.  The strip
  before the sky steps is kept (`<prefix>_ods_left_presky_strip_16.png`, `_source.png`) for training.
- Sky labels are labels of directions (`rpp.ibr.sky_labels`): carried to the shell's disc and into the frames.
- The full 3D file holds the terrain and the rover, no shell (`rpp.ibr.shell.SHELL_IN_MODEL`); the terrain texture
  is 16384 px square at Mastcam-Z and full-resolution Navcam stations.
- `single-sites --remake-older VERSION` (with `--finish-made`): every station of an older RPP is made again by a
  normal run; the 1.0.9 run goes Van Zyl, Rockytop, then from the last sol back.
- Stations: Village (Sol0210), Shallow Bay (Sol1399), Broom Point (Sol1438), Falbreen (Sol1516), Groloy (Sol1932),
  Bright Angel Z63 (Sol1178_Z63); names Bastide, Brac, South Arm, Vernodden; `"frames": {"between": [first, last]}`.
- Sites: village, shallow_bay, broom_point, falbreen; Z79 and Z100 in the blocks to align; Z100 at Issole;
  ZCAM08513 (110 mm) at Rockytop.
- The viewer: "Stereo" and "Full 3D"; each menu opens with its bold title.
- The walls (Christian, 30 Nov 2026: "How can we minimize spikes from its overhang and strange projections landing
  behind it"): a terrain triangle the pivot sees at more than 73 degrees from its normal gets a texture cell (83
  before), and a cell texel is colored only by frames that see its surface within 75 degrees of head on
  (`rpp.ods.shade_rays(facing=...)`); the rest is filled from around it, not smeared down the wall.
- Texture compression: a texture too large to compress (16k, or 8k for the WebAssembly encoder) is compressed at 8k
  or the largest size the encoder takes; the JPEG in the file keeps its size.
- Stations: Issole (Sol0286, context sol 285) and its two Z34 mosaics (Sol0298_Z34, Sol0320_Z34).
- Addresses: the repository is `ctate7163/RPP` and the documentation `https://ctate7163.github.io/RPP/` (the
  lower-case ones forward there through the user site).
- Release guard: `tests/test_package.py::test_sources_parse_on_this_python`.
- The photometric bands (incidence, emission, phase, shadow) are made by default for the station's own engineering-camera frames (`"photometry": true` in the station list).
- The messages say "ods center" (the files keep their names).
- The rover model: the bracket between the high-gain antenna's gimbal and its dish tilts with the dish
  (`scripts/build_rover_model.py`, `HGA_BRACKET_TILTS`); `docs/rover-model.md` lists every change to NASA's model,
  its switch and how to undo it.
- CI: the tests job installs libEGL for Open3D, the Open3D tests skip on any import error, `scripts/dev` is out of
  the static check.
- Blocks (Christian, 30 Nov 2026: "build from the smallest block that includes each"; "use the zcam blocks"): Rockytop,
  Hippo Pools, Three Forks North, Taylorfjellet (Sol1635), South Arm, Pico Turquino, Enchanted Lake (Sol0565) and Chal
  Rocks (Sol0361) in their Mastcam-Z blocks; Bell Island, Origny, Belva Crater (sols 784-817), Cheyava Falls (Sol1183,
  Sol1189) and Seitah North (Brac) in their small blocks, to be aligned; a station whose block is not aligned yet is
  left for a later pass (`--remake-older`).

## 1.0.8 — in progress

(Christian, 25 Nov 2026: "Make the next version v1.0.8".)

- **Overhangs kept in the full 3D terrain** (`station_mesh.carve_seen`; Christian, 25 Nov: "overhanging rock surfaces
  are filled in ... We definitely want to keep real overhangs"; "the top should not be sampled straight down.  Still
  fill holes, but let rocks be concave.  It should be one sheet for the most part, but make sure the holes we saw at Van
  Zyl are still fixed").  The 1.0.5 one sheet is still made, then carved: from the pivot and 12 eyes over the viewer's
  volume, a ray that reaches the mesh farther than one of the sheet's WALLS (triangles within 30 deg of vertical) shows
  that wall is not there; it goes, and the mesh's own triangles the rays reach come in (not the fill, not triangles
  longer than 15 cm + 1 % of the range).  A crack between the mesh's surfaces is a slit that the opening and the least
  area leave filled, and a crack's raised top is level, so it is never carved.  A last check from 25 eyes (2 m to the
  side at +10 cm, 1 m down) puts in the mesh - or, where the mesh has nothing, puts back the old sheet - wherever a ray
  that met the old sheet would now fall through.  Van Zyl: 3.9 m2 of walls carved, 28,786 mesh triangles in,
  see-through rays from 7 test eyes exactly as in 1.0.7; Rockytop Sol0461: the outcrop 13 m north is no longer a block,
  see-through unchanged.  About 90 s more per station.  A change to the terrain code: every station's full 3D model is
  made again (the panoramas are not).  Narrow pits stay raised as in 1.0.5 (keeping the ones the mast sees into
  reopened the Van Zyl test's crack).
- **The finishing pass makes the model again** (`single-sites --finish-made`; `single_sites.model_again`).  A finished
  station whose full 3D model is of other code gets the model alone first (`rpp ods --station-mesh-only`: the mesh and
  its texture from the frames, no panorama), then the 1.0.7 post steps (the views, the shell from the panorama, the
  check, the publishing, the upload) - also a station the post steps are current at.  A model step that fails leaves
  the model of before; `post.json` says so ("model_tried") and it is not tried again until the code changes (or, for
  a Mastcam-Z version whose rover is its Navcam station's, until that one is made).  `post.json` has the model step's
  exit codes and minutes.  `--dry-run` says which stations get their model again.
- Fixed: a model made alone wrote its 8-bit textures without the station's display gain (1.0.7: 0.95 at a Navcam
  station) when the display step was already done; they are made again from the 16-bit textures with it
  (`single_sites.regain_textures`), in the finishing pass and in a normal run.
- Fixed: a finishing pass without `--upload` recorded the station as uploaded, so the pass with the upload left it out.
- **Newer code is taken after the station under way** (`--stop-next`, `--stop-bundles`, `--stop-bundle-in-use` with
  `--finish-made`; `single_sites.newer_code`): the finishing pass asks after every station whether a newer run
  file or a newer code bundle waits, and ends there; the run file brings the code up to date and starts the order
  again, so the process can be improved after each site.
- **No slivers in a carved opening** (Christian, 26 Nov: they "are definitely not in the depth maps or the fused
  mesh").  They came from the carving's own no-hole pass: where the mesh is open behind a ledge, it put back
  single wall triangles of the old sheet, each a strand standing in the opening.  A wall triangle put back now
  brings the wall around it (`CARVE_BACK_RINGS`), a mesh triangle closes a hole only right behind the opening
  (`CARVE_BACK_REACH`), and the sheet's walls beside a carved place that stand off the mesh go too
  (`CARVE_SLIVER_RINGS`).  Where the mesh has no back to a hollow the sheet's wall stays whole.
- **The rover model**: the deck cylinder at the back on the center line is real and is in again; the two at the
  front stay out.  The model step takes the rover model as this code has it (`mesh.fresh_rover`,
  `load_scene(rover_again=True)`) in place of the triangles an earlier mesh step left, and textures it.
- **Frame gains** are held to 0.8 to 1.2 (`GAIN_RANGE`; 0.6 to 1.6 before).  This acts when a panorama is rendered.
  The fill frames' color factors too (`FILL_MATCH_RANGE`; 0.4 to 2.5 before): at Overlook Mountain's Mastcam-Z
  version the Navcam and Hazcam frames under the mosaic had factors from 0.75 to 1.53, each its own.
- `single-sites --finish-made ... --remake LABEL ...`: the named stations are made again by a normal run (mesh,
  maps, panorama, model; the dense cloud stays) when the finishing pass reaches them, once for this code.
- **Context frames**: Airey Hill (Sol0960) has three of sol 991 (NCAM00301, NCAM00432, NCAM03991, right eye); Three
  Forks North Z34 (Sol0690_Z34) loses the 38 Navcam frames of sols 413, 414 and 433 (the first visit); and a context
  name without a frame in the station's own block is left out of every station's plan (`context_in_block`).
- The viewer page's own version is 1.0.8.

## 1.0.7 — 24 Nov 2026 (branch v1p01)
Made from the FINISHED products of a 1.0.6 station: no mesh, depth map or panorama is made again for it.

- **The full 3D model's shell is made from the finished panorama** (`rpp.ibr.shell`; "the shell should hold the whole
  view ... How can we ensure that the full-3d horizon should be nearly identical to the ods?").  Until 1.0.6 the shell
  shared the near terrain's disc texture, where everything above one circle had about 1.5 texels a degree and took a
  model of the sky: a hill above the circle was cut off (Hippo Pools, Marble Mountain, Taylorfjellet, Bright Angel),
  and the far texels below it kept the frames' own colors and edges.  The shell now has its own picture, cut from the
  panorama's left eye, and a vertex is colored by its direction from the pivot - from the pivot the shell is the
  panorama.  Its geometry is the panorama's center depth.  Measured against the panorama (8-bit levels; shell, sky):
  Olifants 5.1, 0.5 -> 1.0, 0.4; Bright Angel 11.6, 15.7 -> 1.3, 0.8; Hippo Pools 8.6, 9.3 -> 0.9, 0.4.
- **Two layers at a depth step** ("carve ... from a vantage point above the pivot"; the chain of stretched triangles
  along Olifants' far ground).  The one-sheet shell joined a crest to what lies behind it with a curtain along the line
  of sight.  The quads across a step are now left out of the front layer; a back layer at the far depth runs on behind
  the near surface as far as an eye 1 m off the pivot sees past the crest.  Curtain pixels seen from 1 m above the
  pivot: Olifants 2.07 % -> 0.25 %, Bright Angel 1.23 % -> 0.09 %, Hippo Pools 1.61 % -> 0.12 %; no holes.
- **Every model is checked** (`rpp.ibr.model_check`, `model_checks.json` in the output root; "continuously test for
  quality and consistency in the ods and full 3d outputs"): drawn from the pivot against the panorama, and from eyes
  off the pivot for holes and curtains.
- **`rpp single-sites --finish-made 1.0.6`**: the stations a 1.0.6 run finished get the shell, the check, the
  publishing and the upload, one at a time (`post.json`), while that run goes on; `--stop-file`.
- The viewer: the shell's own color skins (`station_mesh.shell.skins`); the changes of 23-24 Nov (the original color
  from the standard picture, the other stations' discs, the info page, standard color at a new station, the rover
  shown by default).

- **The mesh that hangs in the sky is taken out** (`rpp.ibr.sky`; "here is one of those artifacts" - stretched white
  triangles along the ridge at Olifants; "the floating artifact ... Try something new").  The masked mesh has skins
  from a near ridge up into the sky; the frames saw sky there, so the skins are painted with sky - invisible from the
  pivot, white curtains from anywhere else, with rock-colored slivers at their ends (the dark dashes over the ridge).
  From the panorama's center depth and its 16-bit left eye: the surface pixels that have the color of the background
  beside them and are joined to it ("painted"), and the near surface this leaves without a way to the ground
  ("hanging").  Both are out of the depth the shell is built from, the terrain's triangles there are left out of the
  model (with two rings of rim and the pieces cut loose), and the hanging pixels are painted over in every eye.
  Olifants: 77 square degrees painted (39 within 30 m); Bright Angel 4.9; Hippo Pools none.
- **The shell's picture behind the near terrain is the far side's** ("When carving out the sky do it from a vantage
  point above the pivot ... jagged lines from the carving").  Where the terrain part is in front (nearer than 16 m) the
  shell's texture is painted with the far side around it, and a step's far-side vertices are colored 0.12 deg to the
  far side: an eye above the pivot no longer finds the ridge's own picture - its rim as dark steps and dashes - on the
  far shell behind the ridge.
- **The display step** (`single_sites.post_display`, `post_display.json`): a finished station's 8-bit views and
  textures again from its 16-bit panoramas (about 2 minutes), with "make the ecams 5% dimmer and leave the zcam images
  where they are" - a Navcam station's standard and original-color views and textures x 0.95 on the linear values, a
  Mastcam-Z station's as they were - and the hanging pixels painted.
- **Decorrelation stretch** ("smoothed at full resolution and binned to one half resolution before running the stretch";
  "half-res color, full-res detail"): the stretch runs on the picture smoothed (1 px) and binned 2 x 2; the full-size
  detail comes back on the first principal component only (`color_products.dcs_view`).  Olifants: the color noise at
  the pixel scale 5.9 -> 2.4 levels, the detail kept.
- **What stands in front of the terrain part is not terrain** (`sky.off_terrain`; Wildcat Ridge, "the floating artifact
  ... Try something new"): the masked mesh there has a wall 4 to 8 m from the pivot, from the ground to 7 deg over the
  horizon, painted with the ground and sky behind it - in the panorama's depth, not in the one-sheet terrain part.  The
  center depth is compared with the terrain part seen from the pivot: near surface in front of it (or where it has
  nothing) takes its depth, or the depth around it.  The shell also draws the near quads the terrain part does not cover.
- Painted skins: only within 16 m (a far skin stays a surface of the shell: taken out, the crest's picture stayed on the
  far shell - Wildcat Ridge) and only as smooth as the sky (Taylorfjellet: 40 square degrees of pale ground were taken).
- Model check: the largest piece not drawn or 40 levels off the panorama, in square degrees (limit 5).
- **Enhanced color** ("find the black level, clip just below it, then gamma correct so that the brightest parts of the
  terrain are just barely not saturated ... on an ods by ods basis"): black 10 % under the terrain band's 0.5 % point,
  gamma 2.2, the band's 99.9 % point at 249 of 255, from each station's 16-bit panorama (`linear16.tone_enhanced2`).
- Enhanced color, the same evening ("The enhanced version should stretch and white balance the colors more to make the
  blues and reds pop"): each channel with its OWN black and white from the terrain band (the terrain balanced to gray),
  the gamma that puts the terrain's median at mid-range (1 to 2.2; Olifants: 1.0), saturation x 1.45
  (`linear16.tone_enhanced3`, levels `enhanced_channel_levels_v3`).  The balance goes 0.35 of the way to each channel's
  own levels ("The lower right enhanced color is too blue": in full, the far ground toward the Sun came out blue).
- Enhanced color, 19:43 ("The enhanced should see further into the shadows"): gamma 1.8 for every station, on the
  brightness only - the channels keep their ratios, so the colors do not fade with it (levels `..._v4`).
- `python -m rpp.ibr.wall_sources FOLDER`: which images made the mesh in front of a station's terrain part (the cloud's
  points there and COLMAP's `fused.ply.vis`) - a report, nothing changed ("run the diagnostic first so that we know which
  images to exclude later").
- **The sky is cleaned, the land in it is not touched** (`sky.station_sky`, `sky.clean_sky`; Christian, 24 Nov: each
  station gets "cleaning the sky without removing distant hill, Mt, and valleys").  The smooth sky is the rendered sky
  folded about the Sun's azimuth (where the two sides differ, the brighter: a frame's dark edge is on one side only).
  A pixel takes it by the render's own sky weight - and not at all on a surface, nor where the picture is 4 % off the
  smooth sky AND joined to the skyline side: distant hills, mountains, a valley's far rim and their haze stay exactly
  as rendered.  One sky for both eyes and both variants.  Olifants: the dark patch 27 deg up is gone; Taylorfjellet and
  Bright Angel: hills and skyline unchanged (a rectangle on Bright Angel's skyline is kept too - it is joined to it).
- Viewer, in a headset: a change of station fades through black ("A short fade would be great") - 0.18 s out once the
  next station's files are in hand, the surfaces changed behind the veil, 0.32 s in.  On a screen nothing fades.
- Viewer: the head may be 2 m to the side of the pivot (1 m before) and 1 m under it, but no more than 10 cm over the
  cameras' height - past a limit the site comes along ("The height of the pivot should be limited to 10 cm above the
  ncam height ... The lateral extent of the pivot should be expanded from 1 m to 2 m").

## 1.0.6 — 22 Nov 2026 (branch v1p01)
The panoramas change (the sky above the frames, small islands of other frames' colors), so every station is made
again, not only its model.

- **The panorama's sky is not extrapolated above what the frames saw** (`skyline_sky`, `SKY_HOLD`; Rockytop in the
  headset: "the top pole has artifacts in the sky").  The sky above the skyline is a fit - a cubic in elevation with
  three azimuth harmonics - to the sky the frames saw, which at Rockytop ends at about 33 deg; evaluated to the zenith
  it ran to a dark red patch at 50-75 deg (Sol0461) and to a violet oval (Wildcat Ridge).  Above the highest fitted
  elevation the fit is now held there, and its azimuth terms fade out over 15 deg: one color per row up high.
- **A small island colored only by a frame of another place or time takes its rim's colors** (`fill_islands`; "the
  white disc at Van Zyl's rock").  The station's own frames do not see that spot (the rover's deck is in front of it
  in the one frame that looks there), so a context frame of sol 49, taken 8 m away at another time of day, colored it:
  sunlit there, in the rock's shadow in the station's frames - a light disc in dark ground.  Islands of context or
  fill-only colors up to 0.6 deg² that the station's own frames ring are now filled from their rim.
- **The terrain is held under the mast's skyline** (`pano_skyline`, `SkyCeiling`; "the white fill behind Skinner's
  crest").  Behind Skinner Ridge's crest the mesh's top surfaces stood up to a meter above the line where the frames
  see sky; seen from the mast those directions are sky, so they took the sky's white (64 m² of the 1.0.4 model within
  19 m, 91 % of it in directions where the panorama shows sky).  Free-space carving from the mast: where the panorama
  shows sky nothing solid lies along the ray, so the one-sheet terrain is held under the skyline's ray of its azimuth -
  0.1 deg above it at the crest (the crest that makes the skyline stays), 0.3 deg under it behind the crest (what the
  mast did not see stays hidden from it and takes the crest's colors), nothing within 3 m or under a skyline below the
  horizon.  Skinner Ridge: 49 m² lowered by 0.17 m (median), all beyond 10 m in azimuths 270-30 deg; Rockytop,
  Wildcat Ridge and Van Zyl: nothing.
- **A Mastcam-Z version's full 3D rover is its Navcam station's** (`--rover-part-from`, `copy_part`; "The z34 full 3d
  should use the ncam rover texture").  Its own frames do not color the rover (they are no deck pan) and its context
  frames never do, so its rover was mostly gray; the two runs share the pivot and the rover model, so the Navcam run's
  rover part is copied in.
- **Viewer: no black screen between stations; the neighbors' 3D files fetched ahead.**  The old station's surfaces
  stay until the new ones are made, then the two are swapped in one frame (they were dropped before the new file was
  fetched).  Once a station is up, the 3D files of the stations before and after it are fetched in the background
  (four kept).  The headset holds two stations' textures for a moment during the swap.
- **Full 3D models to Sketchfab as drafts** (`rpp.ibr.sketchfab`, `single-sites --sketchfab`, `--sketchfab-test`): after
  a station is published, its full 3D model in the standard color - with the rover, and the terrain alone - is
  uploaded as two drafts (never published from here), set shadeless, and recorded in `<station>/sketchfab.json`; a
  station made again replaces its models' files.  The account's API token is read from the environment variable
  `RPP_SKETCHFAB_TOKEN` and is written nowhere.  A failure never fails the run.  `--sketchfab-test` checks the token
  and uploads one made station, for a trial before a long run.  Camera limits are set in Sketchfab's editor.
- Bell Island Large's alignment "fail" is the attitude check, not the alignment: all 464 images registered at 0.56 px,
  but the frames' label attitudes differ from the solution by 2.8 deg at the 95th percentile (fail at 2), mostly the
  31 frames of S072D0000 (2.0 deg; the others 0.6-1.3) - the rover's pointing knowledge at that station.
- Not in this version: sewing `mesh.ply`'s sheets.  The viewer's terrain is one sheet; in the panoramas the rays that
  pass through a crack are a few hundred pixels of an 8k eye (Van Zyl 432, Rockytop 243, Skinner Ridge 236) - the thin
  light lines on Van Zyl's rock among them.

## 1.0.5 — 22 Nov 2026 (branch v1p01)
The full 3D model only; meshes, depth maps and panoramas are those of 1.0.4.

- **The viewer's terrain is one sheet** (`rpp.ibr.station_mesh.top_sheet`).  It was the station mesh's triangles
  simplified (2.5 million to 500,000), and that mesh is several surfaces that are not sewn - the height field near
  the rover, the Poisson patches on its steep faces, the zones beyond, the fill and its underlay.  Their rims, cracks
  and overlaps came out of the simplification as arcs, flaps and holes one could see through (Van Zyl, the rocks at
  3.9 m: 1.0.4 bridged some cracks in `mesh.ply`, the viewer model still showed them).  Now the mesh's top surface is
  sampled straight down on a 2.5 cm grid - one height per place, a narrow pit (a crack fallen through to the sheet
  beneath) raised to its rim - and that sheet is simplified to the same 500,000 triangles, in a space scaled by the
  range so that the triangles are smaller near the rover.  Measured against the top surface of `mesh.ply`:
  Van Zyl, 95 % of places within 1.3 mm at 1-4 m and 2.7 mm at 14-20 m (1.0.4: 6.4 and 30 mm); Rockytop Sol0461, median
  0.2 - 0.3 mm (1.0.4: 3.5 mm near, 19 mm far).  Triangle edges at Van Zyl: 5.6 cm at 2-4 m, 11 cm beyond 10 m (9 - 10 cm
  everywhere before).  The simplification goes in passes that each keep half of the triangles, and the sheet is
  repaired after every pass (`simplify_in_steps`, `repair_sheet`: triangles without area, repeated ones and edges
  of more than two triangles removed; a triangle folded over smoothed out, or dropped and its hole closed) - four
  passes from 4.0 million at Van Zyl, 1,409 / 628 / 313 / 4 folds put right, none left, no open edge inside the sheet.
  The rocks by the rover (within 6 m, where the ground rises 8 cm in 25 cm) are checked against the grid after the
  last pass and the record says how far off they are (`top_sheet.near_rocks`; Van Zyl: 1.0 mm at 95 % of 20,886
  places, 1.7 mm at 99 %, 17 mm at the worst one); over 3 mm at 95 % the sheet is simplified again with 1.3 times
  the triangles.  What one sheet gives up is the underside of an overhang.  `TOP_SHEET = False` is the terrain of
  before; a failure of the sheet falls back to it with a warning.
- **Hidden ground takes colors grown in from its seen edges** (`grown_vertex_colors`, `grow_cells`).  A triangle the
  mast does not see has a cell of its own; a cell's texels no frame colored took one flat color per cell - the flat,
  jagged shards behind rocks.  They now take the color interpolated between the triangle's corners, the corners'
  colors being the harmonic interpolation of the seen surface around the patch; the texels a frame colored stay.
- The rule of 1.0.2 that gave a hidden triangle under another sheet the mast's picture is off for the one sheet (it
  has nothing beneath it): at Rockytop 68,469 triangles took it, behind rocks the rock's lit face.
- When the hidden triangles' cells do not fit beside the disc (a site of many rocks), only those nearer the mast get
  cells (10, 7.5, 5, 3.5, 2.5 m), the others the disc's picture; it was an error that left the station without a model.
- **A station's model is made again alone when only the model's code changed.**  Every part's record carries
  `model_code` (a hash of `station_mesh.py`); `single-sites` runs `rpp ods ... --station-mesh-only` for a variant
  whose panorama is up to date and whose model is of other code (the step "model" in the status and the summary), and
  such a station is not "done".  `station_mesh.py` is out of the hash of the mesh / panorama code, and
  `SAME_PRODUCTS` names this code as making the same meshes, maps and panoramas as 1.0.4's (`9360937dcbf555b7`): the
  stations made on 1.0.4 get their models again (about a quarter of an hour each), not their panoramas (an hour).
  The model made alone reads the panorama's sky from the 16-bit file of the run before and writes the texture's
  color skins.
- Viewer: the Beta label is to the right of the steering wheel; B held for 0.7 s starts the drive where the station
  has it, or ends it (the keyboard's B and the right controller's B; a short press is still stereo / full 3D, done
  when the button comes up); the stick's click no longer starts the drive.
- Viewer: a station without the full 3D model is left out of the page (the list keeps it; `?all=1` shows every
  station); it shows again when a run uploads its model.
- **The horizon shell has no gap** (`horizon_shell`; in the headset "a black semi circle behind Skinner Ridge and the
  others").  Its first ring was at the angle of 17 m on level ground, the same at every azimuth; where the ground
  falls away the surface at that angle is far beyond the near terrain's end (Skinner Ridge, to the south: 32 m at
  -10 deg, the terrain ends at 20 m), and a ray below the horizontal that met nothing was put on level ground under
  the mast - nearer than 17 m, so its triangles were left out.  The first ring is now the lowest angle at which any
  azimuth is 17 m away, such a ray is no nearer than the ring beneath it, and a triangle with a corner on the far
  surface or the sky is always kept (the far surface 105 m overhead left a wedge of the zenith without sky).
  Directions with nothing drawn, seen from the mast (2.88 million): Skinner Ridge 32,637 to 30, Wildcat Ridge 4,699
  to 18 (the rest are cracks of the 1.0.4 terrain, which the one sheet does not have).
  Where a floater is taken out of the terrain (below) the shell follows a ray past it to what the terrain draws or,
  beyond the terrain's 20 m, to the surface out there (`horizon_shell(near=...)`): before, the shell left that
  direction to the near terrain, which no longer drew anything there (Wildcat Ridge: 4,026 directions black where the
  floater was; Rockytop Sol0461: 735; now none, from the mast or 0.5 m off it).
- **A floater is not taken into the terrain** (`under_floaters`; Wildcat Ridge: "a bad floater attached to the ground
  in front of the rover" - a sheet 5.4 m long, 2 m over the slope, on a thin post; Rockytop has one 17 m out).  The
  top surface is lowered to the surface beneath where it floats (0.4 m of air or more under 0.6 m of mesh or less),
  piece by piece: a piece goes when the ground does not hold it (less than a tenth of its rim is joined to ground
  1.5 m broad or more), it is more than twice as large as the narrow thing it stands on, and the mast sees the
  ground under half of it or more; its post goes with it.  Wildcat Ridge: 3.3 m2 lowered by up to 2.25 m; Rockytop
  Sol0461: 4.6 m2 by up to 2.9 m; Skinner Ridge: nothing (its ledges and the boulder by the rover stay whole).
- **The sky above the skyline is a model of the panorama's sky** (`sky_model`; Rockytop: "the top pole has artifacts
  in the sky").  The panorama of Sol0461 has a dark red patch at 60 - 75 deg and Wildcat Ridge's a violet oval over
  the ridge; the texture took the panorama's pixels.  Now: one color per degree of elevation (the median over the
  azimuths without empty and outlying pixels), and along the skyline's circle the panorama's own color in each
  direction, fading into it over 12 deg.  The panoramas themselves are not changed (see "Not in this version").
- **The rover is textured wherever the station's Navcam frames see it** (the rover model had more gray surfaces than
  it should).  A triangle was textured when it could be seen from within 1 m of the pivot; now also when a frame
  of the station sees it (in the frame, nothing of the mesh between).  And a texel no frame colored - the frames' rover
  masks miss thin parts and edges (struts, a wheel's rim, the arm), and a pixel the mask calls terrain may not color
  the model - is colored in a second pass by the station's own Navcam frames without the masks
  (`ROVER_UNMASKED_PASS`; context frames still never color the rover).  The record says how many triangles each way
  and how many texels the second pass colored.  Sol0461 on 1.0.4: 55 % of the rover's area textured and 77 % of those
  texels colored by a frame - the rest was gray.
- **`single-sites --terrain regular`**: the block's terrain as with `block`, but of a LARGE or HUGE block only a part,
  so that fewer depth maps are made - the alignment is the large block's.  The part: the frames of the sols of the
  regular block of the same place (`van_zyl_overlook`, sols 49-71, for a station of `van_zyl_overlook_huge`: 4 of its
  26 waypoints), when the station's sol is one of them; else (no regular block in the site definitions, or the
  station is not of its sols) the frames of the stations within 30 m of it; and always its own.  The cloud is
  `colmap/dense_block_<name>_<families>`.  `rpp dense --block-images` takes patterns (`???_0052_*`).  A station
  made before with the whole block's cloud is made again (its commands differ).
- `single-sites --check-done`: nothing run - exit 0 when every station of the run is made as these arguments would
  make it (every step after the cloud with these commands, the full 3D model of this code), else 1.  The batch file
  runs Van Zyl from its own frames only when the regular terrain did not make it - not when only its upload failed.
- Not in this version: the mesh's own cracks (`mesh.ply` is as 1.0.4 makes it; the panoramas, rendered from the mast,
  do not show them), the white disc at the base of the rock at Van Zyl (in the panorama itself; origin not found),
  the patches in the panoramas' own sky (the red one of Sol0461; they are in the ODS images, not only the model), and
  ground the fill puts above the real skyline behind a crest (Skinner Ridge: it takes the sky's white).

## 1.0.4 — 21 Nov 2026 (branch v1p01)
- Station mesh, one sheet (`rpp.ibr.mesh.tidy_sheets`, after the fill; `mesh_report.json` `fill.tidy`): within 10 m
  the long triangles seen edge-on from the pivot are dropped; a level measured triangle wholly under another piece of
  the measured surface within 0.35 m is dropped (the zones overlap by 0.6 m at 4, 12, 20 and 30 m: two sheets 5 mm
  apart); pieces of fewer than 60 triangles are dropped; holes of at most 80 edges and 0.3 m are closed with a fan.
  Measured on Van Zyl (Sol0052): 618 slivers, 91,135 triangles of a lower sheet, 7,680 in 1,020 small pieces, 2,407
  holes closed; rays from four eye places that end on the fill or on nothing: unchanged.
- Cracks bridged (`zip_cracks`): every boundary edge of the measured surface gets a triangle to the nearest boundary
  vertex of another boundary loop within 0.12 m (x range / 4 m beyond 4 m).  Found on the Van Zyl rock at 3.9 m,
  azimuth 45 deg: where the height field hands a steep face to the Poisson patch the two meet without shared
  vertices - rings of cracks around the rock's faces, the fill showing through, which the viewer mesh's
  simplification (500,000 triangles to 20 m, 10 cm edges) turns into arcs and flaps.  46,192 triangles on Van Zyl.
- Not done as first written, because it made holes on Van Zyl: dropping the lower sheet within one piece (it takes
  the ground under a rock's overhang; `TIDY_SAME_PIECE`), by the centroid alone (cracks where two sheets cross;
  `TIDY_WHOLLY`), and dropping the fill's underlay (`TIDY_DROP_FILL`: rays ending on nothing below -10 degrees went
  from 0 to 9,201).  The fill and the measured points are still meshed apart.

## 1.0.3 — 21 Nov 2026 (branch v1p01)
- A new version number, so that every station is made again on the code of this evening (a station is "done" only
  when it was made by the running code): the sky of the full 3D texture from the panorama, sheets under the surface
  textured like the surface, the hue-preserving 8-bit roll-off, the Navcam left / right factor, the 8192 px rover
  texture, the stern cross piece, the welcome view.
- JOSS figures (`make_figures.bat` stood still on them): a block's dense cloud is read in parts, cropped to the
  figure's area and thinned to 12 M points as it is read (it was loaded whole and sorted); isolated points are
  counted on the occupied cells (one far point made a very large grid); the manifest's camera models are read once,
  not at every stop; image names of `images.bin` are read in blocks.  Every figure with data prints its steps with
  the seconds since it began, so a slow step names itself.
- JOSS figures, the note of 21 Nov: figure 2 panel titles 8.5 pt and the Sol 52 left eye x 1.03 (figure only;
  `FIG2_LEFT_GAIN`); figure 3 tilt 1.5 deg (was 3) and the Van Zyl cloud's colors x 1.25 (colored from images of the
  earlier brightness); the paper's files `figure1.png` ... `figure4.png` are copies of the diagram and the Sol 52 /
  Van Zyl versions.
- Station runs: `--first rockytop oeb --reverse` runs the names of `--first` in the order given (they were mixed by
  sol), then the others from the latest sol back; `oeb` is the landing site's block (butler_landing).
- Viewer: the screen controls begin with the space bar, and the arrows are named apart (right: next site, left:
  previous site); the phone's two buttons too.

## 1.0.2 — 21 Nov 2026 (branch v1p01; numbered 1.0.1.dev0 and 1.0.2.dev0 during the day)
- Brightness: the scale of every camera x 1.1 (`color.scale_rad_to_int16` 2e5 -> 2.2e5; for some hours of 21 Nov a
  key of its own, `color.brightness_gain`).  The level had been set on blocks imaged near perihelion; the
  Sun-distance term darkens those by 0.82, so the new scale puts them at 0.90 of their old level and the aphelion
  blocks at 1.31.  A block processed before 1.0.1 keeps its saved scale for its own images; its station frames get
  the factor with the distance term (`rpp.ibr.linear16.block_config`), the level of a block processed today.
- Freeze: `--zcam-sites SITE ...` runs the zjoints step's site runs for those sites alone (the pipeline's own
  `--zcam-sites`); the joints take the other sites' finished blocks as they are, and zfinal still runs every site.
  The list stays with the run (a restart at logon keeps it; `--zcam-sites all` ends it).  For the 21 Nov restart of
  freeze 3: Seitah Overlook, Issole / Seitah South and the four other blocks the Sun-distance term brightens by 16 %
  or more (Belva, Rochette, Chal Rocks large, South Arm).
- Full 3D texture: projected from the pivot itself, the panorama's center (0.5 m above it until 1.0) - no sliver of
  unseen ground behind each rock, colored from other frames, outlines it.  The sky is the frames' own (not white):
  far texels keep their colors below the skyline's circle (the hazy crater rim and the delta at Van Zyl had been
  whitened as sky) and are a 3 deg Gaussian mean of the far texels above it (`station_mesh.smooth_sky`).
- A station rendered from Mastcam-Z frames (the Z34 versions) takes the pivot of its Navcam frames, not one fitted
  to the Mastcam-Z centers.
- Rover: charts to 50 deg and 1 m (35 deg, 0.6 m: 21,800 charts on the model, now 14,200); the texture is made
  and kept at 8192 px and reduced to 4096 px in the viewer's .glb files; the stern cross piece of the body (the 0.72 m
  wide piece at x -1.71..-1.47 and its fittings) 1 cm down and 2 deg clockwise (`rover_model.PART_NUDGE`, set by
  eye; for an hour it was on the high-gain antenna, the wrong piece).
- Publishing: a station run with no station to publish (its station skipped) rebuilds no entry.  An empty list
  was read as "every station": the viewer's list got local paths for the 17 stations of the output root and
  nothing was uploaded (21 Nov 17:14, from a 1.0.0rc1 run).
- Standard 8-bit view (`linear16.tone_pipeline`): above the knee (235) the brightest channel is rolled off and the
  others with it, and the color fades to white (`PIPELINE_FADE`).  Rolled off channel by channel, a sky at the knee
  changed hue - a white band over the horizon and purple columns above it in the brighter images of 1.0.1.  Nothing
  changes where no channel is above the knee.  The 16 bits had headroom throughout (Van Zyl: 448 of 1024 at most).
- Full 3D sky: above the skyline's circle the texture takes the panorama's sky in each texel's direction
  (`station_mesh.pano_sky`), not its own far texels - those, filled column by column where no frame saw the sky, ran
  as streaks to the zenith.  The panorama's sky is one smooth fit.
- Full 3D texture: a hidden triangle that lies within 0.35 m under another sheet of the mesh takes the disc like
  the sheet above it (`station_mesh.under_a_sheet`).  The fill's sheets are not sewn to the measured ground, and
  through the cracks one saw the sheet beneath in a cell's fill tone - gray slivers along the patch under the rover.
- Navcam left and right: `color.brightness_by_eye` {"NL": 0.980, "NR": 1.021} - right / left 0.96.  On 11 stereo
  pairs of sols 72-1601 (RAD products, matched points) the right eye's radiance is 0.955 of the left's (median;
  pairs 0.90-0.98); another measurement gave about 0.97.  Re-estimating the flat fields is parked.
- The version is 1.0.2.
- Welcome view: Van Zyl's own entry with every variant (stereo, rover, full 3D), opened in the original color, made
  again after an upload so its files have their dataset addresses; WEST in the sky only with the info page; the
  "Mars 2020 Perseverance rover" line lower, blue in orange; the home button 40 px, white at home, orange elsewhere.
- Viewer: full 3D is the default terrain mode (a station opens in it where it has it, until the visitor chooses
  another); the welcome view shows Van Zyl's own pictures, not muted copies, and opens in the original (raw) color.
- Freeze: the blocks' own mask checkpoint file is passed to every site run (`Run.mask_set`).  A run whose chosen
  model was that same file recorded no setting, and on 1.0.1 the site runs took the default registry name
  `rpp_mask_v5`, which was not on the computer: every block of the 21 Nov restart failed within a minute.
- The 16-bit images 1.25 times lower, the 8-bit images the same: `color.scale_rad_to_int16` 1.76e5 and
  `color.scale_int8_to_int16` 51.2 (2.2e5 and 64 for some hours).  The 16-bit range reaches 5 x 8-bit white.  The
  station frames (`images16/`) keep 64 counts per 8-bit count (`linear16.block_config`).
- Mastcam-Z ZCAM08323 (sol 298, Issole; a focus sweep looking down 25 to 60 degrees) is in the low focus state
  (`298:ZCAM08323` in the shipped list): in the 21 Nov Z34 joint its left eye measured 4669.0 / 4677.5 / 4689.6 px
  at focus 138 / 516 / 786, on the low line (4678.8 / 4688.4 / 4695.2) and 1 % under the high line; run as high it
  failed the joint's sequence-offset check (-11,876 / -12,433 ppm) and Z34 was not promoted.
- Stale products: a dense workspace records the block model and the image and mask sets it was made from
  (`rpp.sfm.dense.workspace_source`) and is rebuilt when the block was aligned or processed again (a changed mask
  set keeps the depth maps); a station's steps are keyed to the block (`single_sites.block_stamp`: the model and the
  radiometric key) and the station code key covers `image.py`, `radiometry.py`, `sun.py` and the tau table.
- Docs: a page on the Mars coordinate systems (`docs/coordinates.md`: the IAU 2000 sphere, planetocentric latitude,
  east longitude, the site, rover navigation, world, camera and station frames, the pixel origin, what each file
  carries, how Metashape reads the PNG position).
- Station runs leave a block alone while a run of it is going on (`single_sites.block_busy`, the block's
  `mppp_status.json`): a block being processed or aligned again keeps the `run_done.json` of the run before, and a
  station made then would mix old and new images.  `--wait-for-blocks` comes back to it.
- Metadata: every 16-bit station frame and every station product carries its provenance - XMP fields (station,
  areocentric latitude, east longitude, elevation, frame, block and block model, radiometric key, scales) and, for the
  frames, the EXIF GPS position Metashape reads.
- The version is 1.0.1 (branch `v1p01`; called 1.1 for a day).  "1.01" is not a version of its own for Python
  packaging - it is read as 1.1.
- Station products follow the radiometric settings: a cached 16-bit frame (`images16/`) made under other settings - or
  before 1.0.1, without the Sun's distance - is made again from its PDS product (`rpp.ibr.linear16.radiometry_key`), and
  a station's stored levels (`tone_levels.json`) are found again.  So an `rpv_process` run of 1.0.1 remakes every
  station's source frames with the new brightness; before this a station would have kept its old frames, or mixed old
  and new ones.  The frames and the record are written as whole files (two station runs may share a block's frames).
  The blocks' 8-bit images, features and alignments are not touched.
- Radiometry: the zenith scale carries the Sun's distance, s = (d_ref/d)² μ exp[−(τ − τ_ref)/(6μ)] with d from the
  orbit at the image's L_s and d_ref = 1.5237 au (`radiometry.apply_sun_distance`, on by default;
  `rpp.radiometry.sun_distance_scale`).  Sunlight varies by a factor 1.45 between perihelion and aphelion; ten station
  panoramas' ground levels differed by 1.77 before and 1.22 with it.  The manifest records `scale_sun_distance`.
  Images come out up to 22 % darker (L_s 251) or 19 % brighter (L_s 71) than with 1.0; a block processed before keeps
  its 8-bit images until it is processed again, its station panoramas get the term (docs/methods.md, section 4).
- RPV: the page tells a PC, a phone or a headset apart (`?device=` overrides it) and shows that device's controls in
  the welcome view.  On a phone the tilt moves the eye about the pivot (8 cm at 15 degrees, slowly re-centered;
  `?tilt=-1` reverses it, `?tilt=0` turns it off), two fingers pinch the zoom, and while driving one finger drags the
  rover; the buttons are larger.  A headset's browser shows the VR button and the controller list before VR.
- `rpp dense --cameras NZ --zooms 34`: a station's Navcam and Mastcam-Z 34 mm frames in their own workspace
  (`dense_<station>_NZ34`); `rpp fusion-compare --cloud NAME=PATH` meshes and scores such a cloud beside the block's,
  and every variant reports its spike triangles and hole-fill checks (the Z34 spike test,
  `rpp_v1p01_z34_spike_test.cmd`).
- The landing frames of sols 1-4 come into Butler Landing: the site keeps the `AUT_` sequences (`SEQUENCE_PREFIXES`), and
  station S001D0052, which the waypoint table does not have, is placed at the S003D0000 waypoint
  (`rpp.waypoints.table.STATION_ALIASES`; the rover did not move until sol 14), with the looser prior of a station
  without its own waypoint.

Station meshes without the misshapen fill and the failed depth maps behind them (Christian, 21 Nov 2026: "a wrong
large rounded hill behind the rover", "mesh floaters and spikes in rockytop" - "How can we prevent these sorts of
misshapen mesh artifacts?").

- **Depth range.** New station workspaces search depth 0.5-300 m (`dense.STATION_DEPTH_RANGE`) instead of each
  frame's tie-point range. The Van Zyl frame looking behind the rover had tie points out to 1.9 km; its search ran to
  2.3 km, its map kept 8 % of the frame and no ground within 8 m, and the sector behind the rover had no measured
  surface at all.
- **Depth-map check and repair.** After the stereo step every frame's geometric map is checked against its terrain
  (`check_depth_maps`: under 20 % of the frame and under 0.4 x the median frame = failed); a failed frame is made again
  once with the depth range (`stereo/rpp_depth_repair.json`), also in a workspace whose maps are otherwise kept, and
  `rpp dense` keeps the stereo step for it. 1.0's fused clouds are still accepted (the fusion code is unchanged).
- **Hole fill bounded by what was seen** (`mesh.FILL_SEEN_RULES`). The nodes away from measured surface are a
  harmonic (membrane) surface over the hole, which cannot rise above its rim (the cubic made the Van Zyl hill);
  seen from the pivot the fill stays under the ray to any farther measured surface the pivot sees (the Skinner Ridge
  "cone" climbed an outcrop's shadow in front of measured terrain); and under the measured skyline, where the
  measured surface reaches out (the dark "teeth" on the horizon at Rockytop, Wildcat Ridge and Chal Rocks). On six
  real meshes (Rockytop, Skinner Ridge, Wildcat Ridge, two Chal Rocks stations): fill above the skyline in 0-2
  two-degree sectors instead of 14-48, none in front of measured terrain at Skinner Ridge (was 165); the Van Zyl hill
  becomes a flat fill (its sector still needs the depth repair and the new context pair for real ground). A first try,
  a cap at the highest covered cell within 25 deg, made plateaus and is off (`FILL_RIM_BOUND`).
- **Mesh checks** in `mesh_report.json` ("fill" -> "checks") and as warnings in the log: the share of each 10 deg
  sector at 8-30 m left to fill (flags Van Zyl 330-10 deg), fill above the skyline, spike-like triangles.
- `read_colmap_array` refuses a truncated map file instead of looping for ever.
- Van Zyl (Sol0052): + the context pair NCAM02049 0671302876 of the sol 49 end-of-drive 360, which sees most of the
  sector behind the rover.

## 1.0.0rc1 — 2026-11-20

The first release candidate of 1.0. The pipeline's features and the station products are those of 0.99.53. This release cleans the code,
removes what earlier studies left behind, and makes RPP easier to install and to start with. The camera models are
still those of 0.99; 1.0.0 will carry the models of the third freeze run.

### Changed

- **The default rover mask model is `rpp_mask_v5`** (it was `rpp_mask_v3`). The third freeze run uses it.
  - A run key now names the mask model, so a block made with the old default is processed and aligned again under
    the new one. `--set mask_checkpoint=rpp_mask_v3` gives the keys of 0.99 and earlier and reuses those blocks.
  - A block processed with the checkpoint file that `rpp_mask_v5` was exported from
    (`convnext_tiny_s4_seg_20261118_v5p2_2.pt`, as in the third freeze run) has the same processing configuration
    as the default: its images are not processed again.
  - The Curiosity blocks (`rpp_studies.msl`) use `rpp_mask_v5` by default.
- **The PyPI package holds the pipeline only.** `pip install rover-photogrammetry` installs `rpp`. The research
  studies (`rpp_studies`) come with a source checkout (`git clone`, then `pip install -e .`), as before. `rpp calib`,
  `rpp zcam-states` and `rpp maps` say so when the studies are not there.
- **The viewer page is part of the package**: `rpp.viewer` (`index.html`, `vendor/`), moved from `docs/ods/`. An
  installed RPP can now write a local copy of the viewer (`rpp single-sites ... --publish DIR`). Without
  `RPP_VIEWER_DIR` and without a checkout named `rpv` beside a source checkout, `--upload` publishes into `./rpv`.
- **Install groups**: `[pipeline]` (masks, alignment, plots) is what `rpp run` needs; `[stations]` is the station
  products and the viewer (`[ibr]` still works). `[all]` is unchanged in what it installs.
- `rpp --help` is grouped by task and starts with the first steps.
- **`scripts\windows\rpv_process.bat`** is the station run for the viewer: `rpv_products_0p99p53.bat` of 0.99.53,
  with `update_rpp_rpv.bat` and `unpublish_station.bat` in it (`--unpublish LABEL ...`). Each window takes the first
  free checkout of `D:\code\RPP_rpv`, `_rpv_b`, `_rpv_c`, `_rpv_d`, so several runs share the stations through their
  locks. A checkout follows the branch of the tree the batch file is in, not a bundle. Log:
  `rpv_process_log_<slot>.txt`.
- **No nadir mark in the panoramas** (0.99.53, `nadir.MARK_IN_PANORAMA`): the mark is the picture
  `<prefix>_nadir_mark.png` alone, which the viewer lays on the ground (`ods.json`: `in_panorama: false`).
- **The rover's texture in the 3D modes has larger islands** (Christian: "the mesh_rover texture should also have
  larger texture islands if possible"): connected triangles that face within 35° share a chart of up to 0.6 m
  (`station_mesh.layout_charts`), in place of a cell per triangle. About 5 times finer texels in the same 4096²
  texture on a test mesh, and seams only at the charts' edges.
- **Every RPV product says who made it** (0.99.53): XMP `dc:creator` and `xmp:CreatorTool` in every JPEG and PNG of a
  station, `asset.generator` and `asset.extras` in the `.glb` files, `author` and `software` in `ods.json` and the
  `panos.json` entries.
- **The fused cloud is keyed on its own code** (`sfm/dense.py`), not on the station steps' code: a change to the
  panorama or mesh code no longer fuses every block again. The clouds of 0.99.51 to 0.99.53 are kept.
- The station code changed (the rover's texture charts), so every station is made once again under 1.0, from the
  mesh step on.
- **RPV:** B (headset) and the B key switch between the stereo terrain and the full 3D terrain and show the standard
  color each time (Christian, 20 Nov 2026).
- The freeze run needs RPP 1.0 (`rpp_studies.calibration.freeze.REQUIRED_VERSION`).
- Documentation: a new README, home page, installation page and roadmap; new pages
  [What is validated and what is experimental](https://ctate7163.github.io/RPP/status/) and
  [RPV: the Rover Photogrammetry Viewer](https://ctate7163.github.io/RPP/viewer/); the navigation is grouped.
- `CITATION.cff` carries the abstract, the keywords and the author's ORCID, and is the only source of the Zenodo
  record's metadata.
- The tests run on Linux and Windows in GitHub Actions.
- **Faster depth maps and a two-pass fusion** (`rpp dense`, every station and block workspace):
  - New depth maps match each image against its 12 best-connected images (COLMAP's default is 20) and sample every
    other pixel of the 11 x 11 matching window (`window_step 2`). `--sources N` (0: COLMAP's 20) and
    `--window-step 1` give the full work. The speed-up is an estimate (about 2-4 x) until the first block is timed.
  - A workspace that already holds depth maps (the 0.99 blocks, a block stopped part way) keeps the options its maps
    were made with, so no map is made again. `--restereo` makes them again with the new options.
  - `rpp dense --two-pass-fusion` (experimental, off by default): a loose fusion (two agreeing pixels: the far
    terrain that one stereo pair sees) and a strict one (four pixels, 1 px, 8°), merged: every strict point plus the
    loose points more than 2 working pixels from any strict point (`fused_loose.ply`, `fused_strict.ply`,
    `rpp_fusion_merge.json`). The default fusion is 0.99's, and the fused clouds of 0.99.51 to 0.99.53 are kept.
- **`rpp fusion-compare`** (experimental): fusion and mesh variants of a station's block cloud, made from the existing
  depth maps into `compare/` beside the cloud, and scored against the block's tie points ring by ring, with a "worse",
  "not worse" or "better" verdict. The variants are the two-pass fusion, a depth-map filter before the fusion
  (`rpp.sfm.depth_filter`: depth edges, small islands, back-facing normals, an optional range limit per camera), both
  together, and COLMAP's Delaunay mesher. The station products, the block's depth maps and its `fused.ply` are not
  changed. See [Station products](docs/station-products.md).
- **The JOSS figures 1-4 are in the standard figure set** (`make_figures.bat`, `rpp_studies.paper.joss_figures`): the
  pipeline diagram, the Navcam pairs of sols 9 and 52, the aligned blocks of Butler Landing, Van Zyl Overlook and
  Rockytop, and the 3D assets of the stations of sols 9, 461 and 52, one entry per file at 400 dpi. An entry whose
  input is missing is skipped with one line saying why. The oblique views and renders are ray cast, and the rover
  models are RPP's own model with the arm in its stowed pose from the image labels.
- **Belva Crater (`belva_crater_large`) starts at sol 770**, with no nearby frames from before it
  (`NEARBY_FROM_FIRST_SOL`). The freeze-3 block, `mars2020_sol_0768_belva_crater_large_zcam`, held 42 frames of
  sols 766 and 768. The block made from now on is `mars2020_sol_0770_belva_crater_large_zcam`.
- The Sol 784 station (`Sol0784_S039D0926`) takes the sol 797 NCAM03795 and NCAM02797 pairs as context, besides
  the sol 784 NCAM00301 pair. A station's new `zcam_context` list is context for its Mastcam-Z 34 mm version only:
  `Sol0789_S039D0926_Z34` takes the ZCAM08826 frames (sol 805, 110 frames).
- `rpp dense --add-images` takes name patterns (`N?F_*_N0390926NCAM*.png`), as `rpp ods --context-images` does, so
  a Mastcam-Z version run with `--terrain own` meshes its station and context frames. A pattern that matches nothing
  is left out with a note.
- **A station is named by its sol** (Christian, 20 Nov 2026: "there cannot be two eod locations on one sol"):
  `Sol0052`, not `Sol0052_S003D2046`; a Mastcam-Z version is `Sol0789_Z34`. The site and drive stay in the station
  list's `"station"` field and in `station.json`. The old names still select a station (`rpv_process.bat
  Sol0052_S003D2046`, `--unpublish`), a station list with old names is read with the new ones (two stations of one
  sol keep their long names), the viewer lists a station once under its new name, and old viewer links
  (`#Sol0052_S003D2046/...`) open the renamed station.
- The full 3D model's texture charts take triangles without area (Van Zyl: "the station mesh's part was not made
  (OverflowError: int too big to convert)").
- RPP is archived on Zenodo: doi:10.5281/zenodo.24408629 for every version (README badge, `CITATION.cff`, `docs/citing.md`),
  doi:10.5281/zenodo.24408630 for v1.0.0rc1.
- Van Zyl (`Sol0052`) takes the sol 49 frames NCAM00302 (S003D1940) and NCAM03049 (S003D1950) as context instead of the
  sol 33 ones.
- **One skyline and a smooth sky** (Van Zyl: "the van zyl sky still has artifacts", "Make sure to improve the horizon
  and sky boundary problem"):
  - In each panorama eye the skyline is one row per column: the top of the terrain that stands on the ground (the mesh
    and the plane, and far pixels darker than midway between the sky and the ground, followed up from the horizon),
    median filtered over 1 deg of azimuth. Above it the sky is a smooth fit to its own pixels (the log of each color
    channel: a cubic in elevation times azimuth harmonics to the third, which fade out at the zenith), so the frames'
    footprints, their edges and the fills' seams are gone. Below it, far pixels as bright as the sky take the colors
    of the terrain on either side in their row.
  - In the full 3D texture the white sky ends at one skyline per 0.25 deg of azimuth (median filtered over 2.25 deg):
    above it every far texel is white, below it none is, and a far texel below it that was taken for sky is filled
    from the hills around it.
- The viewer's normal map of the 3D modes is black beyond 100 m from the mast axis, as the sky.
- The sky is told from the terrain by a first fit to the sky above 10 deg (a far pixel 5 % darker or redder than it
  is terrain), and kept as it is just above the skyline (the original up to 1.5 deg, the fit from 6 deg up; "it
  should have a softer touch near the horizon"): hazy distant mountains stay. Only small specks below the skyline are
  recolored. Checked on the 0.99 panoramas of Sol 9, 52, 86 and 362.
- CI: the docs build and the tests run again on Python 3.10 and 3.11 - three studies' f-strings used Python 3.12
  syntax (quotes reused inside, a backslash), so mkdocstrings could not read `rpp_studies.calibration.hazfit` and the
  3.11 tests could not import them; British spellings and an `RPP_` variable read outside `rpp.env` from today's
  changes fixed; a PDS test-data fetch that fails no longer stops the test session.
- RPV: the drive is back on the 2D page - the steering wheel above the rover button shows wherever the station has
  the drive (no longer only with `?experimental=1`); on a screen up / down arrows drive and left / right turn. In the
  headset, while driving, either thumbstick's left / right turns the rover (the viewer rides along) instead of the
  view; forward / back is still the track on that side.
- `RPP_BLOCK_ROOTS` (roots separated by `;`): a station whose block is not aligned in the run's root is looked for
  there, and its products still go to the run's output root (Van Zyl, aligned only in `D:\rover_blocks`, in a run
  on `D:\rover_blocks_f3`).

### Removed

- **The names from before 0.99**: the alias packages `mppp` and `mppp_studies`, the `mppp` command, `MPPPImage` and
  `scripts/windows/mppp_env.bat`. Use `rpp`, `rpp_studies` and `RPPImage`. Still read, so that earlier work is
  reused: the `MPPP_*` environment variables, the old mask-model names in a block's configuration, and the file
  names RPP writes into a work folder (`rpp.ondisk`).
- **Earlier studies** in `rpp_studies.misc`: the calibration scripts from before 0.91 (`calibration_old`), the lens
  and temperature-bin experiments (`experiments`), the Navcam calibration notes of 0.52 and 0.53, the
  site-appearance analysis and their tests. `zcam_lines` moved to `rpp_studies.calibration`.
- **Batch files and scripts of finished work**: `zcam_joints_097.bat`, `zcam_backlash_rerun.bat`,
  `run_zcam_states.bat`, `check_rpp_reuse.bat`, `sync_rpp.bat`, `sites_status.bat`, `scripts/check_reuse.py` and
  `scripts/_make_notebooks_0p96.py`. `scripts/windows` holds 23 files.
- `.zenodo.json`.

Everything removed is in the git history at the tag `pre-v1.0-archive` (0.99.53).
