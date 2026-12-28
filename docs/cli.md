# Command line

The `rpp` command is installed with the package (`python -m rover_photogrammetry` is the same). The gray boxes are what each command prints with
`--help`. Settings of `process`, `align` and `run` are the fields of `rover_photogrammetry.pipeline.Settings` (see the [API reference](api.md));
`--set NAME=VALUE` overrides one.

## rpp

<!-- help  -->
```text
usage: rpp [-h] [-v | -q] [--log FILE] [--version]
           {process,align,run,sites,gui,cmods,mask,example,waypoints,pds,cmod,view,ods-placed,single-sites,hf-check,mesh,depthmaps,ods,fusion-compare,dense,metashape,nerfstudio,doctor,version} ...

rpp: Mars rover PDS images to aligned, true-scale 3D.

  First steps
    rpp doctor                       what is installed and set, and what is missing
    rpp example fetch                download a small Mars 2020 example (Rockytop, 44 PDS products)
    rpp run rockytop_example --zcam  process and align it

  The pipeline
    rpp pds fetch --sols A B         download the PDS products of a sol range into RPP_PDS
    rpp sites [list|check|folder]    the blocks of rover stations RPP knows (rover_photogrammetry/data/sites.json)
    rpp process SITE|WORK            PDS products to 16-bit images, masks, cameras and poses
    rpp align WORK                   the COLMAP project: features, matching, bundle adjustment, health report
    rpp run SITE|WORK                process, then align
    rpp cmods [list|status|...]      the camera models in use
    rpp mask [list|fetch|install]    the rover mask model

  Exports
    rpp gui                          the files that open a finished block in COLMAP or Metashape
    rpp metashape WORK               an Agisoft Metashape job from an aligned block
    rpp nerfstudio WORK              a Nerfstudio data set from an aligned block

  Station products and the viewer (experimental; the "stations" extra)
    rpp dense WORK --station S       the dense cloud around one rover station
    rpp mesh / depthmaps / ods       its mesh, per-image depth maps and stereo panorama
    rpp single-sites [STATION ...]   all of the above for the stations of a list, and the viewer's files
    rpp view DIR                     a local copy of the viewer (single-sites --publish DIR) in the browser
    rpp fusion-compare STATION ...   fusion and mesh variants, scored apart from the products

"rpp COMMAND --help" lists a command's options.  -v / -q set the logging level and --log FILE copies the log to a
file.  process, align and run also write <WORK>/runs/<time>/log.txt and <WORK>/mppp_status.json.  Exit codes: 0 ok,
1 failed, 2 bad arguments, 3 a run is already going on.  Documentation: https://ctate7163.github.io/RPP/

positional arguments:
  {process,align,run,sites,gui,cmods,mask,example,waypoints,pds,cmod,view,ods-placed,single-sites,hf-check,mesh,depthmaps,ods,fusion-compare,dense,metashape,nerfstudio,doctor,version}
    process             select the PDS products of a site and process them into <WORK>/processed
    align               align the images processed in a WORK folder
    run                 process, then align a site
    sites               the site definitions
    gui                 write the viewer files (open_in_colmap.bat, open_in_metashape.bat ...)
                        into finished projects
    cmods               the camera models in use
    mask                the terrain mask model
    example             the Mars 2020 example data (Rockytop, sols 461-464): fetch or build
    waypoints           the rover waypoint table in use (cached download or packaged snapshot)
    pds                 0.99.5: Mars 2020 products from the PDS Imaging Node into the local
                        archive
    cmod                RPP's camera model for a product, as a CAHVOR(E) text file
                        (<product>.cahvor); needs only the product's label, no GPU, mask model or
                        COLMAP
    view                serve a local copy of the viewer (made with rpp single-sites --publish
                        DIR) to this computer's browser, until Ctrl+C
    ods-placed          rpp ods with the Mastcam-Z frames the block's alignment dropped, placed at
                        the station (rover_photogrammetry.ibr.placed); the arguments of rpp ods,
                        and --place, --place-only
    single-sites        the single-station test sites of
                        rover_photogrammetry/data/single_sites.json - dense, mesh, depthmaps, ods,
                        rover masked and shown (rover_photogrammetry.ibr.single_sites)
    hf-check            0.99.3: the panoramas' Hugging Face dataset is reachable and serves the
                        viewer's origin (rover_photogrammetry.ibr.hf)
    mesh                0.96: the surface of one station of a finished block: a clean mesh to 30 m
                        from the mast axis, the ground plane to 100 m, the sky at infinity
                        (rover_photogrammetry.ibr.mesh)
    depthmaps           0.96: per-image depth / range / normal / label maps cast from the
                        station's mesh (rover_photogrammetry.ibr.raycast)
    ods                 0.96: the stereoscopic panorama of the station - two equirect eye images
                        (rover_photogrammetry.ibr.ods)
    fusion-compare      1.0 (experimental): fusion and meshing variants of a station's block cloud
                        (filtered depth maps, two-pass fusion, Delaunay), made apart from the
                        station products and scored against the block's tie points
                        (rover_photogrammetry.sfm.fusion_compare)
    dense               the COLMAP dense reconstruction of a finished block - the workspace
                        <project>/dense (images undistorted from the native-pixel model, the rover
                        masks for the fusion), patch-match stereo, fusion, a mesh;
                        dense_reconstruct.bat next to open_in_colmap.bat does the same with the
                        COLMAP executable
    metashape           a finished block as an Agisoft Metashape project - cameras (calibration
                        and poses fixed), COLMAP's tie points and the masks, the photos linked
                        from images/: writes <project>/metashape/ (job, Bundler tie points, the
                        build script, make_metashape_project.bat); Metashape Professional builds
                        <block>.psx from it
    nerfstudio          a finished block for Nerfstudio (splatfacto): every frame undistorted
                        through COLMAP's model into one pinhole size, the masks likewise,
                        transforms.json and the tie points as sparse_pc.ply, in
                        <project>/nerfstudio
    doctor              what is set, what is missing: environment variables, dependencies, models,
                        waypoints
    version             the RPP version

options:
  -h, --help            show this help message and exit
  -v, --verbose         debug messages
  -q, --quiet           warnings only
  --log FILE            also write the log to this file
  --version             show program's version number and exit
```
<!-- /help -->

## rpp doctor

What is installed and set, and what is missing. The last line names the next step.

<!-- help doctor -->
```text
usage: rpp doctor [-h]

options:
  -h, --help  show this help message and exit
```
<!-- /help -->

## rpp example

<!-- help example -->
```text
usage: rpp example [-h] [--dest DIR] [--source {pds,release}] [--force] [--pds DIR] [--zcam DIR]
                   [--out DIR]
                   {fetch,build}

positional arguments:
  {fetch,build}         fetch: download it (from the PDS; the release zip if that fails); build:
                        zip it from a local PDS archive (for the release)

options:
  -h, --help            show this help message and exit
  --dest DIR            fetch: where to put it (default ~/rpp_example)
  --source {pds,release}
                        fetch: 0.99.5 - the PDS Imaging Node (default) or the GitHub release zip
  --force               fetch: download again
  --pds DIR             build: the PDS archive (default RPP_PDS)
  --zcam DIR            build: the Mastcam-Z folder (default <PDS>/../zcam)
  --out DIR             build: where to write the zip
```
<!-- /help -->

## rpp pds

Mars 2020 products from the PDS Imaging Node into `RPP_PDS`. The server it reads holds sols up to about 650: see
[Quick start](quickstart.md#2-fetch-the-example-data).

<!-- help pds -->
```text
usage: rpp pds [-h] --sols SOLS [SOLS ...]
               [--cameras {fcam,ncam,rcam,zcam} [{fcam,ncam,rcam,zcam} ...]] [--match MATCH]
               [--product PRODUCT] [--dest DEST] [--list]
               {fetch}

positional arguments:
  {fetch}

options:
  -h, --help            show this help message and exit
  --sols SOLS [SOLS ...]
                        FIRST LAST, or a list of sols
  --cameras {fcam,ncam,rcam,zcam} [{fcam,ncam,rcam,zcam} ...]
                        ncam (default), fcam, rcam, zcam
  --match MATCH         only names containing this (e.g. NCAM03 or ZCAM03381)
  --product PRODUCT     the product type in the name (default RAD)
  --dest DEST           the archive root (default RPP_PDS)
  --list                what the PDS has; nothing downloaded
```
<!-- /help -->

## rpp sites

<!-- help sites -->
```text
usage: rpp sites [-h] [--sites-file FILE] [--root DIR] [--zcam] [{list,check,folder}] [site]

positional arguments:
  {list,check,folder}
  site                 folder: the site name

options:
  -h, --help           show this help message and exit
  --sites-file FILE
  --root DIR           folder: the scapes root (default: RPP_SCAPES)
  --zcam               folder: the Navcam + Mastcam-Z block
```
<!-- /help -->

## rpp process

<!-- help process -->
```text
usage: rpp process [-h] [--set NAME=VALUE] [--settings FILE] [--sites-file FILE] [--root DIR]
                   [--pds DIR] [--zcam] [--hazcam {front,rear,both,none}] [--force] [--no-echo]
                   [--dry-run]
                   SITE|WORK

positional arguments:
  SITE|WORK             a site of the site definitions, or its WORK folder

options:
  -h, --help            show this help message and exit
  --set NAME=VALUE      a pipeline setting (rover_photogrammetry.pipeline.Settings field), VALUE
                        as JSON or Python; repeatable
  --settings FILE       a JSON file of settings {NAME: value}
  --sites-file FILE     site definitions (default rover_photogrammetry/data/sites.json)
  --root DIR            the scapes root (default: RPP_SCAPES)
  --pds DIR             the PDS archive (default: RPP_PDS)
  --zcam                the Navcam + Mastcam-Z block of the site (..._zcam)
  --hazcam {front,rear,both,none}
                        the Hazcam frames of the block's stations: front, rear, both (the default
                        since 0.93.1) or none
  --force               start even if the status file says a run is alive
  --no-echo             log to the file only
  --dry-run             select only: list what would be processed
```
<!-- /help -->

## rpp align

<!-- help align -->
```text
usage: rpp align [-h] [--variant VARIANT] [--set NAME=VALUE] [--settings FILE] [--sites-file FILE]
                 [--hazcam {front,rear,both,none}] [--force] [--no-echo] [--gui]
                 [--stop-after STEP] [--status]
                 WORK

positional arguments:
  WORK                  the WORK folder (the one holding processed/)

options:
  -h, --help            show this help message and exit
  --variant VARIANT     results in <WORK>/colmap_<variant> instead of colmap/
  --set NAME=VALUE      a pipeline setting (rover_photogrammetry.pipeline.Settings field), VALUE
                        as JSON or Python; repeatable
  --settings FILE       a JSON file of settings {NAME: value}
  --sites-file FILE     site definitions (default rover_photogrammetry/data/sites.json)
  --hazcam {front,rear,both,none}
                        the Hazcam frames of the block's stations: front, rear, both (the default
                        since 0.93.1) or none
  --force               start even if the status file says a run is alive
  --no-echo             log to the file only
  --gui                 write the COLMAP GUI files (colmap_gui.ini, open_in_colmap.bat)
  --stop-after STEP     stop after this step: manifest, project, features, database, match,
                        reconstruct, health
  --status              print the folder's run status and exit
```
<!-- /help -->

## rpp run

<!-- help run -->
```text
usage: rpp run [-h] [--variant VARIANT] [--set NAME=VALUE] [--settings FILE] [--sites-file FILE]
               [--root DIR] [--pds DIR] [--zcam] [--hazcam {front,rear,both,none}] [--force]
               [--no-echo] [--gui] [--stop-after STEP] [--metashape] [--nerfstudio]
               SITE|WORK

positional arguments:
  SITE|WORK             a site of the site definitions, or its WORK folder

options:
  -h, --help            show this help message and exit
  --variant VARIANT     results in <WORK>/colmap_<variant> instead of colmap/
  --set NAME=VALUE      a pipeline setting (rover_photogrammetry.pipeline.Settings field), VALUE
                        as JSON or Python; repeatable
  --settings FILE       a JSON file of settings {NAME: value}
  --sites-file FILE     site definitions (default rover_photogrammetry/data/sites.json)
  --root DIR            the scapes root (default: RPP_SCAPES)
  --pds DIR             the PDS archive (default: RPP_PDS)
  --zcam                the Navcam + Mastcam-Z block of the site (..._zcam)
  --hazcam {front,rear,both,none}
                        the Hazcam frames of the block's stations: front, rear, both (the default
                        since 0.93.1) or none
  --force               start even if the status file says a run is alive
  --no-echo             log to the file only
  --gui                 write the COLMAP GUI files
  --stop-after STEP     stop the alignment after this step
  --metashape           then the Metashape job (rpp metashape)
  --nerfstudio          then the Nerfstudio export (rpp nerfstudio)
```
<!-- /help -->

## rpp cmods

<!-- help cmods -->
```text
usage: rpp cmods [-h] [--note NOTE] [--dry-run] [{list,promote,init,ship,status}] [paths ...]

positional arguments:
  {list,promote,init,ship,status}
  paths                 promote: folders or files with the new models; init: the folder to seed
                        (outside git, e.g. D:\scapes\cmods; RPP_CMODS)

options:
  -h, --help            show this help message and exit
  --note NOTE           promote: why these are the better models (goes into CHANGES.md)
  --dry-run             promote: check and show, copy nothing
```
<!-- /help -->

## rpp cmod

RPP's camera model for one product as a CAHVOR(E) text file; see
[Just want a camera model?](camera-model.md).

<!-- help cmod -->
```text
usage: rpp cmod [-h] [--out OUT] [--kind {CAHVOR,CAHVORE,cahvor,cahvore}] [--cmods CMODS]
                [--pose {rpp,label}] [--json]
                {build} products [products ...]

positional arguments:
  {build}
  products              PDS products (.IMG) or labels of Navcam, Hazcam or Mastcam-Z frames

options:
  -h, --help            show this help message and exit
  --out OUT             folder for the .cahvor files (default: beside each product)
  --kind {CAHVOR,CAHVORE,cahvor,cahvore}
                        the model type written (default: the type of the label's own model -
                        CAHVOR for Mastcam-Z, CAHVORE for the Navcams and Hazcams)
  --cmods CMODS         a camera-model folder (default: the models in use, rpp cmods status)
  --pose {rpp,label}    rpp (default): RPP's own pose - the mast chain at the label's resolver
                        angles, the rigs and the mounts; label: the label's position and pointing
                        with RPP's lens model
  --json                also write <product>.cahvor.json: inputs, residuals, provenance
```
<!-- /help -->

## rpp mask

<!-- help mask -->
```text
usage: rpp mask [-h] [--name NAME] [--force] [--sfm T] [--tight T]
                [--min-island-frac MIN_ISLAND_FRAC]
                [{list,fetch,install,levels}] [arg]

positional arguments:
  {list,fetch,install,levels}
  arg                   fetch: the model name; install: a .pt/.safetensors file; levels (0.99.9):
                        a COLMAP project folder (with masks_prob/)

options:
  -h, --help            show this help message and exit
  --name NAME           install: the registry name
  --force               fetch: download again
  --sfm T               levels: masks/ (the feature extraction) at P(terrain) >= T (a margin; the
                        next model's card: 0.9)
  --tight T             levels: masks_tight/ (dense fusion, mesh, panoramas) at P(terrain) >= T
                        (the card: 0.5)
  --min-island-frac MIN_ISLAND_FRAC
                        levels: islands under this share of the frame removed (default: the
                        project's record, else 0)
```
<!-- /help -->

## rpp waypoints

<!-- help waypoints -->
```text
usage: rpp waypoints [-h] [--refresh] [--mission {m2020,msl}] [--path PATH]

options:
  -h, --help            show this help message and exit
  --refresh             download the current table now (every sync should)
  --mission {m2020,msl}
                        m2020 (default) or msl (Curiosity)
  --path PATH           the table file to use / download into (default: the cache)
```
<!-- /help -->

## rpp gui

Writes `open_in_colmap.bat`, `open_in_metashape.bat` (0.98.18; it replaces `open_in_colmap_fullres.bat`, which it deletes), `colmap_gui.ini` and (0.95.0) `dense_reconstruct.bat`
into finished projects.

<!-- help gui -->
```text
usage: rpp gui [-h] [--root DIR] [--variant VARIANT] [works ...]

positional arguments:
  works              WORK folders (default: every WORK folder under --root with a model)

options:
  -h, --help         show this help message and exit
  --root DIR         the scapes root (default: RPP_SCAPES)
  --variant VARIANT  the project colmap_<variant> instead of colmap
```
<!-- /help -->

## rpp metashape

A finished block as an Agisoft Metashape project - cameras, tie points and masks,
the photos linked from the COLMAP project's `images\`.

<!-- help metashape -->
```text
usage: rpp metashape [-h] [--variant VARIANT] [--model MODEL] [--out OUT]
                     [--max-points MAX_POINTS] [--metashape METASHAPE] [--run] [--open]
                     work

positional arguments:
  work                  the block's WORK folder (its colmap/ project) or the project folder itself

options:
  -h, --help            show this help message and exit
  --variant VARIANT     the project colmap_<variant> (default colmap)
  --model MODEL         a native-pixel COLMAP model (default <project>/gui_native/sparse, written
                        from the block's model if missing)
  --out OUT             the folder (default <project>/metashape)
  --max-points MAX_POINTS
                        at most this many tie points (a random subset; default all)
  --metashape METASHAPE
                        metashape.exe (default RPP_METASHAPE, else the standard Metashape Pro
                        install)
  --run                 build the project now (runs make_metashape_project.bat)
  --open                convert and build when missing or older than the model, then open the .psx
                        in Metashape (what open_in_metashape.bat runs)
```
<!-- /help -->

Writes `<project>\metashape\`: `metashape_job.json`, the tie points as Bundler v0.3 (`<block>.bundler.out` and
`<block>.bundler_images.txt`), `build_metashape_project.py` and `make_metashape_project.bat`. Double-click the batch
file (or `--run`): Metashape Professional (`RPP_METASHAPE`, else the standard install) builds `<block>.psx` there
and leaves it open (`set RPP_METASHAPE_HEADLESS=1`: without the window). Nothing is aligned or optimized: the
sensors (one per COLMAP camera of `gui_native\sparse`) have their calibration fixed and every camera its COLMAP
pose. The chunk's coordinate system is local and metric - RPP's world frame of the block (x east, y north, z up;
the chunk transform adds the block offset). `metashape_check.json` reports COLMAP's observations and the imported
tie points reprojected by Metashape (they should match COLMAP's residuals, about 0.15 px median).

`--open` (0.98.18) is what `open_in_metashape.bat` in every project folder runs: the job is written when it is missing
or older than the block's model, the project built without a window when the `.psx` is missing or older than the
job, and Metashape opened on the `.psx`. `RPP_PYTHON` and `RPP_METASHAPE` override the Python and Metashape the
batch file names.

| COLMAP | Metashape |
|---|---|
| THIN_PRISM_FISHEYE (Navcam, Hazcam) | Fisheye |
| FULL_OPENCV (Mastcam-Z) | Frame |
| fx, fy | f = fy, b1 = fx - fy |
| cx, cy (from the top-left corner) | cx - w/2, cy - h/2 (from the frame center) |
| k1, k2, k3, k4 | K1, K2, K3, K4 |
| p1, p2 | P2, P1 (swapped: Metashape's P1 goes with x) |
| sx1, sy1; k4-k6 of FULL_OPENCV | no place in Metashape: zero in every RPP model (else fitted and reported) |

## rpp nerfstudio

A finished block for Nerfstudio's splatfacto - every frame in one pinhole size.

<!-- help nerfstudio -->
```text
usage: rpp nerfstudio [-h] [--variant VARIANT] [--model MODEL] [--out OUT] [--size SIZE]
                      [--zcam-clip ZCAM_CLIP] [--families FAMILIES] [--jpg] [--threads THREADS]
                      [--overwrite]
                      work

positional arguments:
  work                  the block's WORK folder (its colmap/ project) or the project folder itself

options:
  -h, --help            show this help message and exit
  --variant VARIANT     the project colmap_<variant> (default colmap)
  --model MODEL         a native-pixel COLMAP model (default <project>/gui_native/sparse)
  --out OUT             the folder (default <project>/nerfstudio)
  --size SIZE           the frame size WxH (default 2048x1536)
  --zcam-clip ZCAM_CLIP
                        Mastcam-Z columns left out: left,right (default 22,16)
  --families FAMILIES   only these camera families, e.g. N or N,F,R,Z (default all)
  --jpg                 JPEG images (quality 95) instead of PNG
  --threads THREADS
  --overwrite           write every frame again (default: keep those there)
```
<!-- /help -->

Writes `<project>\nerfstudio\`: `images\` and `masks\` (2048 x 1536 by default), `transforms.json` and
`sparse_pc.ply` (the tie points, splatfacto's start). Each frame is resampled through COLMAP's exact camera model
(`gui_native\sparse`) into a pinhole frame with its own focal length and principal point (per frame in
`transforms.json`): Navcam and Hazcam keep their center resolution scaled by 2048 / width (about 82 deg of a Navcam,
100 deg of a Hazcam; the fisheye edges beyond are left out); Mastcam-Z frames lose their first 22 and last 16
columns (`--zcam-clip`) and are scaled by 1536 / 1200. The masks are resampled the same way and are 0 wherever the
frame has no source pixel. `transform_matrix` is camera to world with OpenGL camera axes, in RPP's world frame
(x east, y north, z up, meters; the block offset in `rpp`).

```text
ns-train splatfacto --data <project>\nerfstudio nerfstudio-data
```

`rpp run SITE --metashape --nerfstudio` aligns a site's block and writes both exports.

## rpp dense

The COLMAP dense reconstruction of a finished block, preloaded from the alignment.

<!-- help dense -->
```text
usage: rpp dense [-h] [--variant VARIANT] [--prepare] [--stereo] [--fusion] [--mesh]
                 [--max-image-size MAX_IMAGE_SIZE] [--python PYTHON] [--overwrite] [--no-bat]
                 [--maps [{png,jpg}]] [--maps-kind {geometric,photometric}]
                 [--max-depth MAX_DEPTH] [--station STATION] [--cameras CAMERAS]
                 [--zooms MM [MM ...]] [--sequence SEQUENCE [SEQUENCE ...]] [--nearby-m M]
                 [--whole-block] [--block-cameras FAMILIES] [--block-images NAME [NAME ...]]
                 [--block-name BLOCK_NAME] [--scale SCALE] [--images IMAGES [IMAGES ...]]
                 [--add-images NAME [NAME ...]] [--min-angle MIN_ANGLE] [--full-fov]
                 [--sources SOURCES] [--window-step WINDOW_STEP] [--two-pass-fusion] [--restereo]
                 [--keep-rover] [--min-views MIN_VIEWS]
                 work

positional arguments:
  work                  the block's WORK folder (its colmap/ project) or the project folder itself

options:
  -h, --help            show this help message and exit
  --variant VARIANT     the project colmap_<variant> (default colmap)
  --prepare             only the workspace (undistorted images, masks, the configs)
  --stereo              patch-match stereo (a CUDA pycolmap: --python or GPU_PYTHON)
  --fusion              the fusion into dense/fused.ply (the masks applied)
  --mesh                a Poisson mesh of the fused cloud
  --max-image-size MAX_IMAGE_SIZE
                        the long side of the working images (default 2000)
  --python PYTHON       the Python with the CUDA pycolmap for the stereo (default GPU_PYTHON, else
                        the alignment's GPU python: RPP_GPU_PYTHON, RPP_GPU_PY, gpu_python.txt,
                        the rpp_gpu conda env; without one the stereo runs here if this pycolmap
                        has CUDA)
  --overwrite           undistort again even if the workspace is there
  --no-bat              do not (re)write dense_reconstruct.bat (0.95.1: the batch file calls
                        --prepare itself)
  --maps [{png,jpg}]    the depth and normal maps of dense/stereo as images in
                        dense/stereo/maps_png (png or jpg)
  --maps-kind {geometric,photometric}
                        --maps: the geometric maps (after the consistency check, default) or the
                        photometric ones
  --max-depth MAX_DEPTH
                        --maps: depth beyond this (m) is left out (default 100)
  --station STATION     only the frames of this station (S026D0630, 26_630, sol:461): a sub-model
                        of them, its own workspace <project>/dense_<station>[_<sequence>]
  --cameras CAMERAS     --station: the camera families (default N; NZ: Navcam and Mastcam-Z - the
                        workspace then dense_<station>_NZ[<zooms>])
  --zooms MM [MM ...]   1.0.1, with Z in --cameras: only the Mastcam-Z frames of these zooms (e.g.
                        34)
  --sequence SEQUENCE [SEQUENCE ...]
                        --station: only these sequences (NCAM03461 ...)
  --nearby-m M          0.97.0, with --station: also the frames of the block's other stations
                        within M meters (they see the ground under this station's rover); its own
                        workspace dense_<station>..._near<M>
  --whole-block         the terrain from the whole alignment - every frame of the block of the
                        --cameras families (all stations, all sizes) in the workspace
                        dense_block_<cameras>, which the block's stations share; with --station,
                        that station's own frames (--scale, --sequence, --images) are recorded in
                        dense_<station>_block/mppp_dense.json for the panorama
  --block-cameras FAMILIES
                        with --whole-block, the block's cloud from the frames of these camera
                        families (NFR: Navcam, front and rear Hazcam - every engineering camera,
                        every size; default: --cameras); the workspace is dense_block_<families>;
                        --cameras still chooses the station's own frames
  --block-images NAME [NAME ...]
                        with --whole-block, the block's cloud from these frames only (a terrain
                        set of the single-sites config), in the workspace dense_block_<--block-
                        name>; a name with * ? [ is a pattern over the block's frames of the
                        --block-cameras families (???_0052_*: sol 52)
  --block-name BLOCK_NAME
                        the name of the --block-images set (its workspace)
  --scale SCALE         --station: only frames at this downsample (0.5: half-res)
  --images IMAGES [IMAGES ...]
                        only these image names (instead of --station)
  --add-images NAME [NAME ...]
                        these frames of the block as well, whatever --station / --scale / --images
                        select (context frames from another place or sol: they add to the terrain)
  --min-angle MIN_ANGLE
                        the patch-match triangulation angle (deg) a pixel needs; default 0.4 with
                        --station / --images (Navcam 0.424 m baseline: 61 m), COLMAP's 3 (8 m) for
                        a whole block
  --full-fov            undistort to the whole field of view (the fisheye's corners kept: 10 % of
                        a Navcam frame, 11 % of the rover's pixels at Van Zyl), the working size
                        scaled so the center keeps its resolution (~1.8x the stereo time); the
                        default crops to the rectangle of valid pixels
  --sources SOURCES     1.0: source images per image for new depth maps (default 12 for a station
                        or block; 0: COLMAP's 20)
  --window-step WINDOW_STEP
                        1.0: patch-match window step for new maps (default 2 for a station or
                        block; 1: every pixel of the window)
  --two-pass-fusion     1.0 (experimental, off by default until rpp fusion-compare shows it is not
                        worse): a strict second fusion merged with the loose one
  --restereo            delete the workspace's patch-match maps before --stereo (they are deleted
                        anyway when they were made with other options; COLMAP skips every image
                        whose maps exist)
  --keep-rover          the fusion without the rover masks, into fused_rover.ply (the rover body
                        and deck kept, for rpp mesh / depthmaps / ods --rover); the stereo is the
                        same (it takes no masks), so --fusion --keep-rover alone after a run is
                        enough
  --min-views MIN_VIEWS
                        the images a fused point needs (fusion min_num_pixels; patch-match then
                        wants max(1, N-1) consistent sources); default 2 with --station /
                        --images, COLMAP's 5 for a whole block
```
<!-- /help -->

`--prepare` (the default with no step given) writes the workspace `<project>/dense/`: the images undistorted to
pinhole cameras from the **native-pixel** model `gui_native/sparse` (the image files are at their native
resolution; the full-resolution model's cameras would not fit them), the pinhole model `dense/sparse/`, COLMAP's
`stereo/patch-match.cfg` and `fusion.cfg`, and `dense/masks/` - the rover masks undistorted the same way, binary
again, for the fusion (`StereoFusion.mask_path`: a pixel at 0 is never fused; the patch-match stereo itself takes
no masks). `--max-image-size` (default 2000 px on the long side) sets the working resolution. `--stereo` runs the
patch-match stereo (a CUDA pycolmap: `--python` or `GPU_PYTHON`, the environment the matcher uses), `--fusion`
the fusion into `dense/fused.ply` with the masks, `--mesh` a Poisson mesh.

**A station or a sequence only** (0.96.0): `--station S026D0630` (or `26_630`, `sol:461`) with `--cameras N`,
`--sequence NCAM03461 ...` and `--scale 0.5` (the half-resolution frames), or `--images NAME ...`, works on those
frames alone: a sub-model of them (the other frames deregistered, their observations dropped) is undistorted into
its own workspace `<project>/dense_<station>[_<sequence>]`, so the patch-match stereo and the fusion see nothing
else, and `rpp mesh --station` takes that workspace's `fused.ply` first. For example the sol-461 half-resolution
Navcam frames of Rockytop: `rpp dense <WORK> --station 26_630 --scale 0.5 --prepare --stereo --fusion`.
A station run loosens COLMAP's patch-match and fusion filters (10 Nov 2026): a pixel needs a 0.4 deg triangulation
angle instead of 3 deg (with Navcam's 0.424 m baseline, 61 m instead of 8 m) and one consistent source view instead
of two, and a fused point 2 images instead of 5 - the far terrain of one station is seen by one stereo pair only.
`--min-angle DEG` and `--min-views N` change them; a whole-block run keeps COLMAP's defaults.
The options of the patch-match maps are recorded in `stereo/mppp_stereo.json`: maps made with other options are
deleted before `--stereo` (COLMAP skips every image whose maps exist), `--restereo` deletes them in any case.
`--keep-rover` fuses the same depth maps without the rover masks into `fused_rover.ply` (for `rpp mesh / depthmaps /
ods`, which show the rover body and deck by default since 0.96.1 - products in `ods/<station>_rover/`;
`--mask-rover` for the rover-masked products in `ods/<station>/`); after a run, `--fusion --keep-rover` alone is
enough.

`dense_reconstruct.bat`, written next to `open_in_colmap.bat`, does the same with the COLMAP executable (a CUDA
build is looked for first): double-click runs undistortion (without the masks: `rpp dense --prepare` for those),
stereo and fusion; `set RPP_DENSE_STEP=prepare|stereo|fusion|mesh` runs one step, `RPP_DENSE_MAX_SIZE` the
resolution, `RPP_DENSE_MESH=1` adds the mesh. The GUI's Reconstruction > Dense reconstruction dialog takes the same
`dense\` folder as its workspace, with the undistortion already done.

## rpp mesh, rpp depthmaps, rpp ods

The products of one **station** (a site and drive of the rover) of a finished block, under `<project>/ods/<station>/`
(`rover_photogrammetry.ibr`; the `[stations]` extra: open3d).

<!-- help mesh -->
```text
usage: rpp mesh [-h] --station STATION [--points POINTS] [--allow-no-points] [--colmap COLMAP]
                [--dense-dir DENSE_DIR] [--mesh-radius MESH_RADIUS] [--keep-under-rover M]
                [--terrain-from DIR] [--plane-radius PLANE_RADIUS] [--horizontal-plane]
                [--no-tie-points] [--far-radius FAR_RADIUS] [--target-triangles TARGET_TRIANGLES]
                [--poisson-depth POISSON_DEPTH] [--cameras CAMERAS] [--no-preview] [--out OUT]
                [--pivot-height {zcam,fit}] [--rover] [--mask-rover] [--keep-floating]
                [--no-rover-model]
                [--rover-model-parts {body,arm,arm_base,suspension,wheels,antenna} [{body,arm,arm_base,suspension,wheels,antenna} ...]]
                [--rover-cloud] [--no-fill] [--no-deck-floor]
                work

positional arguments:
  work

options:
  -h, --help            show this help message and exit
  --station STATION     S003D1234 / Sol0052_S003D1234 / 3_1234 / sol:91
  --points POINTS       the fused dense cloud (default <project>/dense*/fused.ply, the newest)
  --allow-no-points     1.1.1: build on the fitted ground plane alone when the cloud is empty or
                        missing (default: stop with exit 2)
  --colmap COLMAP       the COLMAP executable: Delaunay over --dense-dir instead of Poisson
  --dense-dir DENSE_DIR
                        the dense workspace of the Delaunay mesher (default: --points' folder)
  --mesh-radius MESH_RADIUS
                        the mesh to this horizontal distance from the mast axis (m; default 75)
  --keep-under-rover M  0.97.0: under the rover's footprint keep the terrain within M meters of
                        the ground's height around it (for a cloud that holds nearby stations'
                        frames, rpp dense --nearby-m; default: all of it is replaced by the
                        interpolated ground)
  --terrain-from DIR    0.97.0: the folder of this station's other variant (rover shown / masked)
                        - its terrain mesh is used as it is, with or without the rover model (no
                        second surface run)
  --plane-radius PLANE_RADIUS
                        the ground plane beyond the mesh, to this horizontal distance (m; default
                        200); the sky sphere beyond (rpp ods --sky-radius)
  --horizontal-plane    a horizontal ground plane at the median height (default: fitted to the
                        terrain's regional slope, up to 20 deg)
  --no-tie-points       fit the plane to the fused points only (default: and the block's tie
                        points to 100 m, which reach farther)
  --far-radius FAR_RADIUS
                        a finite far sphere at this radius instead of the sky at infinity (the
                        0.96.0 prototype)
  --target-triangles TARGET_TRIANGLES
                        decimate to at most this many (default 6 M)
  --poisson-depth POISSON_DEPTH
  --cameras CAMERAS     the station's frames for the pivot (default N)
  --no-preview
  --out OUT             0.96: the folder for this station's products (default
                        <project>/ods/<station>[_rover]), e.g.
                        D:\rover_blocks\single_sites\Sol0052; use the same --out for mesh,
                        depthmaps and ods
  --pivot-height {zcam,fit}
                        0.97.0: the pivot's height on the azimuth axis - zcam (default: the
                        Mastcam-Z centers' height with the head level, whatever cameras are
                        rendered, so Navcam and Mastcam-Z products share one viewpoint) or fit
                        (the frames' own fit, as before); use the same for mesh, depthmaps and ods
  --rover               the rover body and deck shown - the default since 0.96.1 (kept for old
                        command lines)
  --mask-rover          the rover masked out: the rover-masked cloud and the rover masks, products
                        in ods/<station>/ (default since 0.96.1, Christian 10 Nov: the rover and
                        its deck shown - the cloud fused without the masks, rpp dense --fusion
                        --keep-rover - products in ods/<station>_rover/)
  --keep-floating       keep surface floating above the terrain (default, 0.96.1: removed -
                        anything above the cameras, and beyond 3 m of the mast axis anything less
                        than 1 m below them; heights above the ground plane)
  --no-rover-model      rover shown: no Perseverance model in the mesh (default, 0.96.1: NASA's
                        model, the arm stowed, placed by the rover pose - the fused points within
                        4 cm of it dropped; rover_photogrammetry.ibr.rover_model)
  --rover-model-parts {body,arm,arm_base,suspension,wheels,antenna} [{body,arm,arm_base,suspension,wheels,antenna} ...]
                        only these parts of the model (default all; e.g. without suspension wheels
                        on rough ground)
  --rover-cloud         --rover the 0.96 way: the mesh from the cloud fused with the rover in it
                        (fused_rover.ply), with the deck floor (default since 0.97.0: the terrain
                        of the rover-masked cloud, then the Perseverance model on it)
  --no-fill             0.97.0: leave the terrain's holes to the ground plane (default: the
                        terrain interpolated under the rover and over every hole out to --mesh-
                        radius)
  --no-deck-floor       --rover: no floor at the rover deck (default: nothing below the deck top
                        inside its footprint, RMECH x -1.10..+0.95 m, y +-0.60 m, placed by the
                        frames' label CAHVORE poses; the floor added to the mesh; rover_deck.json)
```
<!-- /help -->

<!-- help depthmaps -->
```text
usage: rpp depthmaps [-h] --station STATION [--cameras CAMERAS] [--scale SCALE]
                     [--zcam-scale ZCAM_SCALE] [--images [IMAGES ...]] [--sols SOLS [SOLS ...]]
                     [--photometry] [--add-cameras LETTERS] [--no-shadow] [--colmap-bins]
                     [--no-preview] [--no-validate] [--out OUT] [--pivot-height {zcam,fit}]
                     [--rover] [--mask-rover]
                     work

positional arguments:
  work

options:
  -h, --help            show this help message and exit
  --station STATION
  --cameras CAMERAS     camera family letters, e.g. N or NZ
  --scale SCALE         Navcam maps at this fraction of the frame's own size (default 1: its own
                        pixel grid; 0.5 before 10 Nov)
  --zcam-scale ZCAM_SCALE
  --images [IMAGES ...]
                        only these image names (default: the frames of the station's dense
                        workspace, else all its frames)
  --sols SOLS [SOLS ...]
                        only the frames of these sols
  --photometry          then the photometric cube (incidence, emission, phase, shadow)
  --add-cameras LETTERS
                        0.97.8: also the station's frames of these camera families taken on the
                        same sols (F: the front Hazcam pair, R: the rear pair) - their maps and
                        photometric pictures beside the others
  --no-shadow
  --colmap-bins         0.97.13: also write photometry_maps/<image>.{incidence,emission,phase}.bin
                        (COLMAP's dense-map format, 79 MB each for a full Navcam frame; off by
                        default - the same values are in photometry/*.npz)
  --no-preview
  --no-validate
  --out OUT             0.96: the folder for this station's products (default
                        <project>/ods/<station>[_rover]), e.g.
                        D:\rover_blocks\single_sites\Sol0052; use the same --out for mesh,
                        depthmaps and ods
  --pivot-height {zcam,fit}
                        0.97.0: the pivot's height on the azimuth axis - zcam (default: the
                        Mastcam-Z centers' height with the head level, whatever cameras are
                        rendered, so Navcam and Mastcam-Z products share one viewpoint) or fit
                        (the frames' own fit, as before); use the same for mesh, depthmaps and ods
  --rover               the rover body and deck shown - the default since 0.96.1 (kept for old
                        command lines)
  --mask-rover          the rover masked out: the rover-masked cloud and the rover masks, products
                        in ods/<station>/ (default since 0.96.1, Christian 10 Nov: the rover and
                        its deck shown - the cloud fused without the masks, rpp dense --fusion
                        --keep-rover - products in ods/<station>_rover/)
```
<!-- /help -->

<!-- help ods -->
```text
usage: rpp ods [-h] --station STATION [--width WIDTH] [--ipd IPD] [--sky-radius M]
               [--pole-merge START END] [--pole-merge-down START END]
               [--context-images NAME [NAME ...]] [--no-geometry] [--no-far-field]
               [--cameras CAMERAS] [--rover-zcam] [--rover-part-from DIR] [--fill-cameras LETTERS]
               [--site-name SITE_NAME] [--no-nadir-mark] [--nadir-mark-deg NADIR_MARK_DEG]
               [--scale SCALE] [--zcam-scale ZCAM_SCALE] [--images [IMAGES ...]]
               [--sols SOLS [SOLS ...]] [--exclude EXCLUDE [EXCLUDE ...]] [--bits {8,16}]
               [--pds PDS] [--tone {pipeline,auto,soft,clip}] [--exposure16 EXPOSURE16]
               [--keep-mast] [--no-ground-fill] [--prefix PREFIX]
               [--rows-per-chunk ROWS_PER_CHUNK] [--station-mesh] [--station-mesh-only]
               [--workers N] [--eyes {left,right,center,centre} [{left,right,center,centre} ...]]
               [--no-gains] [--stack-top {left,right}] [--keep-head-hardware] [--no-sky-fill]
               [--azimuth0 AZIMUTH0] [--north-center] [--tone-levels FILE] [--no-depth] [--retone]
               [--stack-only] [--out OUT] [--pivot-height {zcam,fit}] [--rover] [--mask-rover]
               work

positional arguments:
  work

options:
  -h, --help            show this help message and exit
  --station STATION
  --width WIDTH         per eye (0.99.40 default: from the station's own frames - 16384 for full-
                        resolution Navcam and Mastcam-Z, 8192 for binned Navcam:
                        rover_photogrammetry.ibr.ods.auto_width; 16384 from 0.98.30, 8192 from
                        0.97.10 to 0.98.29; publishing reduces the JPEGs to 8192)
  --ipd IPD             eye separation in meters
  --sky-radius M        0.97.0: the sky on a sphere of this radius about the mast axis and the
                        ground plane out to it (default 300; beyond it the far field: --no-far-
                        field)
  --pole-merge START END
                        0.97.0: above the horizon, the elevation (deg) where the eye separation
                        starts to fall and where it is zero (default 0 90 since 0.97.13: the
                        cosine of the elevation; 30 80 before); 90 90: none
  --pole-merge-down START END
                        0.97.1: the same below the horizon (default 0 90 since 0.97.13; 60 88 from
                        0.97.5); 90 90: none
  --context-images NAME [NAME ...]
                        0.97.15: frames of the block from another place or sol, for context: fill-
                        only sources, their rover mask always applied (also with --rover), never
                        on the rover model
  --no-geometry         0.97.20: without the range and normal panoramas of the model
                        (<prefix>_range_log_360_3DTD.jpg, _range_linear_, _normal_)
  --no-far-field        0.97.13: the sky sphere alone beyond the ground plane (default: per
                        direction the sharpest of 100 m, the sky radius and infinity, blended)
  --cameras CAMERAS
  --rover-zcam          0.99.46: the Mastcam-Z frames color the rover too (a run with a dedicated
                        Mastcam-Z deck pan in stereo); default: the rover from the Navcam frames
                        alone
  --rover-part-from DIR
                        1.0.6: the full 3D model's rover part copied from this folder (the Navcam
                        run's with_rover of the same station), not made from this run's frames (a
                        Mastcam-Z version)
  --fill-cameras LETTERS
                        0.97.7: the station's frames of these camera families as fill-only sources
                        - they color what the panorama's own frames do not see (F: the front
                        Hazcam pair, for the terrain under the arm; R: the rear pair); those of
                        the same sols; default none
  --site-name SITE_NAME
                        0.97.7: the site's name in the mark at the nadir (e.g. Rockytop)
  --no-nadir-mark       0.97.7: no disc with the credits at the nadir (default: within 20 deg of
                        straight down, light blue, two rows of black text ahead of the rover -
                        Mars 2020 Perseverance Rover, the sol and site, made by C. Tate, the image
                        credit)
  --nadir-mark-deg NADIR_MARK_DEG
                        the disc's angular radius (default 20)
  --scale SCALE         the Navcam frames sampled at this fraction of their own size (default 1,
                        Christian 10 Nov: the half-resolution frames are 0.68 mrad a pixel, the 8K
                        panorama 0.77 - at 0.5 they were 1.36, coarser than the panorama)
  --zcam-scale ZCAM_SCALE
  --images [IMAGES ...]
                        only these image names (default: the frames of the station's dense
                        workspace, else all its frames)
  --sols SOLS [SOLS ...]
                        only the frames of these sols
  --exclude EXCLUDE [EXCLUDE ...]
                        leave these frames out (stems or names; a stereo pair goes together:
                        NLF_... also drops its NRF_ partner)
  --bits {8,16}         16 (0.96.1): the frames made again from their PDS products as 16-bit
                        linear images (<project>/images16/, rover_photogrammetry.ibr.linear16),
                        the panorama blended in them: <station>_ods_left_16.png, _right_16.png,
                        _360_3DTD_16.png (uint16 linear, for color work) next to the 8-bit ones;
                        saturated pixels neutral. Falls back to 8 bits where a product is not
                        found
  --pds PDS             --bits 16: the PDS archive (default RPP_PDS, else the one the block's
                        manifest names)
  --tone {pipeline,auto,soft,clip}
                        --bits 16: the 8-bit panorama from the 16-bit one - pipeline (default,
                        0.98.0: the scale of the block's 8-bit frames, value for value up to 235,
                        each channel rolled off above), auto (0.97: the exposure set on the ground
                        - its median to 100 of 255 - the same for both eyes, the highlights rolled
                        off and faded to white instead of clipped), soft (unchanged to 190, the
                        highlights rolled off) or clip (as the 8-bit pipeline: cut at 255)
  --exposure16 EXPOSURE16
                        --bits 16: the 16-bit files at this factor of the frames' own 16-bit scale
                        (default 1, 0.98.0: one scale to radiance at every station, recorded in
                        ods.json); auto (0.97.0): the largest gain between 0.5 and 4 that keeps
                        the 99.99 % point of the brightest channel at 95 % of the range - one gain
                        per station, kept in the levels file
  --keep-mast           rover shown: keep the mast and its wind-sensor booms in the frames
                        (default: masked - the rover model's mast projected into every frame)
  --no-ground-fill      leave black what no frame colored below the horizon (default: filled as
                        plain terrain from the terrain around it - under the rover, behind the
                        arm)
  --prefix PREFIX       the panoramas' file-name prefix (default the station, Sol0052_ /
                        Sol0052_rover_: Sol0052_ods_left.png ...; '' for the bare ods_left.png)
  --rows-per-chunk ROWS_PER_CHUNK
  --station-mesh        0.99.26: also this run's part of the station mesh
                        (rover_photogrammetry.ibr.station_mesh: the terrain within 10 m with the
                        rover masked, the rover with --rover);
                        rover_photogrammetry.ibr.station_mesh FOLDER puts them together
  --station-mesh-only   0.99.26: the station mesh's part alone, no panorama
  --workers N           0.99.25: render processes sharing the sources' memory (default:
                        RPP_IBR_WORKERS, else half the logical processors, at most 8; 1: one
                        process)
  --eyes {left,right,center,centre} [{left,right,center,centre} ...]
                        the eyes to render; center: the view from the pivot (0.99.2: center, or
                        the old spelling 'centre' - the file is <station>_ods_centre.png either
                        way, the name the products have had since 0.97.0)
  --no-gains            no gain compensation between the source frames
  --stack-top {left,right}
                        the eye on top in <station>_360_3DTD.png / .jpg (default left: the left
                        eye above the right; right before 10 Nov)
  --keep-head-hardware  --rover: keep the hardware fixed to the mast head (the wind-sensor booms;
                        default: masked, found as what the rover mask covers at the same pixels in
                        the frames of one eye and elevation)
  --no-sky-fill         leave the sky above the frames black (default: the seen sky carried up to
                        the zenith, the frames' tops blended away)
  --azimuth0 AZIMUTH0   the azimuth (deg, from north through east) at the left edge of the
                        panorama: 0 = north in the first column (default)
  --north-center        north in the middle of the panorama (--azimuth0 -180), for viewers that
                        face the image center
  --tone-levels FILE    0.97.0, --tone auto: the black point and the ground level of the 8-bit
                        view kept in FILE (json) - read when it is there, else found on this
                        panorama and written; give the rover-shown and the rover-masked run the
                        same FILE and their 16-to-8-bit scaling is identical
  --no-depth            0.97.0: no depth products for the center panorama (default, since 0.97.11
                        with or without --eyes center: <prefix>_ods_centre_depth.npz,
                        _depth_16.png, _depth_linear.jpg, _depth_log.jpg - the range from the
                        pivot along each pixel's ray)
  --retone              only make the 8-bit panoramas and the square again from the 16-bit ones in
                        the folder (--tone auto; no rendering)
  --stack-only          only stack the eye images already in the folder into 360_3DTD.png / .jpg
                        (no rendering)
  --out OUT             0.96: the folder for this station's products (default
                        <project>/ods/<station>[_rover]), e.g.
                        D:\rover_blocks\single_sites\Sol0052; use the same --out for mesh,
                        depthmaps and ods
  --pivot-height {zcam,fit}
                        0.97.0: the pivot's height on the azimuth axis - zcam (default: the
                        Mastcam-Z centers' height with the head level, whatever cameras are
                        rendered, so Navcam and Mastcam-Z products share one viewpoint) or fit
                        (the frames' own fit, as before); use the same for mesh, depthmaps and ods
  --rover               the rover body and deck shown - the default since 0.96.1 (kept for old
                        command lines)
  --mask-rover          the rover masked out: the rover-masked cloud and the rover masks, products
                        in ods/<station>/ (default since 0.96.1, Christian 10 Nov: the rover and
                        its deck shown - the cloud fused without the masks, rpp dense --fusion
                        --keep-rover - products in ods/<station>_rover/)
```
<!-- /help -->

`--station` is `S026D0392`, `26_392` or `sol:461`.  **`mesh`**: the station's frames by camera family, the mast
pivot fitted from their centers and rotations (`station.json`), then the surface over the fused cloud (the newest
`dense*/fused.ply`, or `--points`): Poisson (open3d), or COLMAP's Delaunay mesher through `--colmap` over
`--dense-dir`; then the cleanup of the 31 Oct plan — components under 1 %, rubber sheets (long thin triangles),
surface no fused point supports within τ(z) = max(5 cm, 2 % z, 3 σz), everything farther than `--mesh-radius`
(75 m since 0.97; 30 m before) from the mast axis (horizontal distance) — the decimation to `--target-triangles`, Taubin
smoothing. Beyond the mesh: **the ground plane** out to `--plane-radius` (200 m) from the axis, fitted to the fused
points and the block's tie points (seen by 3+ images) as the medians of 10 deg x range-ring bins and a Huber fit,
so it follows the regional slope (`--horizontal-plane` for a level one; a tilt over 20 deg or too few bins falls
back to it); it also fills the mesh's holes. Beyond the plane **the sky**, on a sphere of 300 m radius since 0.97.13 (200 m from 0.97.5)
(`rpp ods --sky-radius`; at infinity before). The mesh has priority over
the plane even where the plane is nearer, and only the mesh occludes. `mesh.ply`, `ground_plane.json` (the plane,
its tilt and its misfit per ring), `mesh_report.json` (the fused points per ring from the axis, the coverage by
range), `mesh_preview.png` (the plane outlined in the range panorama). `--far-radius R` gives the 0.96.0
prototype's finite sphere instead of the sky.
**`depthmaps`**: every frame of the station ray-cast through its own camera model into mesh, plane and sky at
`--scale` of the native size: `maps/<image>.npz` (depth, range, normal, label 0 none / 1 mesh / 2 sky,
no depth / 3 masked / 4 plane) and 16-bit previews (the plane darker), validated against the sparse points the frame
observes, on the mesh and on the plane separately (`maps_report.md`: how far the flat stand-in is from the terrain); `--photometry` adds the
photometric cube from the sun direction of the frame's row (`sun_enu` turned into the block frame): incidence,
emission, phase and the cast shadow — `photometry/` (npz), `photometry_maps/` (COLMAP `.bin` arrays; only with `--colmap-bins` since 0.97.13),
`photometry_jpg/`, `photometry_report.json`.  **`ods`**: the omni-directional stereo panorama — equirectangular,
`--width` × half, the eyes `--ipd` apart on the circle around the pivot — each eye's rays cast into the scene and
every hit colored from the source frame that sees it best (the smallest angle to the frame's axis, inside the
frame and its mask): `<station>_ods_left.png`, `<station>_ods_right.png`, `<station>_360_3DTD.png/.jpg`
(the left eye above the right; `--stack-top right`), `provenance.png` (which frame colored what), `ods.json` (the
coverage: colored, mesh, far, none); with the rover shown (the default since 0.96.1) they are
`<station>_rover_ods_...`, with `--mask-rover` `<station>_ods_...`; `--exclude STEM ...` leaves
frames out (both eyes of a pair).  **`mesh`** with the rover shown puts a floor at the rover deck: nothing below the deck top
inside its footprint (RMECH x -1.10..+0.95 m, y +-0.60 m, z 0 = the deck top; the rover placed by the frames' label
CAHVORE poses), the floor added to the mesh, `rover_deck.json`; `--no-deck-floor` to leave it out.  With the rover shown the mesh also takes NASA's Perseverance
model (simplified, the arm stowed; `rover_photogrammetry.ibr.rover_model`) at the station's rover pose, the fused points within 4 cm
of it dropped (`--no-rover-model`, `--rover-model-parts`).  **`ods --bits 16`** (0.96.1) blends the panorama from 16-bit linear frames made
again from the PDS products (`<project>/images16/`; `--pds` or `RPP_PDS`): `<station>_ods_left_16.png`,
`_right_16.png`, `_360_3DTD_16.png` (uint16 linear, for color work; what the 8-bit images clip at 255 is kept,
saturated pixels are neutral) next to the 8-bit ones, which get a soft highlight roll-off (`--tone clip` for the old
cut).  `mesh` also removes floating surface: anything above the cameras, and beyond
3 m of the mast axis anything less than 1 m below them, heights above the ground plane (`--keep-floating`).  

Since 0.98.0 the 16-bit files are on one scale at every station (`--exposure16 1`; `ods.json` `linear16.radiance` says
how a value turns back into radiance), the standard 8-bit panorama is the 16-bit one divided by 64 as in the block's
8-bit frames, with each channel rolled off above 235 (`--tone pipeline`; `auto`, `soft` and `clip` are the earlier
rules), and the enhanced views clip neither the shadows nor the highlights.

The current behavior in one place - the eye separation (64 mm x cos(elevation) since 0.97.13), the far field
(100 m, 300 m or infinity per direction), the sky filling and evening, the 16-bit product, the XMP metadata of the
`_360_3DTD` files, the file list and the web viewer - is on [Station products](station-products.md). The paragraph
above is the record of how the commands grew.

## rpp ods-placed

`rpp ods` for a station whose block dropped some of its Mastcam-Z views: each is placed with the camera held at the station. See
[Station products](station-products.md).

<!-- help ods-placed -->
```text
usage: rpp ods-placed [-h] ...

positional arguments:
  ...

options:
  -h, --help  show this help message and exit
```
<!-- /help -->

## rpp single-sites

All the products of one rover station and the viewer's files. The stations are listed in `src/rover_photogrammetry/data/single_sites.json` (per
station: `site` - a site of `sites.json`, whose Navcam WORK folder is the block - or `work`; `station`; `frames`:
`images`, `scale` or `sequences` for the dense step; optional `variants`, `mesh_args` / `depthmaps_args` /
`ods_args`, `note`).

<!-- help single-sites -->
```text
usage: rpp single-sites [-h] [--all] [--config CONFIG] [--root ROOT] [--out OUT]
                        [--steps {dense,mesh,depthmaps,ods} [{dense,mesh,depthmaps,ods} ...]]
                        [--variants {masked,rover} [{masked,rover} ...]] [--width PX]
                        [--squares-only] [--retone] [--unpublish LABEL [LABEL ...]]
                        [--viewer-only LABEL [LABEL ...]] [--viewer-keep-zcam] [--zcam-rovers]
                        [--no-zcam-rovers] [--publish-passed] [--recolor] [--reverse]
                        [--first NAME [NAME ...]] [--instance INSTANCE] [--skip-done] [--force]
                        [--publish DIR] [--publish-only] [--sketchfab] [--sketchfab-license SLUG]
                        [--sketchfab-test] [--page-only] [--no-upload] [--upload]
                        [--host {hf,github}] [--no-hf-record] [--publish-width PX]
                        [--publish-views VIEW [VIEW ...]] [--no-rover-surface] [--rover-surface]
                        [--no-station-mesh] [--photometry-videos] [--station-mesh-only]
                        [--block-cameras FAMILIES] [--terrain {block,own,regular}] [--no-zcam]
                        [--wait-for-blocks [HOURS]] [--poll-min POLL_MIN] [--any-block]
                        [--check-done] [--finish-made VERSION] [--fast] [--remake [LABEL ...]]
                        [--remake-older VERSION] [--stop-next FILE] [--stop-bundles PATTERN]
                        [--stop-bundle-in-use FILE] [--done-file FILE] [--stop-file FILE]
                        [--wait-align FILE] [--list] [--dry-run] [--install DIR]
                        [labels ...]

positional arguments:
  labels                stations of the config (default: all but the experimental ones)

options:
  -h, --help            show this help message and exit
  --all                 every station of the config, the experimental ones too (the Mastcam-Z 34
                        mm station), the last one first
  --config CONFIG       the config file (default rover_photogrammetry/data/single_sites.json)
  --root ROOT           the blocks' root (default RPP_SCAPES or D:\rover_blocks)
  --out OUT             the output root (default <root>/<config 'out'>)
  --steps {dense,mesh,depthmaps,ods} [{dense,mesh,depthmaps,ods} ...]
  --variants {masked,rover} [{masked,rover} ...]
  --width PX            the panorama's width for this run (default: the config's, else rpp ods'
                        own - 0.99.40: 16384 for full-resolution Navcam and Mastcam-Z stations,
                        8192 for binned Navcam; 8192 for 8K) - give --out as well to keep the
                        panoramas already made
  --squares-only        only stack the eye images already there into 360_3DTD.jpg / .png
  --retone              only make the 8-bit panoramas and squares again from the 16-bit ones
                        already there (no rendering)
  --unpublish LABEL [LABEL ...]
                        take these stations off the viewer page (panos.json; with --upload pushed)
                        - a later run of a station puts it back
  --viewer-only LABEL [LABEL ...]
                        1.1.2: the viewer page lists these stations and no other (panos.json; with
                        --upload pushed; the other stations' pictures stay where they are hosted)
                        - a later run of a station puts it back
  --viewer-keep-zcam    1.1.2: with --viewer-only: the Mastcam-Z versions stay listed too
  --zcam-rovers         1.1.2: only this - every Mastcam-Z version on the viewer shows its rover
                        with the texture of the nearest good Navcam station
                        (rover_photogrammetry.ibr.rover_swap); with --upload sent
  --no-zcam-rovers      1.1.2: after a publish with --upload the Mastcam-Z rovers are NOT brought
                        to the nearest good Navcam station's texture (default: they are)
  --publish-passed      1.1.2: with --publish or --upload: a station is published only when its
                        model check raised no flag (<label>_model_check.json); one with a flag, or
                        without a check, keeps what the viewer shows
  --recolor             no meshing, projection or rendering - the color processing of every made
                        station again from its 16-bit panoramas and textures (8-bit eyes, enhanced
                        and color products, mesh textures, color skins, the .glb files), then
                        published and uploaded
  --reverse             the latest sol first (after --first)
  --first NAME [NAME ...]
                        the stations whose block folder holds one of these (e.g. rockytop) before
                        all others
  --instance INSTANCE   the name of this run (its own status file single_sites_status_<name>.json;
                        another run's station is left alone while its log is written)
  --skip-done           leave out every station whose panoramas a good run already made in the
                        output root, with any code version (recolor_rpv.bat gives it; --force
                        wins)
  --force               run every step again (default: a mesh, depthmaps or ods step whose
                        command, code, cloud and upstream steps are unchanged since its last good
                        run is skipped)
  --publish DIR         after the run, the stations' stereo JPEGs into DIR/panos and
                        DIR/panos.json for the web viewer (the page, rover_photogrammetry.viewer,
                        is copied into DIR)
  --publish-only        with --publish or --upload: no steps, publish what --out holds
  --sketchfab           1.0.6: after a station is published, its full 3D models (with the rover,
                        and the terrain alone) to Sketchfab as DRAFTS - the account's API token
                        from the environment variable RPP_SKETCHFAB_TOKEN; a failure never fails
                        the run (rover_photogrammetry.ibr.sketchfab)
  --sketchfab-license SLUG
                        the license of new Sketchfab models (default: none set)
  --sketchfab-test      1.0.6: nothing made - the token checked and the first named station that
                        has a full 3D model uploaded as drafts; exit 0 when both went up
  --page-only           1.0.5: only the viewer page (index.html, vendor/) of this installation
                        into the viewer checkout (--publish DIR, default the RPV checkout),
                        committed and pushed (--no-upload: not) - no station is touched
  --no-upload           no upload, also when --upload is given (run_single_site_ibr.bat gives it)
  --upload              after the run, publish (into the viewer's checkout, see
                        rover_photogrammetry.ibr.web.viewer_dir, unless --publish names a folder),
                        commit the panoramas there and push the branch to origin - the code's
                        commits go with it
  --host {hf,github}    where --upload puts the pictures - hf (default; Christian, 16 Nov 2026:
                        "v0p99 should upload rpv products to hugging face"): the dataset
                        RPP_HF_DATASET (ctate7163/rpp-rpv), one commit per station, panos.json on
                        GitHub pointing at it (rover_photogrammetry.ibr.hf); github: the pictures
                        committed into the viewer's checkout as before 0.99.3
  --no-hf-record        with --host hf, the viewer's pictures only (default: also each station's
                        record - the 16-bit stacked panoramas, the pivot's 16-bit depth, ods.json,
                        station.json; about 0.35 GB a station)
  --publish-width PX    wider images are reduced to this (default 8192)
  --publish-views VIEW [VIEW ...]
                        standard, 'raw color', 'enhanced local', 'enhanced tone', 'dcs color',
                        'normal map', 'distance map', enhanced, ... (default:
                        rover_photogrammetry.ibr.web.DEFAULT_VIEWS - 0.99.37: all of these but
                        enhanced; the page's names 'standard color' and 'enhanced color' and the
                        old normal and 'range log' are read too)
  --no-rover-surface    without the rover's 3D surface (and the panorama from the pivot it is made
                        from)
  --rover-surface       0.98.2, experimental: also render the with-rover panorama from the pivot
                        and make the rover a textured surface from it (<prefix>_rover_surface.glb;
                        the viewer lays it on the terrain-only view)
  --no-station-mesh     without the station mesh (the textured terrain within 10 m and the rover:
                        the viewer's fourth mode, 3D terrain and rover;
                        rover_photogrammetry.ibr.station_mesh)
  --photometry-videos   1.1.1: after each station, the full photometry - the per-frame maps and
                        pictures of its frames and front Hazcams (the depthmaps step with
                        --photometry, whatever the config says), the full 3D model through every
                        frame's camera (_render.jpg, _filled.jpg) - and the left-right sway video
                        of every stereo pair (_lr_sway.mp4, about 2-4 minutes a pair)
  --station-mesh-only   only the station meshes of stations whose panoramas exist (rpp ods
                        --station-mesh-only for each variant, then the .glb; with --publish /
                        --upload the fourth mode is published)
  --block-cameras FAMILIES
                        the block terrain from the frames of these camera families (NFR: every
                        engineering camera of the block, every size, fused into one cloud - rpp
                        dense --block-cameras; default: the config's 'block_cameras', else Navcam
                        alone)
  --terrain {block,own,regular}
                        the terrain of every station of this run, whatever the config says -
                        block: the whole block's cloud (also for the stations with a named terrain
                        set); own: the station's own frames; regular (1.0.5): as block, but of a
                        LARGE or HUGE block only the frames of the regular block of the same place
                        (its sols in the site definitions) or, where none serves, of the stations
                        within 30 m - fewer depth maps, the same alignment
  --no-zcam             without the Mastcam-Z 34 mm versions of the stations that have a Z34 360
                        (default, in a run of the whole list - no station named, or --all: each is
                        made right after its Navcam station)
  --wait-for-blocks [HOURS]
                        after the stations whose block is aligned, wait for the others' blocks and
                        run them as they come in (looked at every --poll-min minutes); stops when
                        no station is left, or when no block has come in for HOURS (default 36)
  --poll-min POLL_MIN   --wait-for-blocks: minutes between looks (default 15)
  --any-block           run stations whose block has not finished its alignment too (default:
                        skipped)
  --check-done          1.0.5: nothing run - exit 0 when every station of the run is made as these
                        arguments would make it (its steps and its full 3D model up to date), else
                        1
  --finish-made VERSION
                        1.0.7: no mesh, depth map or panorama is made (1.0.8: but the full 3D
                        model alone, where its code changed) - every station whose panoramas a run
                        of RPP VERSION or newer finished gets what is made from finished products
                        (the full 3D model's shell from the panorama, the model's check), is
                        published and uploaded, one station at a time; a station done this way is
                        left alone the next time (post.json in its folder)
  --fast                1.1.0, with --finish-made: the first pass of a two-pass rerun - the post
                        steps alone (display views, clean sky, shell, the full 3D model put
                        together, check, publish, upload) on what each station has; nothing
                        remade, no model made again (--remake and --remake-older are ignored)
  --remake [LABEL ...]  1.0.8, with --finish-made: these stations are made again by a normal run
                        (mesh, maps, panorama, model) when the pass reaches them, once for this
                        code, then finished
  --remake-older VERSION
                        1.0.9, with --finish-made: every station whose panoramas an RPP older than
                        VERSION made (or that has none yet) is made again by a normal run (mesh,
                        maps, panorama, model - the dense cloud stays) when the pass reaches it,
                        then finished
  --stop-next FILE      1.0.8, with --finish-made: the pass ends before the next station when FILE
                        is there (a newer run file)
  --stop-bundles PATTERN
                        1.0.8, with --finish-made and --stop-bundle-in-use: the pass ends before
                        the next station when the newest file matching PATTERN is not the bundle
                        in use (newer code waits)
  --stop-bundle-in-use FILE
                        1.0.8: see --stop-bundles
  --done-file FILE      1.0.8: --finish-made writes this file after a pass that had nothing more
                        to finish (and takes it away when a pass has work) - the run file starts
                        what comes after the stations
  --stop-file FILE      1.0.7: --finish-made ends before its next station when this file is there
                        (and its first word is not 'run')
  --wait-align FILE     1.0.9: skip the stations whose block is listed in FILE (one block folder
                        name after its sol a line, 'after: <ISO time>') until that block has
                        finished an alignment after that time
  --list                the stations of the config
  --dry-run             the commands, not run
  --install DIR         write run_single_site_ibr.bat (and make_square.bat) into DIR and stop
```
<!-- /help -->

Per station and variant the steps run as their own processes: `rpp dense` (stereo and fusion, then the fusion with
the rover kept), then `mesh`, `depthmaps --photometry` and `ods` into `<root>\single_sites\<label>\` (rover masked
out) and `...\<label>\with_rover\` (rover shown). A failed step skips the rest of its variant (a failed dense step
the whole station). Each station's output also goes to `single_site_log.txt` in its folder;
`single_sites_summary.md` has a line per station and variant: the exit codes, how far the fused points reach, the
ground plane, the panorama's coverage, whether the square is there. `--squares-only` only stacks the eye images
already there; `--retone` makes the 8-bit images again from the 16-bit ones. Since 0.97.2 a mesh, depthmaps or ods
step whose command, code (`rover_photogrammetry/ibr` without the runner and the publishing modules `web.py` and `hf.py` (0.99.36),
`sfm/dense.py`), cloud and upstream steps are unchanged since its last good
run is skipped (`--force` runs everything; `step_<name>.json` in the station's folder is the record), the second
variant takes the first one's terrain mesh, and `single_sites_status.json` says what is running. `--publish DIR`
(0.97.3) copies the stations' stereo JPEGs, reduced to `--publish-width`, into `DIR/panos` and lists them in
`DIR/panos.json` for the web viewer (the page, `rover_photogrammetry.viewer`, is copied into `DIR`; see
[Station products](station-products.md)); `--publish-only` does only that. `--install DIR` writes `run_single_site_ibr.bat` into DIR: it fast-forwards `D:\code\RPP`
to the newest bundle in `D:\rover_blocks\_transfer` when that bundle is ahead (never back), then runs
`rpp single-sites` with its arguments - it names no version, so it never needs replacing.

## rpp view

A local copy of the viewer, in this computer's browser.

<!-- help view -->
```text
usage: rpp view [-h] [--port PORT] DIR

positional arguments:
  DIR          the folder with index.html and panos.json

options:
  -h, --help   show this help message and exit
  --port PORT  default 8000; the next free one when it is in use
```
<!-- /help -->

`DIR` is the folder that `rpp single-sites STATION --publish DIR` filled. The command prints the address to open and
serves the folder to this computer only, until Ctrl+C. When port 8000 is in use it takes the next free one.

In a notebook, `%load_ext rover_photogrammetry.notebook` adds `%rpp`, which runs any of these commands in a cell: `%rpp view DIR`
gives the cell back and serves until the kernel stops ([Tutorial](tutorial.md)).

## rpp fusion-compare

See [Trying fusion and mesh variants](station-products.md#trying-fusion-and-mesh-variants-10-experimental).

<!-- help fusion-compare -->
```text
usage: rpp fusion-compare [-h] --root ROOT [--config CONFIG] [--variants VARIANTS [VARIANTS ...]]
                          [--colmap COLMAP] [--block-cameras BLOCK_CAMERAS] [--terrain TERRAIN]
                          [--edge-rel EDGE_REL] [--speckle-px SPECKLE_PX]
                          [--max-range FAMILY=M [FAMILY=M ...]] [--keep-maps] [--refuse]
                          [--cloud NAME=PATH [NAME=PATH ...]]
                          stations [stations ...]

positional arguments:
  stations              stations of the station list (as rpp single-sites names them)

options:
  -h, --help            show this help message and exit
  --root ROOT           the blocks' root (e.g. D:\rover_blocks_f3)
  --config CONFIG       the station list (default: the package's)
  --variants VARIANTS [VARIANTS ...]
                        default: current two_pass filtered filtered_two_pass (and delaunay
                        filtered_delaunay with --colmap)
  --colmap COLMAP       the COLMAP executable, for the Delaunay variants
  --block-cameras BLOCK_CAMERAS
                        as rpv_process.bat runs the stations (default NF)
  --terrain TERRAIN     as rpv_process.bat (default block)
  --edge-rel EDGE_REL   the depth filter's step (default 0.05 of the depth)
  --speckle-px SPECKLE_PX
                        the depth filter's smallest island (default 64 px)
  --max-range FAMILY=M [FAMILY=M ...]
                        e.g. F=20 R=20: Hazcam depth beyond 20 m dropped by the filter
  --keep-maps           keep the filtered depth maps (a few GB a block)
  --refuse              filter and fuse again even when the variants are there
  --cloud NAME=PATH [NAME=PATH ...]
                        1.0.1: further clouds of the same alignment, meshed and scored as they are
                        (a fused.ply or its workspace), e.g.
                        z34=D:\...\colmap\dense_S026D1222_NZ34
```
<!-- /help -->

## rpp hf-check

Whether the viewer's dataset on Hugging Face can be read by the page.

<!-- help hf-check -->
```text
usage: rpp hf-check [-h] [--repo REPO] [--create]

options:
  -h, --help   show this help message and exit
  --repo REPO  the dataset (default RPP_HF_DATASET or ctate7163/rpp-rpv)
  --create     create the dataset and its card when missing (needs the token)
```
<!-- /help -->

## rpp version

<!-- help version -->
```text
usage: rpp version [-h]

options:
  -h, --help  show this help message and exit
```
<!-- /help -->
