"""
rover_photogrammetry.ibr.single_sites - the single-station test sites, from a config file (``rover_photogrammetry/data/single_sites.json``).

Christian, 10 Nov 2026: "We'll use these three as the test sites. organize the outputs in
D:\\rover_blocks\\single_sites\\Sol0052_S003D2046 and so forth" - "the single sites should come from a config file".

    python -m rover_photogrammetry single-sites                        every station of the config
    python -m rover_photogrammetry single-sites Sol0052 Sol0686    those
    python -m rover_photogrammetry single-sites --steps ods            only the panoramas (mesh and maps already there)
    python -m rover_photogrammetry single-sites --squares-only         only stack the eye images already there into the squares
    python -m rover_photogrammetry single-sites --list | --dry-run     what would run
    python -m rover_photogrammetry single-sites --install DIR          write run_single_site_ibr.bat into DIR

Per station and variant (masked: the rover masked out; rover: the rover shown) the steps run as their own processes,
``python -m rover_photogrammetry dense | mesh | depthmaps | ods`` (the GPU step through the pipeline's GPU lock), into
``<root>/<out>/<label>/`` and ``.../<label>/with_rover/``; the dense workspace stays in the block
(``colmap/dense_<label>``) and its records are copied next to the products.  Each station's console output goes to
``single_site_log.txt`` in its folder; ``single_sites_summary.md`` in ``<root>/<out>`` has one line per station and
variant (the steps' exit codes, how far the fused points reach, the plane, the panorama's coverage).
"""
from __future__ import annotations

import argparse
import json
import os
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from .. import env as rpp_env

PathLike = Union[str, Path]
CONFIG = Path(__file__).resolve().parents[1] / "data" / "single_sites.json"
VARIANTS = ("masked", "rover")
from .station import station_key
STEPS = ("dense", "mesh", "depthmaps", "ods")
BLOCK_WORKSPACE = "dense_block_N"       # rpp dense --whole-block --cameras N: the block's Navcam cloud ("terrain": "block")


def block_terrain(st: Dict[str, Any], cfg: Dict[str, Any]):
    """The block terrain of a station: None (its own frames), ("", None) for ``"terrain": "block"`` (every Navcam frame
    of the block), or (name, [frames]) for ``"terrain": "block:<name>"`` - 0.98.19, a set of the config's
    ``terrain_sets`` (Christian, 16 Nov 2026: the Rockytop panoramas "rendered from one large 3d model that includes
    all the medium res eod images and the lowres mid drive imaging frames")."""
    t = st.get("terrain", cfg.get("terrain"))
    if t in ("own", "station"):                                 # 0.99.20: the block terrain is the config's default
        return None
    if not t or not str(t).startswith("block"):
        return None
    name = str(t).split(":", 1)[1].strip() if ":" in str(t) else ""
    if not name:
        return "", None
    sets = cfg.get("terrain_sets") or {}
    if name not in sets:
        raise KeyError(f"terrain {t!r}: no terrain set {name!r} in the config (there: {sorted(sets)})")
    return name, [n if str(n).lower().endswith(".png") else f"{n}.png" for n in sets[name]["images"]]


REGULAR_SUFFIXES = ("_large", "_huge")  # 1.0.5: the sizes of a block that --terrain regular limits
REGULAR_NEAR_M = 30.0                   # ... to the stations within this of the station, where no regular block serves
_PROJECT_CACHE: Dict[str, Any] = {}


def _block_project(work: PathLike):
    """The block's project (cached on its file's time), or None."""
    f = Path(work) / "colmap" / "project.json"
    try:
        m = f.stat().st_mtime
    except OSError:
        return None
    c = _PROJECT_CACHE.get(str(f))
    if c and c[0] == m:
        return c[1]
    try:
        from ..sfm.project import SfmProject
        proj = SfmProject.load(f.parent)
    except Exception:                                           # noqa: BLE001 - then the whole block
        proj = None
    _PROJECT_CACHE[str(f)] = (m, proj)
    return proj


def regular_terrain(st: Dict[str, Any], label: str, work: PathLike, families: Optional[str] = None,
                    near_m: float = REGULAR_NEAR_M):
    """1.0.5 (Christian, 22 Nov 2026: "Run van zyl from the large or huge block, but limit the depth maps just to
    the sites in the van zyl regular block. Do this for the others too to avoid excessivly large number of images
    needed to processes ad depth maps"): the part of a LARGE or HUGE block whose frames make a station's terrain -
    (name, patterns over the block's frame names, a line for the log) - or None: the whole block (a block that is
    not large or huge, or nothing narrower could be told).

    * the regular block of the same place (``van_zyl_overlook`` for ``van_zyl_overlook_huge``; the block's folder,
      then the station's ``site``): when the station's sol is one of its sols, the frames of its sols - the site
      definitions say which (a block is its sol ranges) - and the station's own;
    * else (no regular block in the site definitions, or the station is not of its sols - Sol0816 of Belva Crater
      Large, the Three Forks, Seitah, Bright Angel and Witch Hazel stations): the frames of the stations within
      ``near_m`` of this one in the block's alignment priors, and its own.

    The alignment is the large block's either way; only the depth maps and the cloud are fewer."""
    import re
    from ..waypoints.sites import in_sol_ranges, load_site_table, parse_work_folder, sol_ranges
    names = []
    try:
        names.append(parse_work_folder(work)[0])
    except Exception:                                           # noqa: BLE001
        pass
    names.append(st.get("site"))
    names = [n for n in dict.fromkeys(names) if n and str(n).endswith(REGULAR_SUFFIXES)]
    if not names:
        return None
    m = re.match(r"^\s*(\d+)_(\d+)\s*$", str(st.get("station") or ""))
    own = [f"*_N{int(m.group(1)):03d}{int(m.group(2)):04d}*"] if m else []
    sols = viewer_sols(st, label) or []
    table = load_site_table()["sites"]
    for n in names:
        base = re.sub(r"_(large|huge)$", "", str(n))
        site = table.get(base)
        if not site or not sols or not all(in_sol_ranges(int(x), site["sols"]) for x in sols):
            continue
        pats = [f"???_{sol:04d}_*" for a, b in sol_ranges(site["sols"]) for sol in range(int(a), int(b) + 1)]
        return base + (f"_{''.join(sorted(set(families.upper())))}" if families else ""), pats + own, \
            f"the regular block {base} (sols {', '.join(f'{a}-{b}' for a, b in sol_ranges(site['sols']))}) of {n}"
    if not m:
        return None
    proj = _block_project(work)
    if proj is None:
        return None
    try:
        from ..sfm.dense import nearby_station_images
        nb = nearby_station_images(proj, str(st["station"]), float(near_m), families=(families or "N").upper())
    except Exception:                                           # noqa: BLE001 - then the whole block
        return None
    toks = sorted(nb.get("stations") or {})
    pats = own + [f"*_N{k[1:4]}{k[5:9]}*" for k in toks if re.match(r"^S\d{3}D\d{4}$", k)]
    name = f"near{float(near_m):g}_S{int(m.group(1)):03d}D{int(m.group(2)):04d}" + (f"_{''.join(sorted(set(families.upper())))}" if families else "")
    return name, pats, f"{len(toks)} station(s) within {float(near_m):g} m of it in {names[0]} (no regular block serves)"


def mark_name(st: Dict[str, Any]) -> Optional[str]:
    """The block's name in a station's nadir mark: ``"mark_name"``, else its ``"name"`` without a trailing camera tag such
    as ``(Z34)`` (0.99.13, Christian, 17 Nov 2026: "The Zcam blue circles should have the same titles as the block name
    as the ncam versions" - "Three Forks North (Z34)" is "Three Forks North" on the disc), else the block's name."""
    import re
    if st.get("mark_name"):
        return str(st["mark_name"])
    nm = st.get("name")
    if nm:
        return re.sub(r"\s*\((?:Z|Mastcam-Z)\s*\d*(?:\s*mm)?\)\s*$", "", str(nm), flags=re.I) or str(nm)
    from .nadir import block_name
    return block_name(st.get("site"))


ZCAM_TAG = "(zcam)"      # 0.99.36 (Christian, 19 Nov 2026: "The z34 sites should have a (zcam) after the site name to
#                          differentiate them")


def is_zcam_station(st: Dict[str, Any]) -> bool:
    """Whether a station's panorama is made from Mastcam-Z frames (``--cameras Z...`` in its ``ods_args``, or a
    camera tag such as ``(Z34)`` in its name)."""
    import re
    args = [str(x) for x in (st.get("ods_args") or [])]
    for i, x in enumerate(args[:-1]):
        if x == "--cameras" and args[i + 1].upper().startswith("Z"):
            return True
    return bool(re.search(r"\((?:Z|Mastcam-Z)\s*\d*(?:\s*mm)?\)\s*$", str(st.get("name") or ""), flags=re.I))


def viewer_name(st: Dict[str, Any], label: str = "") -> str:
    """The station's name in the viewer's menu and info (0.99.36): the name on its disc (:func:`mark_name`), with
    ``(zcam)`` after it for a Mastcam-Z station - "Three Forks North (zcam)" beside the Navcam "Three Forks North".
    The disc itself keeps the block's name alone (0.99.13)."""
    nm = mark_name(st) or label
    return f"{nm} {ZCAM_TAG}" if is_zcam_station(st) and ZCAM_TAG not in nm.lower() else nm


def viewer_sols(st: Dict[str, Any], label: str = "") -> Optional[List[int]]:
    """For a Mastcam-Z station the one sol the viewer gives (as on its disc, :func:`rover_photogrammetry.ibr.nadir.mark_sols`): the
    first of its ``--sols`` in ``ods_args``, else the sol in its label; None for the others (the disc's sols)."""
    import re
    if not is_zcam_station(st):                         # 0.99.51: one sol on every plate - the label's
        m = re.match(r"^Sol(\d+)", str(label))
        return [int(m.group(1))] if m else None
    args = [str(x) for x in (st.get("ods_args") or [])]
    for i, x in enumerate(args[:-1]):
        if x == "--sols" and args[i + 1].isdigit():
            return [int(args[i + 1])]
    m = re.match(r"^Sol(\d+)", str(label))
    return [int(m.group(1))] if m else None


def block_workspace(name: str = "", cameras: Optional[str] = None) -> str:
    """The block cloud's workspace folder: dense_block_N (0.99.43: dense_block_<families> for ``cameras``, sorted, as
    rpp dense --block-cameras names it), or dense_block_<name> for a terrain set."""
    if name:
        return f"dense_block_{name}"
    return f"dense_block_{''.join(sorted(set(cameras.upper())))}" if cameras else BLOCK_WORKSPACE


ZCAM_360_MIN_FRAMES = 36          # 0.99.43: left-eye 34 mm frames of one sol at a station that make it a "Z34 360"
_Z34 = __import__("re").compile(r"^Z([LR])\d_(\d{4})_\d+_\w+?_N(\d{3})(\d{4})ZCAM\d{5}_034")


def zcam_companions(cfg: Dict[str, Any], root: PathLike, names_of=None) -> Dict[str, str]:
    """0.99.43 (Christian, 19 Nov 2026: "for stations with Z34 present like Butler Landing wildcat and skinner ridge,
    render those z34 versions right after the ncam versions" - "do this for every site from which we have a z34 360"):
    for every Navcam station of the config whose site's Mastcam-Z block holds at least ZCAM_360_MIN_FRAMES left-eye
    34 mm frames of one sol taken at the station (the site and drive in the frames' names), a Mastcam-Z station is
    added to ``cfg["stations"]`` - ``Sol<that sol>_<station>_Z34``, as the Three Forks ones: the block is the site's
    Mastcam-Z block, the panorama from the 34 mm frames of the sol with the most (half size, no gains), the Navcam
    and front Hazcam frames of the station fill what Mastcam-Z did not see (its own, by pattern, and the Navcam
    station's context frames), the terrain the block's.  A station that already has a Mastcam-Z entry in the config
    gets none.  Returns {Navcam label: Mastcam-Z label} for every pair, the config's own included: the order of the
    runs (:func:`plan` puts a companion right after its Navcam station).  ``names_of(block folder)`` -> the block's
    image names (default: its project.json)."""
    import re
    from ..waypoints.sites import load_site_table, work_folder

    def default_names(work):
        from ..sfm.project import SfmProject
        d = Path(work) / "colmap"
        return [r["name"] for r in SfmProject.load(d).images] if (d / "project.json").is_file() else []
    names_of = names_of or default_names
    table = load_site_table()["sites"]
    have = {}                                                    # station key -> the config's own Mastcam-Z label
    for lab, st in cfg["stations"].items():
        if is_zcam_station(st):
            have[station_code_of(st, lab)] = lab
    pairs: Dict[str, str] = {}
    cache: Dict[str, List[str]] = {}
    for lab, st in list(cfg["stations"].items()):
        if is_zcam_station(st):
            continue
        key = station_code_of(st, lab)
        if key in have:
            pairs[lab] = have[key]
            continue
        m = re.match(r"^S(\d+)D(\d+)$", key)
        if not m:
            continue
        # 0.99.44: the station's own block when that is the Mastcam-Z block ("work": ..._zcam - most stations since the
        # freeze blocks), else its site's Mastcam-Z block, else <its block>_zcam
        own = block_folder(st, root) if (st.get("work") or st.get("site") in table) else None
        if own is not None and own.name.endswith("_zcam"):
            zwork = own
        elif st.get("site") in table:
            zwork = Path(work_folder(Path(root), st["site"], True, table[st["site"]]["sols"]))
        elif own is not None:
            zwork = own.with_name(own.name + "_zcam")
        else:
            continue
        if not block_aligned(zwork):                             # not there or not aligned yet: looked at again later
            cfg.setdefault("_zcam_pending", {})[lab] = str(zwork)
            continue
        if str(zwork) not in cache:
            try:
                cache[str(zwork)] = list(names_of(zwork))
            except Exception:                                    # noqa: BLE001 - a block that cannot be read has none
                cache[str(zwork)] = []
        sd = (int(m.group(1)), int(m.group(2)))
        per_sol: Dict[int, int] = {}
        frames_of: Dict[int, List[str]] = {}
        for n in cache[str(zwork)]:
            z = _Z34.match(n)
            if z and (int(z.group(3)), int(z.group(4))) == sd:
                s_ = int(z.group(2))
                frames_of.setdefault(s_, []).append(n)
                if z.group(1) == "L":                            # the count: left-eye frames
                    per_sol[s_] = per_sol.get(s_, 0) + 1
        if not per_sol or max(per_sol.values()) < int(cfg.get("zcam_360_min_frames", ZCAM_360_MIN_FRAMES)):
            continue
        sol = max(per_sol, key=lambda k: (per_sol[k], -k))
        # 0.99.47 (Christian, 19 Nov 2026: "use both sols so that it has a full 360" - Rochette 181 and 182, Wildcat
        # Ridge 518 and 530): a 360 taken over more than one sol is named in the config's "zcam_sols" {station key:
        # [sols]}; the label carries the first of them, the panorama all their 34 mm frames
        sols = sorted(int(x) for x in (cfg.get("zcam_sols") or {}).get(key, []) if int(x) in frames_of) or [sol]
        sol = sols[0]
        frames = sorted(n for s_ in sols for n in frames_of[s_])
        left = sum(per_sol.get(s_, 0) for s_ in sols)
        tok = f"N{sd[0]:03d}{sd[1]:04d}"
        zlab = f"Sol{sol:04d}_Z34"                               # 1.0: the sol alone (Sol0789_Z34)
        if zlab in cfg["stations"] and cfg["stations"][zlab].get("derived_from") != lab:
            zlab = f"Sol{sol:04d}_{key}_Z34"                     # two Z34 360s of one sol: the station's code kept
        cfg["stations"][zlab] = {
            "name": f"{mark_name(st) or lab} (Z34)", "work": zwork.name, "station": st["station"], "derived_from": lab,
            "old_label": f"Sol{sol:04d}_{key}_Z34",
            "frames": dict(st.get("frames") or {}), "variants": ["masked", "rover"], "terrain": "block",
            # 0.99.46: the panorama's frames named - the 34 mm frames of that sol, both eyes.  Without --images rpp ods
            # takes the frames the station's dense workspace was made from (the Navcam ones), --sols left none, and
            # it fell back to every Mastcam-Z frame of the station, all sols and zooms
            "ods_args": ["--cameras", "Z", "--sols", *[str(x) for x in sols], "--zcam-scale", "0.5", "--fill-cameras", "NF",
                         "--no-gains", "--images", *frames],
            "depthmaps_variants": ["none"],                      # 0.99.46: no per-frame maps (the Navcam station has them)
            # 1.0 (Christian, 20 Nov 2026: "The sol 0789 z34 projection should also use the ZCAM08826 images for context"):
            # the Navcam station's "zcam_context" too - context for the Mastcam-Z version only
            "context": [f"N?F_*_{tok}NCAM*.png", f"F?F_*_{tok}FHAZ*.png", *(st.get("context") or []), *(st.get("zcam_context") or [])],
            "note": f"0.99.43, made by zcam_companions: the {left} left-eye 34 mm frames of sol{'s' if len(sols) > 1 else ''} "
                    f"{' and '.join(str(x) for x in sols)} at this station "
                    f"(the Mastcam-Z block {zwork.name}), after the Navcam station {lab}"}
        pairs[lab] = zlab
    return pairs
DEPTHMAPS_VARIANTS = ("masked",)     # 0.97.14: the per-image maps for the terrain only (config: "depthmaps_variants")
BAT_NAME = "run_single_site_ibr.bat"          # 0.97.0 (Christian, 12 Nov): was update_and_run_single_sites.bat
OLD_BAT_NAME = "update_and_run_single_sites.bat"
TONE_FILE = "tone_levels.json"                 # one per station, shared by its rover-shown and rover-masked panoramas

BAT = r"""@echo off
REM run_single_site_ibr.bat [LABEL ...] [--steps ...]  (written by python -m rover_photogrammetry single-sites --install)
REM 1. the tree fast-forwarded to the newest git bundle in %TRANSFER% - if that bundle is ahead of it; merged
REM    when both have commits of their own (0.97.21); left alone when it already holds the bundle; nothing overwritten.
REM    0.99.3: the tree's own line - on branch rpp (D:\code\RPP) the newest rpp_v*.bundle's rpp, on main
REM    (D:\code\MPPP) the newest mppp_v*.bundle's main (0.99.0-0.99.2 fetched main from an rpp bundle, which has none)
REM 2. python -m rover_photogrammetry single-sites with the arguments given: the stations of src\rover_photogrammetry\data\single_sites.json
REM    0.97.0: the Perseverance model in the rover mesh, the panorama blended in 16 bits, ONE 16-to-8-bit scaling per
REM    station for the rover-shown and rover-masked versions (<station>\tone_levels.json), the per-image pictures as
REM    jpg in photometry_jpg (rad, depth linear / log, normal, incidence, emission, phase, shadow), a center panorama
REM    with its depth, the viewpoint on the azimuth axis at the Mastcam-Z height
REM    examples:  run_single_site_ibr.bat Sol0052            one station
REM               run_single_site_ibr.bat --steps ods          the panoramas again (mesh and maps kept)
REM               run_single_site_ibr.bat --dry-run            the commands, not run
REM               run_single_site_ibr.bat Sol0052 --no-upload  the run without the upload at its end
REM               run_single_site_ibr.bat --publish-only                 no rendering: publish and push what is there
REM    0.97.24: when the run is done its panoramas are published and uploaded (--upload is given here; --no-upload
REM    after it wins).  0.99.3: the pictures go to the Hugging Face dataset ctate7163/rpp-rpv, station by station,
REM    and panos.json to the viewer's GitHub checkout (D:\code\RPV), committed and pushed; --host github puts the
REM    pictures into that checkout as before.  A push that fails is tried three times and goes up with the next run:
REM    see "NOT (all) uploaded" at the end and upload_pending.json in the viewer's folder.
REM set RPP_NO_PAUSE=1 before it: no pause at the end, and the exit code is the run's (for unattended chains)
REM Nothing in this file names a version, so it never needs replacing.
REM It also lives in scripts\windows of the repository (0.97.0): there it works on the tree it is in.  Everything
REM after the settings is one parenthesized block, read whole before it runs - the merge may replace this file.
REM A copy put into scripts\windows by hand (untracked) is removed before the merge, which brings the tracked one.
setlocal EnableDelayedExpansion
set "REPO="
if exist "%~dp0rpp_env.bat" for %%I in ("%~dp0..\..") do set "REPO=%%~fI"
if not defined REPO set "REPO=%RPP_HOME%"
if not defined REPO set "REPO=D:\code\RPP"
set "TRANSFER=D:\rover_blocks\_transfer"
cd /d "%REPO%" || ( echo no %REPO% & pause & exit /b 1 )
set "B="
set "BR=main"
(
  for /f %%b in ('git rev-parse --abbrev-ref HEAD') do set "BR=%%b"
  set "PAT=mppp_v*.bundle"
  set "SRC=!BR!"
  if exist "%REPO%\src\rover_photogrammetry\__init__.py" ( set "PAT=rpp_v*.bundle" & set "SRC=rpp" )
  for /f "delims=" %%f in ('dir /b /o-d "%TRANSFER%\!PAT!" 2^>nul') do if not defined B set "B=%TRANSFER%\%%f"
  for /f %%h in ('git rev-parse HEAD') do set "H0=%%h"
  if defined B (
    git fetch -q "!B!" +!SRC!:refs/remotes/bundle/!SRC!
    if errorlevel 1 ( echo fetch of !SRC! from !B! failed - send Claude the lines above & pause & exit /b 1 )
    git merge-base --is-ancestor HEAD refs/remotes/bundle/!SRC!
    if errorlevel 1 (
      git merge-base --is-ancestor refs/remotes/bundle/!SRC! HEAD
      if errorlevel 1 (
        git merge -q --no-edit refs/remotes/bundle/!SRC!
        if errorlevel 1 ( git merge --abort & echo the newest bundle !B! does not merge cleanly into %REPO% - send Claude the lines above & pause & exit /b 1 )
        echo the newest bundle !B! merged into %REPO%
      ) else (
        echo %REPO% already holds the newest bundle !B!
      )
    ) else (
      git ls-files --error-unmatch scripts/windows/run_single_site_ibr.bat >nul 2>nul
      if errorlevel 1 if exist scripts\windows\run_single_site_ibr.bat del /q scripts\windows\run_single_site_ibr.bat
      git merge -q --ff-only refs/remotes/bundle/!SRC!
      if errorlevel 1 ( echo fast-forward failed - send Claude the lines above & pause & exit /b 1 )
    )
  )
  for /f %%h in ('git rev-parse HEAD') do set "H1=%%h"
  echo %REPO%: !H0:~0,7! -^> !H1:~0,7!
  call scripts\windows\rpp_env.bat || ( pause & exit /b 1 )
  python -m rover_photogrammetry single-sites --upload %*
  set "RC=!errorlevel!"
  if not defined RPP_NO_PAUSE pause
  exit /b !RC!
)
"""


SQUARES_BAT_NAME = "make_square.bat"
SQUARES_BAT = BAT.replace("REM run_single_site_ibr.bat [LABEL ...] [--steps ...]  (written by python -m rover_photogrammetry single-sites --install)",
                          "REM make_square.bat [LABEL ...]  (written by python -m rover_photogrammetry single-sites --install)")
SQUARES_BAT = SQUARES_BAT.replace("REM 2. python -m rover_photogrammetry single-sites with the arguments given: the stations of src\\rover_photogrammetry\\data\\single_sites.json",
                                  "REM 2. python -m rover_photogrammetry single-sites --squares-only: every station's two eye images already there stacked into\n"
                                  "REM    <station>[_rover]_360_3DTD.jpg / .png, the left eye on top (Christian, 10 Nov); nothing rendered")
SQUARES_BAT = SQUARES_BAT.replace("python -m rover_photogrammetry single-sites --upload %*", "python -m rover_photogrammetry single-sites --squares-only %*")
assert "--squares-only %*" in SQUARES_BAT and "make_square.bat [LABEL" in SQUARES_BAT


# 1.0 (Christian, 20 Nov 2026: "let's shorten the rpv_process site names to just the Sol numbers. The site and drive
# are not necessary because there cannot be two eod locations on one sol"): a station is Sol0052, its Mastcam-Z version
# Sol0789_Z34 - the station itself (site and drive) is its entry's "station".  A label of 0.97.14-0.99
# (Sol0052_S003D2046) still names it, and the viewer's entries and links under the old names are replaced by the new.
_LONG_LABEL = __import__("re").compile(r"^(Sol\d{4})_S\d{3}D\d{4}(?=$|_)", __import__("re").IGNORECASE)


def short_label(label: str) -> str:
    """``Sol0052_S003D2046`` -> ``Sol0052``, ``Sol0011_S003D0000_Z34`` -> ``Sol0011_Z34``; any other name as it is."""
    return _LONG_LABEL.sub(r"\1", str(label))


def station_code_of(st: Optional[Dict[str, Any]], label: str = "") -> str:
    """``S003D2046`` of a station entry - its "station" (3_2046, S003D2046), else the S...D... of ``label``."""
    import re
    from .station import parse_station
    try:
        s, d, _ = parse_station(str((st or {}).get("station"))) if (st or {}).get("station") else (None, None, None)
    except ValueError:
        s = d = None
    if s is not None and d is not None:
        return f"S{s:03d}D{d:04d}"
    m = re.search(r"S(\d{3})D(\d{4})", str(label))
    return f"S{m.group(1)}D{m.group(2)}" if m else str(label).upper()


OVERRIDES_FILE = "station_overrides.json"


def apply_overrides(cfg: Dict[str, Any], out_root: Optional[PathLike], log_=None) -> Dict[str, Any]:
    """
    1.1.3 (Christian, 8 Dec 2026: "build it so that it is easy to fix something if we spot an issue in what uploads to
    hugging face"): the fixes of ``<out_root>/station_overrides.json`` laid over the config's stations, in place.

        {"Sol0474": {"ods_exclude+": ["NLF_0474_0709027186_885RAD_N0260850NCAM13474_0A0195J02"],
                     "mesh_args+": ["--max-edge", "0.4"], "note": "the clipped sky frame left out (9 Dec)"},
         "Sol1454": {"skip": true, "note": "not shown until the southeast sky is fixed"}}

    A key replaces the station's value; a key ending in "+" is added to its list.  ``"skip": true`` leaves the
    station out of every run (and of the viewer's list at the next publish of the list).  Because a step's key is
    made from its arguments, a fix makes exactly the steps it touches, and what follows them, run again; the next
    publish replaces the station's files.  Returns {label: [keys applied]} (unknown labels under "_unknown").
    """
    out: Dict[str, Any] = {}
    f = Path(out_root) / OVERRIDES_FILE if out_root else None
    if not f or not f.is_file():
        return out
    try:
        ov = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{f}: not valid JSON ({e}) - fix the file; no station is run with a half-read fix list") from e
    for lab, fix in (ov or {}).items():
        if str(lab).startswith("_") or not isinstance(fix, dict):
            continue
        st = cfg["stations"].get(lab) or cfg["stations"].get(short_label(lab))
        if st is None:
            out.setdefault("_unknown", []).append(lab)
            continue
        for k, v in fix.items():
            if k.endswith("+"):
                st[k[:-1]] = list(st.get(k[:-1]) or cfg.get(k[:-1]) or []) + list(v or [])
            elif k == "skip":
                st["experimental"] = bool(v) or st.get("experimental", False)
                st["skipped_by_override"] = bool(v)
            else:
                st[k] = v
        out[lab] = sorted(fix)
    if out and log_:
        log_(f"single-sites: fixes of {f}: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in out.items()))
    return out


def load_config(path: Optional[PathLike] = None) -> Dict[str, Any]:
    cfg = json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))
    if not isinstance(cfg.get("stations"), dict) or not cfg["stations"]:
        raise ValueError(f"{path or CONFIG}: no 'stations'")
    shorts = [short_label(k) for k in cfg["stations"]]           # 1.0: a config of long labels read with the short ones
    clash = {s for s in shorts if shorts.count(s) > 1}
    renamed: Dict[str, Dict[str, Any]] = {}
    for lab, st in cfg["stations"].items():
        new = short_label(lab)
        if new in clash:
            new = lab                                            # two stations of one sol: both keep their long names
        if new != lab:
            st = dict(st, old_label=st.get("old_label") or lab)
        renamed[new] = st
    cfg["stations"] = renamed
    for lab, st in cfg["stations"].items():
        if "station" not in st or not ("site" in st or "work" in st):
            raise ValueError(f"{lab}: needs 'station' and 'site' or 'work'")
        for v in st.get("variants", cfg.get("variants", VARIANTS)):
            if v not in VARIANTS:
                raise ValueError(f"{lab}: variant {v!r} is not one of {VARIANTS}")
    return cfg


def block_folder(st: Dict[str, Any], root: PathLike) -> Path:
    """The block of a station: ``work``, else the Navcam WORK folder of its ``site`` in the site definitions."""
    if st.get("work"):                                   # 0.98.4: a folder name alone is a block under the root (0.98.2's
        w = Path(st["work"])                             # Mastcam-Z station was looked for in the current folder)
        w = w if w.is_absolute() or len(w.parts) > 1 else Path(root) / w
    else:
        from ..waypoints.sites import load_site_table, work_folder
        table = load_site_table()
        site = table["sites"].get(st["site"])
        if site is None:
            raise KeyError(f"site {st['site']!r} is not in the site definitions")
        w = Path(work_folder(Path(root), st["site"], False, site["sols"]))
    if (w / "colmap" / "project.json").is_file():
        return w
    if Path(w).parent == Path(root):                             # 0.99.50: not in this root - the block with the
        found = block_with_frames(st, root)                      # station's frames
        if found is not None:
            return found
    # 1.0 (Christian, 20 Nov 2026: "Sol0052 should run from RPP_RPV_ROOT=D:\rover_blocks_f3 the same as Sol0784" - its
    # block is aligned only in D:\rover_blocks): the roots of RPP_BLOCK_ROOTS (separated by ;) are looked in next, so
    # the products of every station go to the one output root
    for extra in block_roots():
        w2 = extra / w.name
        if (w2 / "colmap" / "project.json").is_file():
            return w2
        found = block_with_frames(st, extra)
        if found is not None:
            return found
    return w


def block_roots() -> List[Path]:
    """1.0: the further blocks' roots of ``RPP_BLOCK_ROOTS`` (``D:\\rover_blocks;E:\\more``), those that exist."""
    from .. import env as rpp_env
    raw = rpp_env.get("RPP_BLOCK_ROOTS") or ""
    return [Path(x.strip()) for x in raw.replace(",", ";").split(";") if x.strip() and Path(x.strip()).is_dir()]


def frames_between(frames: Dict[str, Any], work: Optional[PathLike], label: str = "") -> Dict[str, Any]:
    """1.0.9 (Christian, 30 Nov 2026: "Shallow Bay sol 1399 with NLF_1397_... through NLF_1398_... primary"): a
    station's ``"frames": {"between": [first, last]}`` - every Navcam frame of the block (``colmap/images``) at the
    station of ``first`` (its N<site><drive> code) whose spacecraft clock is from ``first``'s to ``last``'s, both eyes
    - as ``"images"``.  Without the block's images (not aligned yet) the frames are left as they are."""
    import re
    if not frames.get("between") or frames.get("images"):
        return frames
    first, last = [str(x) for x in frames["between"]]
    pat = re.compile(r"^N[LR]F_\d{4}_(\d{10})_\d{3}RAD_(N\d{7})NCAM")
    m0, m1 = pat.match(first), pat.match(last)
    d = Path(work) / "colmap" / "images" if work else None
    if not (m0 and m1) or d is None or not d.is_dir():
        if not (m0 and m1):
            print(f"single-sites: {label} - 'between' needs two Navcam frame names: {first}, {last}", flush=True)
        return frames
    t0, t1 = sorted((int(m0.group(1)), int(m1.group(1))))
    got = []
    for f in sorted(d.iterdir()):
        mm = pat.match(f.name)
        if mm and mm.group(2) == m0.group(2) and t0 <= int(mm.group(1)) <= t1:
            got.append(f.name)
    out = dict(frames)
    out.pop("between", None)
    if got:
        out["images"] = got
        print(f"single-sites: {label} - {len(got)} Navcam frames from {first[:20]} to {last[:20]} in the block", flush=True)
    else:
        print(f"single-sites: {label} - no Navcam frame of the block between {first} and {last}", flush=True)
    return out


def frame_args(frames: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if frames.get("images"):
        out += ["--images", *frames["images"]]
    if frames.get("scale") is not None:
        out += ["--scale", str(frames["scale"])]
    if frames.get("sequences"):
        out += ["--sequence", *frames["sequences"]]
    return out


def sol_order(labels: Sequence[str]) -> List[str]:
    """0.99.46 (Christian, 19 Nov 2026: "put the single sites in sol order"): the stations by the sol in their labels
    (Sol0009_... first); a Mastcam-Z version comes right after its Navcam station anyway (:func:`plan`)."""
    import re
    def key(lab):
        m = re.match(r"^Sol(\d+)", str(lab))
        return (int(m.group(1)) if m else 10 ** 6, str(lab))
    return sorted(labels, key=key)


def block_aligned(work: PathLike) -> bool:
    """0.99.28: the block has finished its alignment (``colmap/run_done.json``)."""
    return (Path(work) / "colmap" / "run_done.json").is_file()



def read_wait_align(path: Optional[PathLike]) -> Tuple[Optional[float], List[str]]:
    """1.0.9: the file of ``--wait-align``: one block per line, by the block folder's name after its sol
    (``van_zyl_overlook``, ``chal_rocks_large_zcam``), ``#`` comments; ``after: <ISO time>`` (default: the file's own
    time) - the time the alignment of these blocks was started.  (None, []) without the file."""
    import datetime as _dt
    if not path or not Path(path).is_file():
        return None, []
    after, names = Path(path).stat().st_mtime, []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.lower().startswith("after:"):
            try:
                after = _dt.datetime.fromisoformat(line.split(":", 1)[1].strip()).timestamp()
            except ValueError:
                pass
            continue
        names.append(line)
    return after, names


def waiting_for_align(runs: Sequence[Dict[str, Any]], path: Optional[PathLike]) -> List[Tuple[Dict[str, Any], str]]:
    """1.0.9 (Christian, 30 Nov 2026: "Skip the stations being aligned and come back to them later"): the stations whose
    block is in the ``--wait-align`` file and has not finished an alignment since its ``after`` time
    (``colmap/run_done.json`` older or missing).  A later pass (the launcher's loop) makes them once it has."""
    import re as _re
    after, names = read_wait_align(path)
    if not names:
        return []
    out = []
    for r in runs:
        folder = Path(r["work"]).name
        m = _re.match(r"^mars2020_sol_\d{4}_(.+)$", folder)
        if not m or m.group(1) not in names:
            continue
        done = Path(r["work"]) / "colmap" / "run_done.json"
        if not done.is_file() or done.stat().st_mtime < after:
            out.append((r, f"its block {folder} is queued for an alignment (--wait-align) and has not finished it yet"))
    return out

def block_busy(work: PathLike) -> Optional[int]:
    """1.0.1: the pid of a run of the block that is going on (its ``mppp_status.json`` alive), else None.  A block
    being processed or aligned again keeps the ``run_done.json`` of the run before while its images, masks and model
    are rewritten; a station made from it then would mix the two."""
    from ..runner import STATUS_FILE as RUN_STATUS, read_status
    cur = read_status(Path(work) / RUN_STATUS)
    return int(cur.get("pid") or 0) if cur and cur.get("alive") else None


def plan(cfg: Dict[str, Any], root: PathLike, out_root: Optional[PathLike] = None, labels: Optional[Sequence[str]] = None,
         steps: Sequence[str] = STEPS, variants: Optional[Sequence[str]] = None, ods_width: Optional[int] = None,
         rover_surface: bool = False, station_mesh: Union[bool, str] = False,
         companions: Optional[Dict[str, str]] = None, block_cameras: Optional[str] = None,
         terrain: Optional[str] = None, only_named: bool = False) -> List[Dict[str, Any]]:
    """The runs, in order: one entry per station with its block, its output folder and the commands (argv lists of
    ``python -m rover_photogrammetry``), grouped by variant.  ``only_named`` (1.2.1.dev19): ``labels`` and no other station, whatever
    ``companions`` holds."""
    root = Path(root)
    out_root = Path(out_root) if out_root else root / cfg.get("out", "single_sites")
    from .station import station_key
    by_key: Dict[str, List[str]] = {}                           # 0.97.14: Sol0052_S003D2046 still names Sol0052_Sol0052_S003D2046
    for lab, st_ in cfg["stations"].items():                    # 1.0: S003D2046 and the old Sol0052_S003D2046 name Sol0052
        by_key.setdefault(station_code_of(st_, lab), []).append(lab)
        if st_.get("old_label"):
            by_key.setdefault(str(st_["old_label"]).upper(), []).append(lab)
    todo = []
    for lab in (list(labels) if labels else sol_order([k for k, v in cfg["stations"].items() if not v.get("experimental")])):   # 0.99.46: in sol order (the config's last first from 0.98.3)
        todo += [lab] if lab in cfg["stations"] else by_key.get(str(lab).upper(), by_key.get(station_key(lab).upper(), [lab]))      # 0.98.2: an "experimental"
        #                                                                                       station runs only when named
    if companions:                                              # 0.99.43: a Mastcam-Z version right after its Navcam station
        mine = {companions[t] for t in todo if t in companions}     # the versions whose Navcam station runs too
        # 1.2.1.dev19 (25 Dec 2026): a run that named a Navcam and a Mastcam-Z station took the Mastcam-Z version of every Navcam
        # station named as well; an upload of the approved stations would have made ones public that nobody had approved
        allowed = set(todo) if only_named else set(companions.values())
        out_: List[str] = []
        for lab in todo:
            if lab in mine:
                continue
            out_.append(lab)
            if companions.get(lab) in allowed and companions[lab] in cfg["stations"]:
                out_.append(companions[lab])
        todo = list(dict.fromkeys(out_))
    # 0.99.51 (Christian, 20 Nov 2026, Sol0362_S011D0108: "many spikes and sky floaters"): a station marked "no_navcam" -
    # its Navcam frames are no 360 (Sol 362: four pairs) - is not made itself; its Mastcam-Z version still is
    todo = [lab for lab in todo if not (cfg["stations"].get(lab) or {}).get("no_navcam")]
    bc = block_cameras or cfg.get("block_cameras")              # 0.99.43: the block's cloud from these families (NFR)
    unknown = [lab for lab in todo if lab not in cfg["stations"]]
    if unknown:
        raise KeyError(f"not in the config: {unknown} (there: {sorted(cfg['stations'])})")
    runs = []
    navcam_of = {z: n for n, z in (companions or {}).items()}   # 1.0.6: a Mastcam-Z version's Navcam station
    for lab in todo:
        st = cfg["stations"][lab]
        work = block_folder(st, root)
        vs = [v for v in (variants or st.get("variants") or cfg.get("variants") or VARIANTS)]
        frames = frames_between(dict(st.get("frames") or {}), work, lab)     # 1.0.9: "from ... through ..."
        ctx = [n if str(n).lower().endswith(".png") else f"{n}.png" for n in (st.get("context") or [])]
        ctx = context_in_block(ctx, work, lab)       # 1.0.8: only frames of the station's own block
        fa = frame_args(frames)
        if ctx:                                     # 0.97.15: context frames (another place or sol) - in the dense step
            fa += ["--add-images", *ctx]            # for the terrain (0.97.19: rpp dense --add-images, so a station
            #                                         chosen by --scale or --sequence can have context frames too)
        fa = fa + [str(x) for x in (cfg.get("dense_args") or []) + (st.get("dense_args") or [])]
        near = st.get("nearby_m", cfg.get("nearby_m"))          # 0.97.0: the neighbors' frames constrain the ground
        reg = None
        if terrain == "regular":                                # 1.0.5: the block's terrain, of a large block only a part
            reg = regular_terrain(st, lab, work, bc)
        bt = block_terrain(dict(st, terrain="block" if terrain == "regular" else terrain) if terrain else st, cfg)     # 0.99.43: --terrain for the run
        block = bt is not None                                       # 0.98.14 (Christian, 15 Nov 2026: "for rockytop use a
        #   model made from the full ncam block alignment"): the terrain from every Navcam frame of the block - one
        #   cloud (colmap/dense_block_N) shared by the block's stations; the panorama still from the station's frames
        if block:
            fa = frame_args(frames) + [str(x) for x in (cfg.get("dense_args") or []) + (st.get("dense_args") or [])] + ["--whole-block"]
            if reg:                                             # 1.0.5: patterns over the block's frames
                fa += (["--block-cameras", str(bc)] if bc else []) + ["--block-name", reg[0], "--block-images", *reg[1]]
            elif bt[0]:
                fa += ["--block-name", bt[0], "--block-images", *bt[1]]
            elif bc:
                fa += ["--block-cameras", str(bc)]
            near = None
        elif near:
            fa += ["--nearby-m", f"{float(near):g}"]
        base = Path(out_root) / lab
        cmds: List[Dict[str, Any]] = []
        if "dense" in steps:
            cmds.append({"variant": "masked", "step": "dense",
                         "argv": ["dense", str(work), "--station", st["station"], *fa, "--prepare", "--stereo", "--fusion"]})
            # 0.97.0: no second fusion with the rover kept - the rover-shown mesh is the terrain of the rover-masked
            # cloud with the Perseverance model on it (rpp mesh --rover; --rover-cloud is the 0.96 way)
        for v in vs:
            out = base if v == "masked" else base / "with_rover"
            extra = ["--rover"] if v == "rover" else ["--mask-rover"]    # 0.96.1: the rover shown by default
            for step in ("mesh", "depthmaps", "ods"):
                if step not in steps:
                    continue
                argv = [step, str(work), "--station", st["station"], *extra, "--out", str(out)]
                if step == "mesh" and vs.index(v) > 0 and "mesh" in steps:     # 0.97.0: the terrain mesh is built once,
                    first = vs[0]                                               # by the variant that runs first
                    argv += ["--terrain-from", str(base if first == "masked" else base / "with_rover")]
                if step == "depthmaps":
                    # 0.97.14 (Christian, 13 Nov 2026: "Maps for one variant only. Only run for the terrain. render
                    # depth and normals without photometry products by default"): the per-image maps took a fifth
                    # (Van Zyl) to a half (Taylorfjellet, full-resolution frames) of a station's run
                    if v not in (st.get("depthmaps_variants") or cfg.get("depthmaps_variants") or DEPTHMAPS_VARIANTS):
                        continue
                    if st.get("photometry", cfg.get("photometry", False)):
                        # 1.0.9 (Christian, 30 Nov 2026: "turn on by default rendering the photometric bands for the
                        # primary ecam images"): on in the config; the maps of the station's own frames where the
                        # config names them (not its context frames), and its front Hazcams (--add-cameras F)
                        argv.append("--photometry")
                        if frames.get("images") and not is_zcam_station(st):
                            argv += ["--images", *frames["images"]]
                if step == "ods" and ctx:
                    argv += ["--context-images", *ctx]
                if step == "ods" and st.get("ods_exclude"):   # 10 Nov: pairs left out of the panorama
                    argv += ["--exclude", *[str(x) for x in st["ods_exclude"]]]
                if step == "ods":                    # 0.97.0: one 16-to-8-bit scaling for both variants of a station
                    argv += ["--tone-levels", str(base / TONE_FILE)]
                    from .ods import ods_prefix          # 0.97.14: the files carry the station's code of the list
                    argv += ["--prefix", ods_prefix(lab, rover=v == "rover")]
                    nm = mark_name(st)                   # 0.97.7: the name for the mark at the nadir; 0.97.17: the
                    #                                      block's name without its size word
                    if nm:
                        argv += ["--site-name", str(nm)]
                if step == "mesh" and block:                 # the block's cloud, not an older one of the station alone
                    ws_name = block_workspace(reg[0]) if reg else block_workspace(bt[0], None if bt[0] else bc)
                    argv += ["--points", str(Path(work) / "colmap" / ws_name / "fused.ply")]
                if step == "mesh" and (near or block):
                    argv += ["--keep-under-rover", f"{float(st.get('keep_under_rover_m', cfg.get('keep_under_rover_m', 0.25))):g}"]
                argv += [str(x) for x in (cfg.get(f"{step}_args") or [])]      # 0.96.1: for every station
                argv += [str(x) for x in st.get(f"{step}_args", [])]
                if step == "ods" and ods_width:      # after the config's arguments: the last --width counts
                    argv += ["--width", str(int(ods_width))]
                if step == "ods" and rover_surface and v == "rover":     # 0.98.2 (experimental): the panorama from the
                    argv += ["--eyes", "left", "right", "center"]        # pivot too, for rover_photogrammetry.ibr.rover_surface
                if step == "ods" and station_mesh:       # 0.99.26: each variant's part of the station mesh
                    argv += ["--station-mesh-only" if station_mesh == "only" else "--station-mesh"]
                    if v == "rover" and is_zcam_station(st):     # 1.0.6: its rover is the Navcam run's
                        nav = navcam_of.get(lab) or next((k for k, o in cfg["stations"].items() if k != lab
                                                          and not is_zcam_station(o) and o.get("station") == st.get("station")), None)
                        if nav:
                            argv += ["--rover-part-from", str(Path(out_root) / nav / "with_rover")]
                if step == "ods":                    # 25 Dec 2026: the views the block's alignment dropped (rover_photogrammetry.ibr.placed)
                    from .placed import ods_argv
                    argv = ods_argv(argv, lab, st)
                cmds.append({"variant": v, "step": step, "argv": argv})
        runs.append({"label": lab, "code": station_code_of(st, lab), "old_label": st.get("old_label"),
                     "work": str(work), "out": str(base), "note": st.get("note", ""), "variants": vs,
                     "terrain_part": reg[2] if reg else None, "commands": cmds})
    return runs


STEP_OUTPUT = {"mesh": "mesh.ply", "depthmaps": "maps_report.md", "ods": "ods.json"}
STATUS_FILE = "single_sites_status.json"
INSTANCE: Dict[str, Optional[str]] = {"name": None}   # 0.99.50: --instance - its own status file (two runs at once)


NOT_IN_CODE_KEY = ("single_sites.py", "web.py", "hf.py", "sketchfab.py",   # the runner and the publishing (panos.json, Hugging Face, Sketchfab)
                   "station_mesh.py",                         # 1.0.5: the full 3D model has its own stamp (model_code)
                   "shell.py", "model_check.py", "sky.py", "wall_sources.py",    # 1.0.7: made from finished products, with their own stamps
                   "rover_fit.py", "station_table.py",                            # 1.0.9: the rover's placement, stamped with the rover part (rover_current)
                   "image_checks.py",                                             # 1.1.3: checks of finished products (the model check's)
                   "surface_checks.py",                                           # ... and this one, of the finished 3D model (out since 1.2.1.dev20)
                   "stations_file.py",                                            # 1.1.5.dev24: the viewer's mars2020_stations.json
                   "one_surface.py",                                              # 1.2.1: the model put together as one surface (from finished products)
                   "placed.py",                                                   # 25 Dec 2026: dropped frames placed; its version is in the step's command
                   "compact.py",                                                  # 27 Dec 2026: the viewer's small copies of finished 3D files
                   "ledge.py",                                                    # 1.2.1.dev9: the model's colors behind a ledge
                   "orbital_horizon.py", "skyline.py", "gates.py",               # 1.2.1: the skyline and the checks of finished products (no step uses them)
                   "same_place.py",                                               # 27 Dec 2026: land that another station of the same place lends the skyline
                   "review.py")                                                  # 1.2.1: a failed station waits, its last good version stays public

# 1.0.5: the code of these hashes makes the same meshes, maps and panoramas as the code of the hash they name, so a
# station made by that one stands.  {this code's hash (code_hash()): the earlier key its records carry}.
#   1.0.5 against 1.0.4 (9360937dcbf555b7): only the full 3D model changed - rover_photogrammetry/ibr/station_mesh.py, now out of the
#   hash, and in rover_photogrammetry/ibr/ods.py the lines of the model made alone (--station-mesh-only: the panorama's sky read from
#   its file, the color skins written).  The stations of the night of 21 Nov get their models again, nothing else.
SAME_PRODUCTS: Dict[str, str] = {
    "4f8e7d4b53eb5c2e": "9360937dcbf555b7",
    # 1.0.9 against bundle r (86bf5540ef1bc875): rover_photogrammetry/ibr/rover_model.py takes the refined rover model and a station's
    # wheel moves, and rover_photogrammetry/ibr/cli.py takes the rover model again for a panorama whose rover was placed (rover_fit.json).
    # The panoramas and meshes stand (the rover in the rover-shown panoramas is NASA's model at the label
    # placement until a station is made again); the rover part of the full 3D model is made again by its own stamp
    # (rover_current).
    "a7496ceaf3cd36a6": "86bf5540ef1bc875",
    # bundle t: rover_photogrammetry/ibr/ods.py colors the rover from one frame per place (ROVER_ONE_FRAME_POWER) and rover_model.py
    # is back on NASA's model.  The panoramas stand again (a rover-shown panorama gets the sharper deck when its
    # station is made again); the rover part is made again by its stamp.
    "6aeb1bf4b49bba00": "86bf5540ef1bc875",
    # bundle u: rover_photogrammetry/ibr/station.py puts the pivot on the mast's axis from the primary frames (rule 2).  A station whose
    # panorama is of the older rule is rendered again by the finishing pass (pivot_stale), its mesh stands.
    "530e95caaa73ea57": "86bf5540ef1bc875",
    # 1.1.2 z83 against z82 (9dd81a53ad046ba4): rover_photogrammetry/ibr/sky_model.py reads RPP_SKY_MODEL through rover_photogrammetry.env only and loses
    # two unused names, rover_photogrammetry/ibr/rover_swap.py an unused import, rover_photogrammetry/ibr/frame_views.py and lr_sway.py the unused imports
    # main had (CI).  The same meshes, maps and panoramas: the stations z82 made stand.
    "f84c6068e5ceb209": "9dd81a53ad046ba4",
    # 1.1.2 z110 against z109 (ff461e58f51c8aee): the prune of switches whose removal provably changes nothing -
    # rover_photogrammetry/ibr/mesh.py loses FLAT_EXTENSION (off since 0.99.20; the apron only for a caller's apron_to_m, which the
    # station run never passes) with FILL_APRON_TO_M, TIDY_SAME_PIECE (off since 1.0.4: "other | (False & ...)") with
    # its _MIN_M, TIDY_DROP_FILL (off: its block never ran); rover_photogrammetry/ibr/ods.py loses RANGE_MERGE (off since 0.97.13: the
    # merge was None and is None).  The same meshes, maps and panoramas: the stations z109 made stand.
    "8a7b1027b2efeb9f": "ff461e58f51c8aee",
    # 1.1.3.dev10 (bundles j, k) against bundle i (e9ee0e40e9f43385): rover_photogrammetry/ibr/surface_checks.py is new (a check of
    # finished products), rover_photogrammetry/ibr/rover_model.py poses the arm by its joints only when a station's rover placement asks
    # (rover_fit, stamped with the rover part), rover_photogrammetry/ibr/cli.py adds the named frames of another site index taken at the
    # station's place - other frames for OEB's Sol0011_Z34 alone, which is made again by name (--remake Sol0011_Z34).
    # The same meshes, maps and panoramas everywhere else: the stations bundle i made stand.  (The full 3D model and the
    # sky have their own stamps: every station's model is made again, its views are toned again - SKY_VERSION 5.)
    "26c3446e1726a954": "e9ee0e40e9f43385",
    # 1.1.3.dev14 (bundle p; dev12 was 808e44d16db7f335, dev13 4ebf0d189307d078): rover_photogrammetry/ibr/sky_model.py brings the frames to the cleaned sky before they come back over far
    # land (GAIN: the second skyline over a far ridge).  The meshes and maps are the same; a panorama differs in the
    # strip over its far land: rendered again once by ODS_STAMP (dev15), 20-45 minutes a station.
    "dd72a34dfaa14919": "e9ee0e40e9f43385",
    # 1.2.1.dev6 against 1.2.0 (a9be52d4eeb26c18): rover_photogrammetry/ibr/orbital_horizon.py is no longer in the hash.  No step of a station
    # uses it (the skyline of the display step and the checks do), so the same meshes, maps and panoramas.
    "8cbebceff3501d68": "a9be52d4eeb26c18",
    # 1.2.1.dev20 against 1.2.0: rover_photogrammetry/ibr/surface_checks.py is no longer in it either: the model check asks it of the finished 3D model
    "124f0cd8e2d0ca21": "a9be52d4eeb26c18",
    # (1.0.9, 29 Nov: no entry for the cleaned cloud - rover_photogrammetry/ibr/mesh.py drops the points of one place, so the meshes
    # and everything after them change; the finishing pass makes each station again whole, mesh_unclean)
}


def code_key() -> str:
    """The key of the code the steps run: :func:`code_hash`, or the earlier key it is known to make the same products
    as (:data:`SAME_PRODUCTS`)."""
    h = code_hash()
    return SAME_PRODUCTS.get(h, h)


def code_hash() -> str:
    """A hash of the code the steps run (the ``rover_photogrammetry.ibr`` sources and the dense step's): a step is made again when it
    changes, not on every version number.  Not in it: this module and the publishing ones (:data:`NOT_IN_CODE_KEY`,
    0.99.36: a change to the viewer's list no longer makes the meshes and panoramas again) and, from 1.0.5, the full
    3D model's module, which stamps its own products (:func:`rover_photogrammetry.ibr.station_mesh.model_code`)."""
    import hashlib
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    # 1.0.1: and what turns a product into a frame's values - the image, radiometry and Sun modules and the opacity
    # table (a change there used to leave every panorama as it was)
    more = [here.parent / n for n in ("image.py", "radiometry.py", "sun.py")] + sorted((here.parent / "data").glob("*taus*.csv"))
    more += [here.parent / "data" / "terrain_sky_model.npz"]     # 1.0.9: the sky model (rover_photogrammetry.ibr.sky_model)
    for f in sorted(here.glob("*.py")) + [here.parent / "sfm" / "dense.py"] + more:
        if f.is_file() and f.name not in NOT_IN_CODE_KEY:
            h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n").replace(b"rover_photogrammetry", b"rpp"))    # 1.2.2: as under the old name
    return h.hexdigest()[:16]


# 1.1.4.dev22 (Christian, 14 Dec 2026: speed up RPV "without making anything worse"): a step records the code it ran
# (rover_photogrammetry.code_trace) and is keyed on that code alone; a change elsewhere - a comment, a function the step never ran, an
# unused constant - no longer makes it again.  A record without its trace (made before dev22) is keyed on code_key()
# as before, so each station is made once more and then keeps its trace.  Off: TRACE_KEYS = False.
TRACE_KEYS = True


def _key_files():
    """(the package paths left out of a traced key, the data files in it) - the same as :func:`code_hash`'s."""
    here = Path(__file__).resolve().parent
    data = sorted((here.parent / "data").glob("*taus*.csv")) + [here.parent / "data" / "terrain_sky_model.npz"]
    return [f"ibr/{n}" for n in NOT_IN_CODE_KEY], data


def traced_code(rec: Dict[str, Any]) -> Optional[str]:
    """The code key of a step record made with a trace (``"t:"`` + :func:`rover_photogrammetry.code_trace.trace_key` of the code it
    ran, from the current sources), or None for a record without one."""
    tr = rec.get("traced") if isinstance(rec, dict) else None
    if not (TRACE_KEYS and tr and tr.get("files")):
        return None
    from ..code_trace import trace_key
    ex, data = _key_files()
    return "t:" + trace_key(tr, exclude=ex, data_files=data)


def step_code(vout: PathLike, step: str, code: str) -> str:
    """The code part of a step's key: from its record's trace when it has one, else ``code`` (:func:`code_key`); a
    trace that cannot be keyed makes the step again (the key of nothing)."""
    try:
        return traced_code(_read(step_record(vout, step))) or code
    except Exception:                                            # noqa: BLE001 - made again
        return "t:unreadable"


def block_stamp(work: PathLike) -> str:
    """1.0.1: what a station's products take from its block beside the cloud - the aligned model
    (:func:`rover_photogrammetry.sfm.dense.model_stamp`) and the radiometric settings (:func:`rover_photogrammetry.ibr.linear16.radiometry_key`).  In
    every step's key (:func:`step_key`): a block aligned again, or other brightness settings, make the station's
    mesh, maps and panoramas again."""
    from types import SimpleNamespace
    from ..sfm.dense import model_stamp
    from .linear16 import block_config, radiometry_key
    root = Path(work) / "colmap"
    model = None
    for d in (root / "gui_native" / "sparse", root / "sparse" / "cahv_ba"):
        model = model_stamp(d)
        if model:
            break
    try:
        rad = radiometry_key(block_config(SimpleNamespace(root=root, settings={})))
    except Exception:                                            # noqa: BLE001 - a block without its settings file
        rad = None
    return f"model:{model}|radiometry:{rad}"


# 1.1.3.dev15 (Christian, 10 Dec 2026: the short lists, then a full remake, after the direct surface and the sky fixes):
# both fixes are in the render (rover_photogrammetry.ibr.sky_model.restore) and in the full 3D model, neither in the mesh or the depth
# maps.  This text is part of the panorama step's key alone: every station's panoramas and model are made again once,
# its mesh and depth maps stand.  Change the text to render every panorama again.
ODS_STAMP = "render 1.1.3.dev15: the frames brought to the cleaned sky (sky_model.GAIN), same-place frames"


def step_key(argv: Sequence[str], before: str, code: str, inputs: Sequence[PathLike] = (), block: str = "") -> str:
    """The identity of one step's run: its command, the code, the step before it (``before``: that step's key), the
    size and time of the files it reads (the fused cloud for the mesh) and, since 1.0.1, the block's model and
    radiometric settings (``block``: :func:`block_stamp`)."""
    import hashlib
    parts = [code, before, *map(str, argv)] + ([block] if block else [])
    for f in inputs:
        f = Path(f)
        parts.append(f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" if f.is_file() else f"{f.name}:-")
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16]


def step_record(out: PathLike, step: str) -> Path:
    return Path(out) / f"step_{step}.json"


def step_done(out: PathLike, step: str, key: str) -> bool:
    """True when ``step`` already ran in ``out`` with this key, ended with exit 0 and its product is still there."""
    f = step_record(out, step)
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return rec.get("key") == key and rec.get("exit") == 0 and (Path(out) / STEP_OUTPUT[step]).is_file()


def station_done(run: Dict[str, Any]) -> bool:
    """0.99.47: True when every variant of this planned station has its panorama from a good run in its output folder
    (``step_ods.json`` with exit 0 and ``ods.json``) - 0.99.51: made by this code (:func:`code_key`; 0.99.47-0.99.50:
    by any code, then by 0.99 or newer)."""
    base = Path(run["out"])
    if not run.get("variants") or not any(c["step"] == "ods" for c in run.get("commands", [])):
        return False
    for v in run["variants"]:
        vout = base / ("with_rover" if v == "rover" else "")
        try:
            rec = json.loads(step_record(vout, "ods").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if rec.get("exit") != 0 or not (vout / STEP_OUTPUT["ods"]).is_file():
            return False
        try:
            now_ = traced_code(rec) or _CODE_NOW()
        except Exception:                                  # noqa: BLE001 - not done
            return False
        if rec.get("code") != now_:                        # 0.99.51 (Christian, 20 Nov 2026: "every site gets remade
            return False                                   # from the fusion up if it wasn't generated on the same code")
        if rec.get("block") and run.get("work"):           # 1.0.1: nor on another alignment or other brightness (a
            try:                                           # record of 1.0.1 has the block's stamp; one of before has
                if rec["block"] != block_stamp(run["work"]):   # another code key and is not done anyway)
                    return False
            except Exception:                              # noqa: BLE001 - the block cannot be read: not done
                return False
        if _wants_model(run, v) and model_stale(vout, v):  # 1.0.5: nor with a full 3D model of other code
            return False
    return True


def steps_made(run: Dict[str, Any]) -> bool:
    """1.0.5: True when every step of this planned station after the cloud ran with exactly these commands (the keys
    :func:`run_all` would give them: the command, the code, the step before, the cloud's file, the block's stamp) and
    ended well, and the full 3D model is of this code - stricter than :func:`station_done`, which asks only for a
    panorama of this code (whatever the terrain it was made from)."""
    if not station_done(run):
        return False
    base, work_ = Path(run["out"]), Path(run["work"])
    code = code_key()
    stamp = block_stamp(work_)
    keys: Dict[str, str] = {}
    ods_keys: List[str] = []
    for c in run["commands"]:
        v, step = c["variant"], c["step"]
        if step == "dense":
            continue
        vout = base / ("with_rover" if v == "rover" else "")
        clouds = sorted((work_ / "colmap").glob(f"dense_{run.get('code') or station_key(run['label'])}*/fused.ply")) if step == "mesh" else []
        if step == "mesh" and "--points" in c["argv"]:
            clouds = [Path(c["argv"][c["argv"].index("--points") + 1])]
        tf = c["argv"][c["argv"].index("--terrain-from") + 1] if "--terrain-from" in c["argv"] else None
        before = keys.get(v, "") + (json.dumps(_read(step_record(tf, "mesh")).get("key")) if tf else "")
        if step == "ods":
            before += "".join(ods_keys) + ODS_STAMP
        key = step_key(c["argv"], before, step_code(vout, step, code), clouds, block=stamp)
        keys[v] = key
        if step == "ods":
            ods_keys.append(key)
        if not step_done(vout, step, key):
            return False
    return True


def _wants_model(run: Dict[str, Any], variant: str) -> bool:
    return any(c["step"] == "ods" and c["variant"] == variant and "--station-mesh" in c["argv"] for c in run.get("commands", []))


def model_stale(vout: PathLike, variant: str) -> bool:
    """1.0.5: True when the full 3D model's part of this variant (the terrain of the run without the rover, the rover
    of the run with it) is not there or was made by other code (:func:`rover_photogrammetry.ibr.station_mesh.model_code`)."""
    from . import station_mesh as SM
    kinds = ("rover",) if variant == "rover" else (("scape", "terrain") if SM.SCAPE else ("terrain",))
    if not SM.model_current(vout, kinds):
        return True
    return variant == "rover" and not rover_current(vout)


ROVER_STAMP_KEY = "rover_model"


def rover_current(vout: PathLike) -> bool:
    """1.0.9 (Christian, 28 Nov 2026: "Implement 1 through 4" of the rover model study): the rover part in ``vout``
    was made from the rover model, its refinements and its placement of this code (:func:`rover_photogrammetry.ibr.rover_fit.
    model_stamp`, written into the part's record after the model step) - else it is made again (the rover part only:
    the placement on the station's own frames first, then its texture from them)."""
    from .rover_fit import model_stamp
    from .station_mesh import PART
    recs = list(Path(vout).glob(f"*_{PART['rover']}.json"))
    return bool(recs) and all(_read(j).get(ROVER_STAMP_KEY) == model_stamp() for j in recs)


def stamp_rover(vout: PathLike, fit: Optional[Dict[str, Any]] = None) -> int:
    """Write this code's rover stamp (and the placement's summary) into the rover part records in ``vout``."""
    from .rover_fit import model_stamp
    from .station_mesh import PART
    n = 0
    for j in Path(vout).glob(f"*_{PART['rover']}.json"):
        rec = _read(j)
        if not rec:
            continue
        rec[ROVER_STAMP_KEY] = model_stamp()
        if fit:
            rec["rover_fit"] = {k: fit.get(k) for k in ("result", "points", "placement", "wheels", "vf_check", "frames_flagged")}
        j.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        n += 1
    return n


def _rover_places(c: Dict[str, Any], v: str) -> bool:
    """The command is a rover-shown panorama or model that makes its own rover part: not a Mastcam-Z version that
    copies its Navcam station's.  1.0.9: a Mastcam-Z version whose Navcam station is not made (``"no_navcam"``:
    Sol0369_Z34, whose Sol0362 has no 360) has nothing to copy and makes its own - without the stamp its model was
    called stale after every pass, and the station "finished with a failure" (30 Nov 2026)."""
    if not (v == "rover" and c["step"] == "ods" and "--station-mesh" in c["argv"]):
        return False
    if "--rover-part-from" not in c["argv"]:
        return True
    from .station_mesh import PART
    i = c["argv"].index("--rover-part-from") + 1
    return i >= len(c["argv"]) or len(list(Path(c["argv"][i]).glob(f"*_{PART['rover']}.json"))) != 1


def place_rover(c: Dict[str, Any], vout: PathLike, log_fh, fitter=None) -> Optional[Dict[str, Any]]:
    """1.0.9: the rover placed on the station's own frames before its model is made (``fitter``, by default
    :data:`ROVER_FIT_RUNNER`; a folder without the mesh step's rover pose is left alone).  The fit's record, or None."""
    from .rover_deck import DECK_JSON
    if not (Path(vout) / DECK_JSON).is_file() or len(c["argv"]) < 2:
        return None
    rc = (fitter or ROVER_FIT_RUNNER)([c["argv"][1], "--out", str(vout)], log_fh)        # argv: ["ods", <block>, ...]
    fit = _read(Path(vout) / "rover_fit.json") if rc == 0 else None
    print(f"######## the rover placed on the station's frames - {(fit or {}).get('result', 'fit failed, the label placement kept')}", flush=True)
    return fit


def _rover_fit_run(argv: List[str], log_fh) -> int:
    """``python -m rover_photogrammetry.ibr.rover_fit <argv>`` with its output to the console and the log."""
    cmd = [sys.executable, "-m", "rover_photogrammetry.ibr.rover_fit", *argv]
    log_fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')}  {' '.join(cmd)}\n")
    log_fh.flush()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        log_fh.write(line)
        log_fh.flush()
    p.wait()
    log_fh.write(f"===== exit {p.returncode}\n")
    log_fh.flush()
    return int(p.returncode)


ROVER_FIT_RUNNER = _rover_fit_run        # tests put their own here


def _CODE_NOW() -> str:
    if not _CODE_CACHE:
        _CODE_CACHE.append(code_key())
    return _CODE_CACHE[0]


_CODE_CACHE: List[str] = []


V0P99_DATE = "2026-11-16"          # 0.99.0 (the rename to RPP); a record without its version is dated instead


def _rpp_version() -> str:
    from .. import __version__
    return __version__


def _made_by_0p99(rec: Dict[str, Any]) -> bool:
    """0.99.50 (Christian, 20 Nov 2026: "skipping any that has ran on v0p99 or newer"): the step record is from RPP
    0.99 or newer - its "rpp" (since 0.99.50), else its "finished" date on or after 0.99.0's."""
    v = rec.get("rpp")
    if v:
        try:
            return tuple(int(x) for x in str(v).split(".")[:2]) >= (0, 99)
        except ValueError:
            return False
    return str(rec.get("finished") or "") >= V0P99_DATE


def has_16bit(run: Dict[str, Any]) -> bool:
    """0.99.50: every variant of the station has its 16-bit eye panoramas - what --recolor starts from."""
    base = Path(run["out"])
    vs = run.get("variants") or []
    return bool(vs) and all(any((base / ("with_rover" if v == "rover" else "")).glob("*ods_right_16.png")) for v in vs)


BUSY_S = 900                       # 0.99.50: a station whose log changed this recently is being made by another run


def busy_elsewhere(run: Dict[str, Any], mine: Sequence[str] = ()) -> bool:
    """0.99.50 (Christian, 20 Nov 2026: "run rockytop and others in parallel with the present rpv_products"): another
    run is making this station - its ``single_site_log.txt`` was written in the last :data:`BUSY_S` seconds and this
    run did not start it."""
    if run["label"] in mine:
        return False
    f = Path(run["out"]) / "single_site_log.txt"
    try:
        return time.time() - f.stat().st_mtime < BUSY_S
    except OSError:
        return False


FIRST_ALIAS = {"oeb": "butler_landing", "octavia_e_butler": "butler_landing"}   # --first oeb: the landing site's block


def run_order(runs: List[Dict[str, Any]], pairs: Optional[Dict[str, str]] = None, first: Sequence[str] = (),
              reverse: bool = False) -> List[Dict[str, Any]]:
    """0.99.50 (Christian, 20 Nov 2026: "always runs rockytop first and then goes to the end of the mission and runs
    in reverse chronological order"): the stations whose block folder holds one of ``first`` (in sol order), then the
    others by sol - the latest first with ``reverse``; a Mastcam-Z version stays right after its Navcam station."""
    import re
    anchor = {z: n for n, z in (pairs or {}).items()}
    names = [FIRST_ALIAS.get(str(f).lower(), str(f).lower()) for f in first]

    def sol(lab):
        m = re.match(r"^Sol(\d+)", str(lab))
        return int(m.group(1)) if m else 10 ** 6

    def key(r):
        a_ = anchor.get(r["label"], r["label"])
        own = next((x for x in runs if x["label"] == a_), r)
        nm = Path(own["work"]).name.lower()                  # 1.0.3: the names of ``first`` in the order given
        grp = next((i for i, f in enumerate(names) if f in nm), len(names))
        s_ = sol(a_)
        return (grp, s_ if grp < len(names) or not reverse else -s_, a_, r["label"] != a_)
    return sorted(runs, key=key)


_NAMES_CACHE: Dict[str, Tuple[float, List[str]]] = {}


def _block_names(work: Path) -> List[str]:
    f = Path(work) / "colmap" / "project.json"
    try:
        m = f.stat().st_mtime
    except OSError:
        return []
    c = _NAMES_CACHE.get(str(f))
    if c and c[0] == m:
        return c[1]
    try:
        names = [r["name"] for r in json.loads(f.read_text(encoding="utf-8")).get("images", [])]
    except (OSError, ValueError, KeyError, TypeError):
        names = []
    _NAMES_CACHE[str(f)] = (m, names)
    return names


def block_with_frames(st: Dict[str, Any], root: PathLike) -> Optional[Path]:
    """0.99.50: the block under ``root`` with the most frames of this station (``N<site><drive>`` of its ``station``
    "site_drive", Navcam frames - Mastcam-Z for a Mastcam-Z station) - for a root without the station's own block: the
    freeze-3 root has only the Mastcam-Z blocks (..._rockytop_zcam, with every Navcam frame), and other folder names
    (..._sol_0768_belva_crater_large_zcam for _sol_0770_).  None when no block has two.
    1.2.1.dev11: the block of the station's own site first, however many frames another one has (Sol1155_Z48, 22 Dec 2026:
    the rover-deck block holds the same Mastcam-Z frames, comes first in the alphabet and has no dense cloud)."""
    import re
    m = re.match(r"^\s*(\d+)_(\d+)\s*$", str(st.get("station") or ""))
    if not m:
        return None
    tok = f"N{int(m.group(1)):03d}{int(m.group(2)):04d}" + ("ZCAM" if is_zcam_station(st) else "NCAM")
    from ..waypoints.sites import parse_work_folder
    best, best_n, best_own = None, 1, False
    try:
        blocks = sorted(p for p in Path(root).iterdir() if (p / "colmap" / "project.json").is_file())
    except OSError:
        return None
    for b in blocks:
        n = sum(1 for x in _block_names(b) if tok in x)
        own = n > 1 and bool(st.get("site")) and parse_work_folder(b)[0] == st["site"]
        if best_own and not own:
            continue
        if (own and not best_own) or n > best_n or (n == best_n and best is not None and block_aligned(b) and not block_aligned(best)):
            best, best_n, best_own = b, n, own
    return best


def _status(out_root: Path, **kw) -> None:
    """``single_sites_status.json`` in the output root: what is running now (station, variant, step, since when) and
    what is done - so the run can be read without asking (written whole each time)."""
    try:
        name = STATUS_FILE if not INSTANCE["name"] else STATUS_FILE.replace(".json", f"_{INSTANCE['name']}.json")
        (out_root / name).write_text(json.dumps(dict(kw, instance=INSTANCE["name"], updated=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1),
                                            encoding="utf-8")
    except OSError:
        pass


# z110 (Christian, 7 Dec 2026: "rpv process can use more cpu workers. use 12 cores"): the render processes of a station's
# steps (rover_photogrammetry.ibr.parallel, RPP_IBR_WORKERS), set here for every step this runner starts - over the 8 the heavy and main
# launchers set - so that it holds from the next pass without a launcher being changed while it runs.  0: as the
# launcher or the environment says.  (This file is outside the station code key: no station is remade for it.)
RPV_WORKERS = 12


def _step_env() -> Optional[Dict[str, str]]:
    """The environment of a step's process: this one's, with RPP_IBR_WORKERS = :data:`RPV_WORKERS` when that is set."""
    if not RPV_WORKERS:
        return None
    return dict(os.environ, RPP_IBR_WORKERS=str(int(RPV_WORKERS)))


_TRACE_DIR: List[Path] = []           # 1.1.4.dev22: while a step runs, the folder its processes record their code in


def _run(argv: List[str], log_fh) -> int:
    """``python -m rover_photogrammetry <argv>`` with its output to the console and the log (the step records the code it runs in
    ``_TRACE_DIR`` when one is set: 1.1.4.dev22, :mod:`rover_photogrammetry.code_trace`)."""
    trace_dir = _TRACE_DIR[0] if _TRACE_DIR else None
    cmd = [sys.executable, "-m", "rover_photogrammetry", *argv]
    log_fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')}  {' '.join(cmd)}\n")
    log_fh.flush()
    env = _step_env()
    if trace_dir is not None:
        from ..code_trace import ENV
        env = dict(env or os.environ, **{ENV: str(trace_dir)})
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                         env=env)
    for line in p.stdout:
        sys.stdout.write(line)
        log_fh.write(line)
        log_fh.flush()                               # 0.97.0: the log shows where a long step is
    p.wait()
    log_fh.write(f"===== exit {p.returncode}\n")
    log_fh.flush()
    return int(p.returncode)


def _read(f: PathLike) -> Dict[str, Any]:
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _summary_line(run: Dict[str, Any], variant: str, codes: Dict[str, int], mins: Optional[Dict[str, float]] = None) -> str:
    out = Path(run["out"]) / ("with_rover" if variant == "rover" else "")
    mins = mins or {}
    cells = [run["label"], variant, " ".join(f"{k} {v}" + (" (kept)" if k in mins and mins[k] is None else f" ({mins[k]:.0f} min)" if (mins.get(k) or 0) >= 0.5 else "")
                                             for k, v in codes.items()) or "-"]
    try:
        m = json.loads((out / "mesh_report.json").read_text(encoding="utf-8"))
        rings = [r for r in m.get("points_by_ring") or [] if r["points"]]
        cells.append(f"{m.get('points', 0):,} pts to {rings[-1]['ring_m'][1]:g} m" if rings else "-")
        pl = (m.get("scene") or {}).get("plane") or {}
        cells.append(f"{pl.get('tilt_deg', float('nan')):.1f} deg, {pl.get('rms_m', float('nan')):.2f} m rms" if pl else "-")
    except (OSError, ValueError, KeyError):
        cells += ["-", "-"]
    try:
        o = json.loads((out / "ods.json").read_text(encoding="utf-8"))
        c = o["eyes"]["left"]["coverage"]
        cells.append(f"mesh {100 * c['mesh']:.0f} %, plane {100 * c.get('plane', 0):.0f} %, far {100 * c['far']:.0f} %, "
                     f"colored {100 * c['coloured']:.0f} %")
        cells.append("yes" if any(out.glob("*360_3DTD.jpg")) else "no")
    except (OSError, ValueError, KeyError):
        cells += ["-", "-"]
    return "| " + " | ".join(cells) + " |"


class FileLock:
    """0.99.53 (Christian, 20 Nov 2026: "relax the conflict control so that I can run more than one rpv products at once
    as long as they are not working on the same sites at the same time"): an OS lock on one byte of ``path`` - held by
    one process at a time, let go when it ends however it ends (no stale lock to delete)."""

    def __init__(self, path: PathLike):
        self.path, self.fh = Path(path), None

    def acquire(self, blocking: bool = True, poll_s: float = 5.0, what: str = "") -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        if fh.seek(0, 2) == 0:
            fh.write(b"\0"); fh.flush()
        said = False
        while True:
            try:
                fh.seek(0)
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.fh = fh
                return True
            except OSError:
                if not blocking:
                    fh.close()
                    return False
                if not said and what:
                    print(f"single-sites: waiting for {what} (another run holds {self.path})", flush=True)
                    said = True
                time.sleep(poll_s)

    def release(self) -> None:
        if self.fh is None:
            return
        try:
            self.fh.seek(0)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self.fh.close()
        self.fh = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


STATION_LOCK = "station.lock"          # 0.99.53: in a station's output folder while a run makes it
BLOCK_LOCK = "rpp_dense_block.lock"    # ... in a block's colmap folder while a run makes its cloud
PUBLISH_LOCK = "rpp_publish.lock"      # ... in the viewer checkout's .git while a run publishes and uploads
BUSY_SKIPPED: List[str] = []           # the stations of the last run_all another run held


def run_all(runs: List[Dict[str, Any]], out_root: PathLike, squares_only: bool = False, retone: bool = False,
            force: bool = False, after_station=None) -> int:
    """Runs the plan.  0.97.2: a step whose command, code, inputs and upstream steps are those of its last successful
    run in that folder is skipped (``step_<name>.json`` next to its products; ``force`` runs everything); the summary
    has each step's minutes; ``single_sites_status.json`` says what is running."""
    out_root = Path(out_root)
    code = code_key()
    done: List[str] = []
    t_run = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_root.mkdir(parents=True, exist_ok=True)
    prev = out_root / "single_sites_summary.md"
    if prev.is_file():                                         # the run before, for comparison
        shutil.copy2(prev, out_root / "single_sites_summary_previous.md")
    lines = ["# Single-site runs", "", f"{time.strftime('%Y-%m-%d %H:%M')}", "",
             "| station | variant | exit codes (minutes) | fused points | ground plane | panorama (left eye) | square |",
             "|---|---|---|---|---|---|---|"]
    bad = 0
    BUSY_SKIPPED.clear()
    held: Optional[FileLock] = None
    for run in runs:
        base = Path(run["out"])
        base.mkdir(parents=True, exist_ok=True)
        if held is not None:
            held.release()
        held = FileLock(base / STATION_LOCK)               # 0.99.53: one run per station at a time
        if not held.acquire(blocking=False):
            held = None
            BUSY_SKIPPED.append(run["label"])
            print(f"single-sites: {run['label']} skipped - another run is making it (it holds {base / STATION_LOCK})", flush=True)
            continue
        print(f"\n######## {run['label']}: {run['note']}\n######## block {run['work']} -> {base}", flush=True)
        codes: Dict[str, Dict[str, int]] = {v: {} for v in run["variants"]}
        mins: Dict[str, Dict[str, Optional[float]]] = {}
        with open(base / "single_site_log.txt", "a", encoding="utf-8") as fh:
            if retone:
                if (base / TONE_FILE).is_file():
                    (base / TONE_FILE).unlink()          # found again on the first variant, used for both
                for v in run["variants"]:
                    out = base / ("with_rover" if v == "rover" else "")
                    if any(out.glob("*ods_right_16.png")):
                        codes[v]["retone"] = _run(["ods", "-", "--station", "x", "--retone", "--out", str(out),
                                                   "--tone-levels", str(base / TONE_FILE)], fh)
            elif squares_only:
                for v in run["variants"]:
                    out = base / ("with_rover" if v == "rover" else "")
                    if any(out.glob("*ods_right.png")):
                        from .ods import ods_prefix
                        codes[v]["square"] = _run(["ods", "-", "--station", "x", "--stack-only", "--stack-top", "left",
                                                   "--prefix", ods_prefix(run["label"], rover=v == "rover"),
                                                   "--out", str(out)], fh)
            else:
                failed = set()
                ods_ran = False
                ods_keys: List[str] = []                   # the station's ods steps so far: one scaling for its variants
                work_ = Path(run["work"])
                keys: Dict[str, str] = {}                  # the key of the last step of each variant ("" for dense)
                for c in run["commands"]:
                    v, step = c["variant"], c["step"]
                    if v in failed:
                        continue
                    vout = base / ("with_rover" if v == "rover" else "")
                    _status(out_root, started=t_run, station=run["label"], variant=v, step=step,
                            since=time.strftime("%Y-%m-%dT%H:%M:%S"), done=done, stations=[r["label"] for r in runs])
                    t0 = time.time()
                    if step == "dense":                    # its own cache (rpp dense: stereo and fusion records)
                        with_lock = FileLock(work_ / "colmap" / BLOCK_LOCK)      # 0.99.53: one cloud maker per block;
                        with_lock.acquire(what=f"the cloud of {work_.name}")      # the next finds it made
                        try:
                            rc = _run(c["argv"], fh)
                        finally:
                            with_lock.release()
                    else:
                        clouds = sorted((work_ / "colmap").glob(f"dense_{run.get('code') or station_key(run['label'])}*/fused.ply")) if step == "mesh" else []
                        if step == "mesh" and "--points" in c["argv"]:      # 0.98.14: the block's cloud
                            clouds = [Path(c["argv"][c["argv"].index("--points") + 1])]
                        tf = c["argv"][c["argv"].index("--terrain-from") + 1] if "--terrain-from" in c["argv"] else None
                        before = keys.get(v, "") + (json.dumps(_read(step_record(tf, "mesh")).get("key")) if tf else "")
                        if step == "ods":                  # the second variant uses the first one's levels
                            before += "".join(ods_keys) + ODS_STAMP
                        if "stamp" not in run:                # 1.0.1: the block's model and radiometry
                            run["stamp"] = block_stamp(work_)
                        key = step_key(c["argv"], before, step_code(vout, step, code), clouds, block=run["stamp"])
                        keys[v] = key
                        if step == "ods":
                            ods_keys.append(key)
                        if not force and step_done(vout, step, key) and not (step == "ods" and ods_ran):
                            print(f"######## {run['label']} {v}: {step} is up to date - skipped (--force runs it again)", flush=True)
                            codes[v][step] = 0
                            mins.setdefault(v, {})[step] = None
                            if step == "ods" and "--station-mesh" in c["argv"] and model_stale(vout, v):
                                # 1.0.5: the panorama stands; its full 3D model is of other code - the model alone
                                print(f"######## {run['label']} {v}: the full 3D model is made again (its code changed)", flush=True)
                                _status(out_root, started=t_run, station=run["label"], variant=v, step="model",
                                        since=time.strftime("%Y-%m-%dT%H:%M:%S"), done=done, stations=[r["label"] for r in runs])
                                tm = time.time()
                                fit = place_rover(c, vout, fh) if _rover_places(c, v) else None      # 1.0.9
                                rc = _run(["--station-mesh-only" if x == "--station-mesh" else x for x in c["argv"]], fh)
                                codes[v]["model"] = rc
                                if rc == 0 and _rover_places(c, v):
                                    stamp_rover(vout, fit)
                                if rc == 0:                # 1.0.8: its 8-bit textures with the station's display gain
                                    try:
                                        regain_textures(vout)
                                    except Exception as e:     # noqa: BLE001
                                        print(f"######## {run['label']} {v}: the textures kept without the display gain ({e})", flush=True)
                                mins[v]["model"] = (time.time() - tm) / 60
                                done.append(f"{run['label']} {v} model: exit {rc}, {(time.time() - tm) / 60:.1f} min")
                            continue
                        step_record(vout, step).unlink(missing_ok=True)
                        ods_ran = ods_ran or step == "ods"     # the levels are new: the station's next panorama follows
                        if step == "ods" and len(ods_keys) == 1 and (base / TONE_FILE).is_file():
                            (base / TONE_FILE).unlink()    # the levels are found again by the station's first panorama
                        fit = place_rover(c, vout, fh) if _rover_places(c, v) else None      # 1.0.9: before the rover's model
                        trace_dir = Path(tempfile.mkdtemp(prefix="rpp_trace_")) if TRACE_KEYS else None
                        if trace_dir is not None:
                            _TRACE_DIR[:] = [trace_dir]
                        try:
                            rc = _run(c["argv"], fh)
                            traced = None
                            if rc == 0 and trace_dir is not None:       # 1.1.4.dev22: the code it ran
                                try:
                                    from ..code_trace import collect
                                    traced = collect(trace_dir)
                                    if not traced.get("files"):
                                        traced = None       # no trace (Python before 3.12): keyed as before
                                except Exception as e:      # noqa: BLE001 - keyed as before
                                    print(f"######## {run['label']} {v}: no code trace ({type(e).__name__}: {e})", flush=True)
                                    traced = None
                        finally:
                            _TRACE_DIR.clear()
                            if trace_dir is not None:
                                shutil.rmtree(trace_dir, ignore_errors=True)
                        code_rec = code
                        if traced is not None:
                            try:
                                code_rec = traced_code({"traced": traced}) or code
                            except Exception as e:          # noqa: BLE001 - keyed as before
                                print(f"######## {run['label']} {v}: no traced key ({type(e).__name__}: {e})", flush=True)
                                traced, code_rec = None, code
                            key = step_key(c["argv"], before, code_rec, clouds, block=run["stamp"])
                            keys[v] = key
                            if step == "ods":
                                ods_keys[-1] = key
                        if rc == 0 and _rover_places(c, v):
                            stamp_rover(vout, fit)
                        if rc == 0:
                            vout.mkdir(parents=True, exist_ok=True)
                            rec_ = {"key": key, "exit": 0, "argv": c["argv"], "code": code_rec, "block": run.get("stamp"), "rpp": _rpp_version(),
                                    "minutes": round((time.time() - t0) / 60, 2),
                                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
                            if traced is not None:
                                rec_["traced"] = traced
                            step_record(vout, step).write_text(json.dumps(rec_, indent=1), encoding="utf-8")
                    mins.setdefault(v, {})[step] = (time.time() - t0) / 60
                    codes[v][step] = rc
                    done.append(f"{run['label']} {v} {step}: exit {rc}, {(time.time() - t0) / 60:.1f} min")
                    if rc:
                        failed.add(v)
                        if c["step"] == "dense" and v == "masked":
                            failed.update(run["variants"])          # no cloud: nothing downstream can run
                        print(f"######## {run['label']} {v}: {c['step']} failed (exit {rc}) - the rest of this variant skipped")
        work = Path(run["work"])
        for name, dst in (("mppp_dense.json", "dense_workspace.json"), ("mppp_dense_run.json", "dense_run.json")):
            for f in sorted((work / "colmap").glob(f"dense_{run.get('code') or station_key(run['label'])}*/{name}")):
                shutil.copy2(f, base / dst)
        for v in run["variants"]:
            bad += any(codes[v].values())
            lines.append(_summary_line(run, v, codes[v], mins.get(v)))
        if after_station is not None:                    # 0.98.5 (Christian, 14 Nov 2026: "Upload the ods sites as they
            try:                                         # finish processing"): published and uploaded station by station
                _status(out_root, started=t_run, station=run["label"], step="upload", since=time.strftime("%Y-%m-%dT%H:%M:%S"),
                        done=done, stations=[r["label"] for r in runs])
                done.append(f"{run['label']} upload: {after_station(run)}")
            except Exception as e:                       # noqa: BLE001 - the next station still runs
                done.append(f"{run['label']} upload: failed ({e})")
                print(f"######## {run['label']}: publishing failed ({e})", flush=True)
    if held is not None:
        held.release()
    _status(out_root, started=t_run, station=None, step=None, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), done=done,
            stations=[r["label"] for r in runs], failed=int(bad), busy_skipped=list(BUSY_SKIPPED))
    (out_root / "single_sites_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[4:]) + f"\n\nsummary: {out_root / 'single_sites_summary.md'}")
    return 1 if bad else 0


POST_VERSION = 10                # (10, 1.2.1: the full 3D model as one surface, no shell - every station gets the fast pass once; 4, 1.0.9: the shell on the disc; 5: at the far field's distances; 6: the rover's 8192 px picture on the page; 7, 1.1.0: the shell in the full 3D model again; 8: the sky rule of 1 Dec, the shell from the station's own terrain radius; 9 (2 Dec): the standard view's highlight roll-off - DISPLAY_VERSION 4, its textures and 3D files again)
# 1.1.0 (Christian, 1 Dec 2026: "rerun these in two passes: the first does fast processing to improve the looks of the
# 3d assets currently hosted and a second systematically reprocesses each from the block alignments at high quality"):
# --fast with --finish-made is the first - the post steps alone on what each station has (its panoramas, its terrain
# part): no remake of any kind (moved block, old RPP, pivot rule) and no full 3D model made again; post.json says
# "fast".  The second is the normal --finish-made --remake-older pass: every station whose panoramas an older RPP made
# is made again whole from its block.  A later fix to a post step (a POST_VERSION or SKY_VERSION of newer code) reaches
# every station again by the fast pass - the run file starts each round with it - and the remade ones keep their
# remake (--remake-older goes by the RPP of the panoramas, not by the post steps).
FAST_PASS = {"on": False}
# (POST_VERSION: the number of the post steps (post_model): a station finished under another number is finished again)
POST_FILE = "post.json"


def _version_tuple(v: Any) -> Tuple[int, ...]:
    import re
    return tuple(int(x) for x in re.findall(r"\d+", str(v or "0").split("rc")[0].split("dev")[0])[:3]) or (0,)


def _remade_at(run: Dict[str, Any]) -> Optional[str]:
    """1.1.4.dev14: when the station was last made (ISO time): the newest of its remade.json "finished" and its panorama
    steps' "finished" (every variant ended well); None when neither is there."""
    times = [str(_read(Path(run["out"]) / REMADE_FILE).get("finished") or "")]
    if _ods_stamps(run) is not None:                             # every variant's panorama step ended well
        for v in run.get("variants") or []:
            vout = Path(run["out"]) / ("with_rover" if v == "rover" else "")
            times.append(str(_read(step_record(vout, "ods")).get("finished") or ""))
    times = [t for t in times if t and t != "None"]
    return max(times) if times else None


def _ods_stamps(run: Dict[str, Any]) -> Optional[List[str]]:
    """The "finished" times of the station's panorama steps (one a variant), or None when one did not end well."""
    out = []
    for v in run.get("variants") or []:
        vout = Path(run["out"]) / ("with_rover" if v == "rover" else "")
        rec = _read(step_record(vout, "ods"))
        if rec.get("exit") != 0 or not (vout / STEP_OUTPUT["ods"]).is_file():
            return None
        out.append(f"{v}:{rec.get('finished')}:{rec.get('rpp')}")
    return out or None


# 1.0.9: a station whose block frame moved more than this since its panorama is made again whole.  1 m and 0.25 deg
# until 28 Nov, evening (Christian: "Something else must be happening for sol 474"): Sol0474's block (Rockytop) was
# aligned again on 23 Nov, a day after its panorama, mesh and rover pose - 15 mm and 0.08 deg, under the limits.  The
# frames of the new alignment then landed 4-5 mm off on the rover (the fiducials) and doubled its edges; the terrain's
# mesh and depths are as far off.  14 stations stood so (3-22 mm: Sol0461-0502, Sol1615/1618, Sol1883/1889, Sol1947,
# Sol1955, Sol1965/1968, Sol2009, Sol2022).  A station that has not moved shows exactly 0.
MOVED_M, MOVED_DEG = 0.002, 0.01


def station_moved(run: Dict[str, Any]) -> Optional[str]:
    """1.0.9 (Christian, 28 Nov 2026: Taylorfjellet Sol1635 "looks very wrong. the rover itself is away from the
    station"): the station's ``station.json`` (written again with the block's current alignment by every model step)
    against the station its panorama was made with (``ods.json``).  Sol1635 (30 m, 0.29 deg), Sol0361 (64 m) and
    Sol0686 (22 m): their blocks were aligned again after the panoramas, the model step put the old mesh and the
    rover in the new frame.  Such a station is made again whole (:func:`finishing_pass`).  None: it has not moved."""
    import numpy as np
    base = Path(run["out"])
    st, od = _read(base / "station.json"), _read(base / "ods.json").get("station") or {}
    if not st.get("pivot_block_m") or not od.get("pivot_block_m"):
        return None
    now = st["pivot_block_m"]
    r_now, r_then = (st.get("pivot_fit") or {}).get("rule", 1), (od.get("pivot_fit") or {}).get("rule", 1)
    if r_now != r_then and (st.get("pivot_fit") or {}).get("pivot_rule1") is not None and r_then == 1:
        now = st["pivot_fit"]["pivot_rule1"]             # the panorama's pivot rule in today's alignment: like with like
    d = float(np.linalg.norm(np.subtract(now, od["pivot_block_m"])))
    try:
        R1, R2 = np.asarray(st["R_block_from_enu"], float), np.asarray(od["R_block_from_enu"], float)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1.0) / 2.0, -1.0, 1.0))))
    except (KeyError, ValueError):
        ang = 0.0
    if d > MOVED_M or ang > MOVED_DEG:
        return f"its block frame moved {d:.1f} m ({1000 * d:.0f} mm) and {ang:.2f} deg since its panorama"
    return None


def mesh_unclean(run: Dict[str, Any]) -> Optional[str]:
    """1.0.9 (Christian, 29 Nov 2026: the spikes - "Go back in the processing chain until you find the root cause and
    fix it there"): the station's mesh was made from a cloud that still held the points no two places saw
    (:func:`rover_photogrammetry.ibr.mesh.one_place_points`: the Hazcams' repeated views fused into posts and walls).  Such a station
    is made again whole - mesh, maps, panoramas, model (the cloud stands).  None: its mesh is of the cleaned cloud."""
    from .mesh import ONE_PLACE
    if not ONE_PLACE:
        return None
    rep = _read(Path(run["out"]) / "mesh_report.json")
    if rep and "one_place" not in rep:
        return "its mesh was made from the cloud with the points of one place in it"
    return None


def pivot_stale(run: Dict[str, Any]) -> Optional[str]:
    """1.0.9 (Christian, 29 Nov 2026: the pivot "must be at the center axis of the station's rotation axis"): a
    variant's panorama was rendered from a pivot of an older rule (:data:`rover_photogrammetry.ibr.station.PIVOT_RULE`; rule 1 stood
    up to 24 mm off the mast's axis on a slope).  Such a station is rendered again - its panoramas and model, not its
    mesh (:func:`model_again` with ``whole``).  None: its panoramas are of this rule (or it has none)."""
    from .station import PIVOT_RULE
    old = []
    for v in run.get("variants") or []:
        od = _read(Path(_variant_folder(run, v)) / "ods.json").get("station")
        if od and (od.get("pivot_fit") or {}).get("rule", 1) != PIVOT_RULE:
            old.append(v)
    return f"rendered from a pivot of an older rule ({', '.join(old)})" if old else None


def made_before(run: Dict[str, Any], version: str) -> Optional[str]:
    """1.0.9 (Christian, 30 Nov 2026: "prepare for v1.0.9 which will reprocess the last v1.0.8 results from scratch"):
    why the station is to be made again by a normal run under ``version`` - a variant's panorama made by an older RPP,
    or none made well; None when every variant's panorama is of ``version`` or newer."""
    st = _ods_stamps(run)
    if st is None:
        return "no panorama of it ended well yet"
    old = sorted({x.rsplit(":", 1)[-1] for x in st if _version_tuple(x.rsplit(":", 1)[-1]) < _version_tuple(version)})
    return f"its panoramas are of RPP {', '.join(old)}" if old else None


def made_since(run: Dict[str, Any], version: str) -> bool:
    """1.0.7: True when every variant's panorama of this station ended well under RPP ``version`` or newer and the
    full 3D model's terrain is there - whatever the code's key says now (the post steps work from finished products)."""
    st = _ods_stamps(run)
    if st is None or not any(Path(run["out"]).glob("*_station_scape_terrain.npz")):
        return False
    return all(_version_tuple(x.rsplit(":", 1)[-1]) >= _version_tuple(version) for x in st)


def context_in_block(ctx: Sequence[str], work: PathLike, label: str = "") -> List[str]:
    """1.0.8 (Christian, 26 Nov 2026: "in general for all stations, you can remove any image that is not in the same
    block"): the context names and patterns that name a frame in the block's ``colmap/images``; the others are left
    out, and said.  As they are when the block's image folder is not there (nothing to check against)."""
    import fnmatch
    d = Path(work) / "colmap" / "images"
    if not ctx or not d.is_dir():
        return list(ctx)
    have = [f.name for f in d.iterdir()]
    from ..sfm.dense import same_product                         # 1.0.8: a newer product version of a named frame
    hs = set(have)
    ctx = [c if any(ch in c for ch in "*?[") else same_product(c, hs) for c in ctx]
    keep = [c for c in ctx if fnmatch.filter(have, c)]
    if len(keep) != len(ctx):
        print(f"single-sites: {label} - {len(ctx) - len(keep)} context name(s) are not in the block's images and are left out: "
              + ", ".join(c for c in ctx if c not in keep)[:400], flush=True)
    return keep


def post_current(run: Dict[str, Any]) -> bool:
    rec = _read(Path(run["out"]) / POST_FILE)
    return (rec.get("post") == POST_VERSION and rec.get("ods") == _ods_stamps(run) and bool(rec.get("uploaded", True))
            and not rewritten_since_post(run) and display_current(run))


def display_current(run: Dict[str, Any]) -> bool:
    """1.1.0 (2 Dec 2026: DISPLAY_VERSION 4 went out in z9 and the fast pass took every finished station for current -
    its rule read only post.json): the station's views are of this DISPLAY_VERSION and SKY_VERSION, where it has them.
    1.2.1: and of today's skyline (a new hand point or terrain file makes the views again)."""
    from .sky import SKY_VERSION
    f = Path(run["out"]) / "post_display.json"
    if not f.is_file():
        return True                                      # no views made by post_display yet: post_model decides
    d = _read(f)
    return d.get("version") == DISPLAY_VERSION and (d.get("sky") is None or (d["sky"] == SKY_VERSION and d.get("line") == line_inputs(f.parent)))


def line_inputs(folder: Path) -> Optional[List[str]]:
    """1.2.1: what the station's skyline is made from (:func:`rover_photogrammetry.ibr.skyline.inputs`); None for a station without one."""
    from . import sky, skyline
    eye = next(iter(sorted(Path(folder).glob("*ods_left_16.png"))), None)
    return skyline.inputs(folder, eye.name[:-len("ods_left_16.png")].rstrip("_")) if eye is not None and sky.SKY_BY_LINE else None


POST_SLACK_S = 120.0


def rewritten_since_post(run: Dict[str, Any]) -> List[str]:
    """1.0.9 (27 Nov 2026: the 1.0.6 run, still going, finished Van Zyl again at 05:27 after 1.0.8 had - its own
    assembly wrote the full 3D files without the shell and uploaded them): the 3D files of the station written after
    its post record (by another run), which makes the post steps due again."""
    base = Path(run["out"])
    f = base / POST_FILE
    if not f.is_file():
        return []
    t = f.stat().st_mtime + POST_SLACK_S
    out = []
    for d in (base, base / "with_rover"):
        for p in ("*_station_scape.glb", "*_station_mesh.glb", "*_rover_surface.glb"):
            for g in d.glob(p) if d.is_dir() else []:
                if g.stat().st_mtime > t:
                    out.append(g.name)
    return out


def _variant_folder(run: Dict[str, Any], variant: str) -> Path:
    return Path(run["out"]) / ("with_rover" if variant == "rover" else "")


def stale_models(run: Dict[str, Any]) -> List[str]:
    """1.0.8: the variants of this station whose part of the full 3D model was made by other code than this
    (:func:`model_stale`), in the order of the plan - [] when the plan makes no model."""
    return [v for v in run.get("variants") or [] if _wants_model(run, v) and model_stale(_variant_folder(run, v), v)]


def model_wanted(run: Dict[str, Any]) -> List[str]:
    """1.0.8: :func:`stale_models`, less the station this code has tried already and failed at (``post.json``'s
    "model_tried": its model of before stands until the code changes; not tried again at every pass)."""
    v = stale_models(run)
    return [] if v and _read(Path(run["out"]) / POST_FILE).get("model_tried") == _tried_key(run) else v


def _tried_key(run: Dict[str, Any]) -> str:
    """This code's stamp and, for a Mastcam-Z version whose rover is copied from its Navcam station
    (``--rover-part-from``), the stamp of that rover: when the Navcam station's model is made, the copy is tried again."""
    from .rover_fit import model_stamp
    from .station_mesh import PART, model_code
    key = model_code() + "|" + model_stamp()                     # 1.0.9: and the rover's own stamp
    for c in run.get("commands", []):
        if c["step"] == "ods" and "--rover-part-from" in c["argv"]:
            src = Path(c["argv"][c["argv"].index("--rover-part-from") + 1])
            key += "|" + ",".join(sorted(str(_read(j).get("model_code")) + ":" + str(_read(j).get(ROVER_STAMP_KEY))
                                         for j in src.glob(f"*_{PART['rover']}.json")))
    return key


def model_again(run: Dict[str, Any], variants: Sequence[str], out_root: Optional[PathLike] = None, runner=None,
                fitter=None, whole: bool = False) -> Dict[str, int]:
    """1.0.8 (Christian, 25 Nov 2026: the overhangs kept - "every station's full 3D model is made again (the panoramas
    are not)"): the station's panorama command of each of ``variants`` with ``--station-mesh-only`` - the model's mesh
    and its texture from the frames, nothing rendered for the panorama - as :func:`run_all` does it for a station whose
    steps are up to date.  Then the new textures' 8-bit files with the station's display gain (``post_display.json``:
    the model made alone writes them without it).  {variant: exit code}.

    1.0.9: before the rover's model, the rover is placed on the station's own frames (:func:`place_rover`,
    ``fitter``: by default :data:`ROVER_FIT_RUNNER`; with a ``runner`` given and no ``fitter``, none) - a
    Mastcam-Z version whose rover part is copied from its Navcam station (``--rover-part-from``) is not placed; and
    after it, the rover part's records get this code's rover stamp (:func:`stamp_rover`)."""
    base = Path(run["out"])
    codes: Dict[str, int] = {}
    with open(base / "single_site_log.txt", "a", encoding="utf-8") as fh:
        for c in run.get("commands", []):
            v = c["variant"]
            if c["step"] != "ods" or v not in variants or "--station-mesh" not in c["argv"]:
                continue
            if out_root is not None:
                _status(Path(out_root), station=run["label"], variant=v, step="model", since=time.strftime("%Y-%m-%dT%H:%M:%S"))
            t0 = time.time()
            print(f"######## {run['label']} {v}: " + ("the panorama and the full 3D model are rendered again (the pivot's rule)"
                                                      if whole else "the full 3D model is made again (its code changed)"), flush=True)
            vout = _variant_folder(run, v)
            fit = place_rover(c, vout, fh, fitter) if _rover_places(c, v) and (fitter is not None or runner is None) else None
            # ``whole`` (1.0.9): the command as it is - the panoramas from the station's pivot of today, then the model
            codes[v] = (runner or _run)(list(c["argv"]) if whole else ["--station-mesh-only" if x == "--station-mesh" else x for x in c["argv"]], fh)
            print(f"######## {run['label']} {v}: model exit {codes[v]}, {(time.time() - t0) / 60:.1f} min", flush=True)
            if codes[v] == 0 and _rover_places(c, v):
                stamp_rover(vout, fit)
            if codes[v] == 0:
                try:
                    regain_textures(_variant_folder(run, v))
                except Exception as e:                           # noqa: BLE001 - the textures as the model step wrote them
                    print(f"######## {run['label']} {v}: the textures kept without the display gain ({type(e).__name__}: {e})", flush=True)
    return codes


def regain_textures(folder: PathLike) -> List[str]:
    """1.0.8: the 8-bit textures of the model parts in ``folder`` again from their 16-bit ones with the station's
    display gain, as :func:`rover_photogrammetry.ibr.linear16.retone` makes them; [] (nothing touched) when the gain is 1."""
    import numpy as np
    from .linear16 import _exposure16, tone_pipeline
    from .sky import display_gain
    from .station_mesh import retone_textures
    gain = float(display_gain(folder))
    if abs(gain - 1.0) < 1e-6:
        return []
    k16 = 64.0 * _exposure16(folder) / gain
    return retone_textures(folder, lambda b: np.rint(tone_pipeline(b / k16)).astype(np.uint8))


def stop_requested(stop_file: Optional[PathLike]) -> bool:
    """True when ``stop_file`` is there and does not say "run" (its first word: a file that cannot be deleted from afar
    is switched by its text - "run" / "pause")."""
    if not stop_file:
        return False
    try:
        return (Path(stop_file).read_text(encoding="utf-8", errors="replace").split() or ["stop"])[0].lower() not in ("run", "go")
    except OSError:
        return False


def newer_code(next_file: Optional[PathLike] = None, bundles: Optional[str] = None, current: Optional[PathLike] = None) -> Optional[str]:
    """1.0.8 (Christian, 26 Nov 2026: "We may start this and see mistakes, so we need a way to improve the process
    after each site finishes"): what says that newer code waits - ``next_file`` is there (a newer run file), or the
    newest file (by its time) matching the pattern ``bundles`` is not ``current`` (a newer code bundle) - else None.
    The finishing pass asks after every station and ends there, so the run file takes the new code before the next."""
    import glob as _glob
    import os
    if next_file and Path(next_file).is_file():
        return f"{next_file} is there"
    if bundles and current:
        found = [x for x in _glob.glob(str(bundles)) if os.path.isfile(x)]
        if found:
            newest = max(found, key=lambda x: (os.path.getmtime(x), x))
            if os.path.normcase(os.path.abspath(newest)) != os.path.normcase(os.path.abspath(str(current))):
                return f"{newest} is newer than the code in use"
    return None


def finishing_pass(runs: List[Dict[str, Any]], version: str, finish, upload: bool = True, stop_file: Optional[PathLike] = None,
                   out_root: Optional[PathLike] = None, model_runner=None, stop_check=None,
                   remake: Sequence[str] = (), remaker=None, done_file: Optional[PathLike] = None,
                   remake_older: Optional[str] = None, special_remake: Optional[Dict[str, Any]] = None) -> int:
    """1.0.7 (Christian, 24 Nov 2026: "1.0.7 should reuse as much of 1.0.6 processing as possible, especially the
    depthmaps"; "ways to make the rpv processing faster so that the 1.0.7 fixes these much faster than this full
    run"): the stations a run of ``version`` or newer finished, one at a time - ``finish`` (the models put together
    with :func:`post_model`, checked, published, uploaded) and ``post.json`` in the station's folder.  Nothing is
    rendered.  A station another run holds (its lock) is left for the next pass; the pass ends before the next
    station when ``stop_file`` is there.

    1.0.8: a station whose full 3D model is of other code gets the model first (:func:`model_again`: the mesh and its
    texture, no panorama) - also a station the post steps are current at.  A model step that fails leaves the model of
    before, and the station is finished with it; ``post.json`` then says so ("model_tried") and the model is not tried
    again until the code changes."""
    # 1.0.8 (Christian, 26 Nov 2026: "Rerender overlook mountain when the process gets to it"): the stations named in
    # ``remake`` are made again by a normal run (``remaker``: mesh, maps, panorama, model - the dense cloud stays) when
    # the pass reaches them, once for this code (REMADE_FILE in the station's folder), then finished like the others
    if FAST_PASS["on"]:                                          # 1.1.0: the fast pass - post steps alone
        remaker, remake_older, remake = None, None, ()
    todo_remake = {r["label"] for r in runs if r["label"] in set(remake) and remaker is not None
                   and not (Path(r["out"]) / REMADE_FILE).is_file()}       # once: delete the file to ask again
    # z89 (Christian, 5 Dec 2026, 20:30: "At the next update regenerate all five to make sure they have the best
    # possible process"): SPECIAL_REMAKE's stations made again once for its tag (remade.json "tag"), first in the pass
    sp = special_remake if special_remake is not None else ({} if FAST_PASS["on"] else SPECIAL_REMAKE)
    sp_labels = {r["label"] for r in runs if r["label"] in set(sp.get("labels") or ()) and remaker is not None
                 and _read(Path(r["out"]) / REMADE_FILE).get("tag") != sp.get("tag")
                 and _read(Path(r["out"]) / REMADE_FILE).get("failed_tag") != sp.get("tag")}
    for lab in sorted(sp_labels):
        _PASS_LOG.warning("finishing pass: %s - made again first (special remake %s)", lab, sp.get("tag"))
    todo_remake |= sp_labels
    if remaker is not None:                                      # 1.0.9: a station whose block frame moved - made again whole
        for r in runs:
            why = (station_moved(r) or mesh_unclean(r)) if made_since(r, version) else None
            if why and r["label"] not in todo_remake:
                if _read(Path(r["out"]) / REMADE_FILE).get("moved") == why:
                    _PASS_LOG.warning("finishing pass: %s - %s, and its remake for that did not mend it", r["label"], why)
                    continue
                _PASS_LOG.warning("finishing pass: %s - %s: made again whole", r["label"], why)
                todo_remake.add(r["label"])
    if remaker is not None and remake_older:                    # 1.0.9: every station of an older RPP made again whole
        for r in runs:
            why = made_before(r, remake_older)
            if why and r.get("work") and not block_aligned(r["work"]):     # its block is still to be aligned: later
                _PASS_LOG.warning("finishing pass: %s - %s, but its block %s is not aligned yet: left for a later pass", r["label"], why, Path(r["work"]).name)
                continue
            if why and _read(Path(r["out"]) / REMADE_FILE).get("failed") == code_key():
                _PASS_LOG.warning("finishing pass: %s - %s, but its remake failed with this code: not tried again", r["label"], why)
                continue
            if why and r["label"] not in todo_remake:
                _PASS_LOG.warning("finishing pass: %s - %s: made again by a normal run (--remake-older %s)", r["label"], why, remake_older)
                todo_remake.add(r["label"])
    todo_render = set() if FAST_PASS["on"] else \
        {r["label"] for r in runs if r["label"] not in todo_remake and made_since(r, version) and pivot_stale(r)}
    for lab in sorted(todo_render):
        _PASS_LOG.warning("finishing pass: %s - rendered from a pivot of an older rule: its panoramas and model again", lab)
    todo = [r for r in runs if r["label"] in todo_remake or r["label"] in todo_render
            or (made_since(r, version) and (not post_current(r) or (model_wanted(r) and not FAST_PASS["on"])))]
    # 1.0.9: a finished station without the KTX2 copies of its 3D files (rover_photogrammetry.ibr.ktx2) is finished again for them -
    # after every station that needs more, so the run's own work comes first
    # ... and so is one whose rover surface is still colored from the panorama (1.0.9: from the frames)
    # z115 (Christian, 8 Dec 2026: KTX2 by default in the headset): a published station that only lacks current KTX2
    # copies is finished first (the post steps and its KTX2, about a quarter of an hour), so the headset gets them for
    # every live station before the remakes of older versions go on
    ktx2_only = [r for r in runs if r not in todo and made_since(r, version) and ktx2_wanted(r)]
    todo = ktx2_only + todo
    todo += [r for r in runs if r not in todo and made_since(r, version) and not rover_surface_current(r)]
    if sp_labels:                                                # z89: the special remakes first, in SPECIAL_REMAKE's order
        order = list(sp.get("labels") or ())
        todo = sorted([r for r in todo if r["label"] in sp_labels], key=lambda r: order.index(r["label"])) + \
            [r for r in todo if r["label"] not in sp_labels]
    state_tag = sp.get("tag") if sp_labels else None
    say = _PASS_LOG.info                                         # 1.0.8: also in the log file (the console is not kept)
    # 1.0.8: one finishing pass of an instance at a time (a second launcher started by mistake: both would work the
    # same checkout and the same order) - the second ends at once with PASS_BUSY_EXIT and looks again at its next pass
    pass_lock = FileLock(Path(out_root) / PASS_LOCK.format(INSTANCE["name"] or "run")) if out_root is not None else None
    if pass_lock is not None and not pass_lock.acquire(blocking=False):
        say(f"finishing pass: another pass of this instance is running ({pass_lock.path}) - this one does nothing")
        return PASS_BUSY_EXIT
    try:
        # 1.0.8 (Christian, 26 Nov 2026: more work "appended to the end of the process"): ``done_file`` is there after a
        # pass that went through its whole list and finished nothing well - every station is current, or what is
        # left fails the same way at every pass - and is taken away by a pass that has work
        if done_file and todo:
            Path(done_file).unlink(missing_ok=True)
        state: Dict[str, Any] = {}
        state["special_tag"], state["special_labels"], state["special_steps"] = state_tag, sp_labels, list(sp.get("steps") or ())
        rc = _finishing_pass(todo, todo_remake, runs, version, finish, upload, stop_file, out_root, model_runner, stop_check, remaker, say, state)
        if done_file and not state.get("stopped") and not state.get("good"):
            Path(done_file).write_text(json.dumps({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "stations": len(runs),
                                                   "left": state.get("left") or [], "rpp": _rpp_version()}), encoding="utf-8")
            say(f"finishing pass: nothing more to finish - {done_file} written" + (f" (left: {' '.join(state['left'])})" if state.get("left") else ""))
        return rc
    finally:
        if pass_lock is not None:
            pass_lock.release()


PASS_LOCK = "finishing_pass_{}.lock"   # 1.0.8: in the output root while a finishing pass of the instance runs
PASS_BUSY_EXIT = 75                    # ... the exit code of a pass that found another one running
_PASS_LOG = logging.getLogger("rover_photogrammetry.ibr.finish")


def _finishing_pass(todo, todo_remake, runs, version, finish, upload, stop_file, out_root, model_runner, stop_check, remaker, say,
                    state: Optional[Dict[str, Any]] = None) -> int:
    state = {} if state is None else state
    from .station_mesh import model_code
    say(f"finishing pass: {len(todo)} station(s) of {len(runs)} to finish - " + (" ".join(r["label"] for r in todo[:80]) or "none")
        + (f"; made again first: {' '.join(sorted(todo_remake))}" if todo_remake else ""))
    left: List[str] = []
    print(f"single-sites --finish-made {version}: {len(todo)} station(s) to finish of {len(runs)} "
          f"({sum(1 for r in runs if made_since(r, version))} made by {version} or newer; "
          f"{sum(1 for r in todo if model_wanted(r))} with the full 3D model to make again)", flush=True)
    bad = n = 0
    for r in todo:
        if stop_requested(stop_file):
            print(f"single-sites: {stop_file} is there - stopped before {r['label']}", flush=True)
            say(f"finishing pass: {stop_file} says stop - ended before {r['label']}")
            state["stopped"] = True
            break
        why = stop_check() if stop_check is not None else None    # 1.0.8: newer code waits - the run file takes it
        if why:
            print(f"single-sites: {why} - stopped before {r['label']}", flush=True)
            say(f"finishing pass: {why} - ended before {r['label']}")
            state["stopped"] = True
            break
        base = Path(r["out"])
        if r["label"] in todo_remake:
            print(f"######## {r['label']}: made again by a normal run (asked for: --remake)", flush=True)
            say(f"finishing pass: {r['label']} is made again by a normal run (--remake)")
            steps_ = (state.get("special_steps") or ()) if r["label"] in (state.get("special_labels") or ()) else ()
            rc_ = remaker(dict(r, commands=[c for c in r.get("commands", []) if c.get("step") in steps_]) if steps_ else r)
            if rc_ == 0 and _ods_stamps(r) is not None:
                rec_ok = {"code": code_key(), "rpp": _rpp_version(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                          "moved": station_moved(r) or mesh_unclean(r)}
                if r["label"] in (state.get("special_labels") or ()):
                    rec_ok["tag"] = state.get("special_tag")         # z89: the special remake done
                (base / REMADE_FILE).write_text(json.dumps(rec_ok), encoding="utf-8")
            else:
                try:                                      # 1.0.9: not tried again for --remake-older until the code changes
                    rec_ = dict(_read(base / REMADE_FILE), failed=code_key(), failed_exit=rc_, failed_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
                    if r["label"] in (state.get("special_labels") or ()):
                        rec_["failed_tag"] = state.get("special_tag")   # z89: not tried again for this tag
                    base.mkdir(parents=True, exist_ok=True)
                    (base / REMADE_FILE).write_text(json.dumps(rec_), encoding="utf-8")
                except OSError:
                    pass
                print(f"######## {r['label']}: the remake did not end well (exit {rc_}) - left for the next pass", flush=True)
                say(f"finishing pass: {r['label']} - the remake did not end well (exit {rc_}); left for the next pass")
                left.append(r["label"])
                bad += 1
                continue
        lock = FileLock(base / STATION_LOCK)
        if not lock.acquire(blocking=False):
            print(f"single-sites: {r['label']} left for the next pass - another run holds it", flush=True)
            say(f"finishing pass: {r['label']} left for the next pass - another run holds its lock ({base / STATION_LOCK})")
            left.append(r["label"])
            continue
        t0 = time.time()
        try:
            render = bool(pivot_stale(r)) and not FAST_PASS["on"]   # 1.0.9: the panoramas from the pivot of today's rule first
            if render:
                say(f"finishing pass: {r['label']} - its panoramas and model are rendered again (the pivot's rule)")
                rcodes = model_again(r, list(r.get("variants") or []), out_root=out_root, runner=model_runner, whole=True)
                if any(rcodes.values()) or pivot_stale(r):
                    say(f"finishing pass: {r['label']} - the render did not end well ({rcodes}); left for the next pass")
                    left.append(r["label"])
                    bad += 1
                    continue
            stamps = _ods_stamps(r)
            want = [] if FAST_PASS["on"] else model_wanted(r)
            say(f"finishing pass: {r['label']} - " + (f"the full 3D model again ({', '.join(want)}), then " if want else "") + "the post steps")
            mcodes = model_again(r, want, out_root=out_root, runner=model_runner) if want else {}
            model_min = round((time.time() - t0) / 60, 1)
            model_ok = not any(mcodes.values()) and not (want and stale_models(r))
            finish.failed = False
            msg = finish([r["label"]])
            ok = not getattr(finish, "failed", False)
            if ok or not upload:
                rec = {"post": POST_VERSION, "ods": stamps, "rpp": _rpp_version(), "uploaded": bool(ok and upload),   # 1.0.8: a pass without the upload is not the last
                       "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": str(msg)[:300]}
                if FAST_PASS["on"]:
                    rec["fast"] = True                   # 1.1.0: the first pass - the model and panoramas as they were
                if want:
                    rec.update(model={"variants": list(want), "exit": mcodes, "minutes": model_min},
                               model_code=model_code())
                    if not model_ok:
                        rec["model_tried"] = _tried_key(r)
                (base / POST_FILE).write_text(json.dumps(rec, indent=1), encoding="utf-8")
            elif want and not model_ok:                          # not uploaded AND no model: the model is not tried at every pass
                old = _read(base / POST_FILE)
                (base / POST_FILE).write_text(json.dumps(dict(old, model_tried=_tried_key(r)), indent=1), encoding="utf-8")
            ok = ok and model_ok
            state["good"] = state.get("good", 0) + (1 if ok else 0)
            if not ok:
                left.append(r["label"])
            bad += 0 if ok else 1
            n += 1
            try:                                         # 1.0.9: the table of every station, as current as the products
                from .station_table import write_table
                write_table(Path(r["out"]).parent)
            except Exception as e:                           # noqa: BLE001 - the table is not the product
                print(f"######## the station table was not written ({type(e).__name__}: {e})", flush=True)
            print(f"######## {r['label']}: finished in {(time.time() - t0) / 60:.1f} min - {msg}", flush=True)
            say(f"finishing pass: {r['label']} finished in {(time.time() - t0) / 60:.1f} min"
                + (f" (model {model_min} min, exit {mcodes})" if want else "") + ("" if ok else " - WITH A FAILURE: " + str(msg)[:200]))
        except Exception as e:                                   # noqa: BLE001 - the next station still runs
            bad += 1
            print(f"######## {r['label']}: the finishing failed ({type(e).__name__}: {e})", flush=True)
            _PASS_LOG.exception(f"finishing pass: {r['label']} failed ({type(e).__name__}: {e})")
            left.append(r["label"])
        finally:
            lock.release()
    print(f"single-sites --finish-made: {n} station(s) finished, {bad} with a failure", flush=True)
    state["left"] = list(left)
    say(f"finishing pass: ended - {n} station(s) finished, {bad} with a failure" + (f"; left: {' '.join(left)}" if left else ""))
    return 1 if bad else 0


def _scape_prefix(folder: Path) -> Optional[str]:
    f = next(iter(sorted(folder.glob("*_station_scape_terrain.npz"))), None)
    return f.name[:-len("_station_scape_terrain.npz")] if f else None


DISPLAY_VERSION = 4              # 3 (1.1.0): the enhanced views' brightness curve (linear16.enhanced_levels4); 4 (2 Dec): the standard view's highlight roll-off (linear16.PIPELINE_KNEE 170)
ECAM_DISPLAY_GAIN = 0.95         # Christian, 24 Nov 2026: "In the next run, make the ecams 5% dimmer and leave the zcam
#                                  images where they are" - a Navcam station's standard and original-color views (and
#                                  its model's textures), on the linear values before the tone curve


ENH_MEAN_RATIO_MIN = 0.85        # 1.1.0: an enhanced view's mean level against the standard view's (Sol2022 before the 1 Dec fix: 0.72)
ENH_MEAN_MAX = 170.0             # 1.1.0 (2 Dec): an enhanced view's own mean (8-bit) above which it is washed out.  No upper
# ratio: the stretches bring every station to about the same level (enhanced means 105-130 on 30 stations), so a
# darker station's ratio is higher - 1.2 flagged 8 of 30 good stations (Sol0361: 87 -> 122, ratio 1.40, looks right)


def display_flags(check: Dict[str, Any]) -> Dict[str, float]:
    """The enhanced views of ``display_check``'s record that are off: darker than ENH_MEAN_RATIO_MIN x the standard
    view, or brighter than ENH_MEAN_MAX."""
    std = check.get("standard_mean")
    if not std:
        return {}
    return {k: v for k, v in check.items() if k.endswith("_ratio") and (v < ENH_MEAN_RATIO_MIN or v * std > ENH_MEAN_MAX)}


def display_check(folder: Path, prefix: str) -> Dict[str, Any]:
    """1.1.0 (after the dark enhanced views of 1 Dec): the mean level of each enhanced 8-bit view against the standard
    view's, on the terrain half below the horizon of the top (left) eye; one off by :func:`display_flags` is
    reported.  Never fails."""
    out: Dict[str, Any] = {}
    try:
        import cv2
        def mean_of(f: Path) -> Optional[float]:
            a = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_8) if f.is_file() else None
            if a is None:
                return None
            h = a.shape[0] // 2                          # the top eye; its lower half is below the horizon
            return float(a[h // 2:h].mean())
        std = mean_of(folder / f"{prefix}_360_3DTD.jpg")
        if std:
            out["standard_mean"] = round(std, 1)
            for k in ("enh", "enhtone", "enhlocal"):
                v = mean_of(folder / f"{prefix}_{k}_360_3DTD.jpg")
                if v is not None:
                    out[f"{k}_ratio"] = round(v / std, 3)
            bad = display_flags(out)
            out["flag"] = bool(bad)
            if bad:
                print(f"######## {folder.name}: enhanced views off the standard view's level: {bad}", flush=True)
    except Exception as e:                                       # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _gates(folder: Path, prefix: str) -> Dict[str, Any]:
    """1.2.1: the gates of the views just made (:mod:`rover_photogrammetry.ibr.gates`), printed and kept in ``post_display.json``: for whoever reads the log.
    What holds a station back is asked again when it is published (:func:`rover_photogrammetry.ibr.review.ask`).  Never fails the run."""
    try:
        from . import gates
        r = gates.station(folder, prefix)
        print(f"######## {folder.name}: gates {r['verdict']} - " + "; ".join(gates.line(g) for g in r["gates"]), flush=True)
        return r
    except Exception as e:                                       # noqa: BLE001
        print(f"######## {folder.name}: the gates broke ({type(e).__name__}: {e}); a station whose gates break is not published", flush=True)
        return {"verdict": "not checked", "gates": [], "error": f"{type(e).__name__}: {e}"}


def line_table(folder: Path, prefix: str) -> None:
    """1.2.1.dev12: the station's skyline table (:func:`rover_photogrammetry.ibr.sky.skyline_table`: the highest land per degree, from the station's
    line) as its sky was just made, BEFORE the checks read it and the full 3D model is cut along it.  Until now only the publishing
    step made it, after both: a station made new had a model that was not cut at all, a station finished again one that was cut
    along the line of the time before, and the check "one line" would have failed it once its line had changed.  Never fails the run."""
    try:
        from .sky import skyline_table
        skyline_table(folder, prefix)
    except Exception as e:                                       # noqa: BLE001 - the publishing step tries again
        print(f"######## {folder.name}: the skyline table was not made ({type(e).__name__}: {e})", flush=True)


def post_display(folder: Path, zcam: bool) -> bool:
    """1.0.7: a finished station's 8-bit views and textures made again from its 16-bit panoramas (no rendering:
    :func:`rover_photogrammetry.ibr.linear16.retone`, every variant) with the station's display settings - written first to
    ``post_display.json``: the gain (ECAM_DISPLAY_GAIN for a Navcam station, 1 for a Mastcam-Z one) and "paint" (the
    mesh that hung in the sky painted over, :mod:`rover_photogrammetry.ibr.sky`) - and the decorrelation stretch of 1.0.7.  Once for
    the panoramas that are there (their 16-bit files' stamps); True when the views were made.  Never fails the run."""
    from .sky import SETTINGS_FILE, clean_masks, settings
    folders = [d for d in (folder, folder / "with_rover") if any(d.glob("*ods_left_16.png")) and any(d.glob("*ods_right_16.png"))]
    if not folders:
        return False
    try:
        stamp = [f"{f.parent.name}/{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}"
                 for d in folders for f in sorted(d.glob("*ods_*_16.png")) if "depth" not in f.name]
        from .sky import SKY_VERSION                             # 1.0.8: a newer sky rule makes the views again
        want = {"version": DISPLAY_VERSION, "gain": 1.0 if zcam else ECAM_DISPLAY_GAIN, "paint": 1, "sky": SKY_VERSION, "line": line_inputs(folder), "made_from": stamp}
        cur = settings(folder)
        if cur.get("done") and all(cur.get(k) == v for k, v in want.items()):
            return False
        t0 = time.time()
        from .linear16 import retone
        pre = lambda d: next(iter(sorted(d.glob("*ods_left_16.png")))).name[:-len("ods_left_16.png")].rstrip("_")   # noqa: E731
        (folder / SETTINGS_FILE).write_text(json.dumps({**want, "done": False}, indent=1), encoding="utf-8")
        m = clean_masks(folder, pre(folder))                     # before the views: what they paint over
        from .sky import station_sky                             # ... and the clean sky (distant hills kept as rendered)
        try:
            sk = station_sky(folder, pre(folder))
        except Exception as e:                                   # noqa: BLE001 - the sky as rendered
            print(f"######## {folder.name}: no clean sky ({type(e).__name__}: {e})", flush=True)
            sk = None
        want["line"] = line_inputs(folder)                       # as it is known now: only the line says whether another station lent it land
        # 1.1.0: the enhanced views' levels are found again here, on the panorama as it is shown (the sky painted) - the
        # render finds them before the sky is painted, and a few bright pixels of sky in the terrain band set the
        # white far too high (Sol2022: white 685 for a terrain whose own is 333; its enhanced view came out at mean
        # level 91 against the standard view's 127)
        from .linear16 import ENH3_KEY, drop_levels
        drop_levels(folder / TONE_FILE, (ENH3_KEY,))
        for d in folders:
            retone(d, pre(d), top="left", levels_file=folder / TONE_FILE)
        check = display_check(folder, pre(folder))           # 1.1.0: the enhanced views against the standard one
        line_table(folder, pre(folder))                      # 1.2.1.dev12: before the check that reads it
        gate = _gates(folder, pre(folder))                   # 1.2.1: does the picture show sky where the terrain has land?
        (folder / SETTINGS_FILE).write_text(json.dumps({**want, "done": True, "rpp": _rpp_version(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                        "sky_side": (m or {}).get("record"), "clean_sky": (sk or {}).get("record"),
                                                        "check": check, "gates": gate,
                                                        "what": "gain: on the linear values of the standard and original-color views and the "
                                                                "model's textures; paint: the mesh that hung in the sky painted over in every view"},
                                                       indent=1), encoding="utf-8")
        print(f"######## {folder.name}: the views again from the 16-bit panoramas in {(time.time() - t0) / 60:.1f} min - gain {want['gain']}, "
              f"{'Mastcam-Z' if zcam else 'engineering cameras'}", flush=True)
        return True
    except Exception as e:                                       # noqa: BLE001 - the views of before stand
        print(f"######## {folder.name}: the views were not made again ({type(e).__name__}: {e})", flush=True)
        return False


def post_model(folder: Path) -> None:
    """1.0.7: what is made from a station's FINISHED products, every time the station is finished (made now or by an
    earlier run): the full 3D model's shell from the panorama (:mod:`rover_photogrammetry.ibr.shell`).  Never fails the run."""
    prefix = _scape_prefix(folder)
    if prefix is None:
        return
    line_table(folder, prefix)                                   # 1.2.1.dev12: the model is cut along it (rover_photogrammetry.ibr.shell.land_only)
    try:
        from .shell import write_shell
        rec = write_shell(folder, prefix)
        if rec:
            print(f"######## {folder.name}: shell from the panorama - {rec.get('triangles')} triangles, texture "
                  f"{'x'.join(str(x) for x in rec.get('texture_px') or [])}, {len(rec.get('skins') or {})} skin(s)", flush=True)
    except Exception as e:                                       # noqa: BLE001 - the model keeps its shell of before
        print(f"######## {folder.name}: the shell from the panorama was not made ({type(e).__name__}: {e})", flush=True)


REMADE_FILE = "remade.json"                                   # 1.0.8: a station made again in a finishing pass (--remake)
MODEL_CHECKS = "model_checks.json"                               # in the output root: every station's check, for one look


def frame_views(folder: Path) -> None:
    """1.1.0 (Christian, 2 Dec 2026: "I'd like to render the full-3d model through that virtual camera"): the full 3D
    model through the camera of every frame of the photometric cube (:mod:`rover_photogrammetry.ibr.frame_views`), beside the frames'
    photometry pictures.  Never fails the run."""
    prefix = _scape_prefix(folder)
    if prefix is None or not (folder / "photometry").is_dir():
        return
    try:
        from .frame_views import frame_model_views
        rec = frame_model_views(folder, prefix)
        n = sum(1 for r in rec["frames"] if "picture" in r)
        print(f"######## {folder.name}: the full 3D model through {n} frames' cameras in {rec['seconds']:.0f} s", flush=True)
    except Exception as e:                                       # noqa: BLE001
        print(f"######## {folder.name}: the model through the frames' cameras was not drawn ({type(e).__name__}: {e})", flush=True)
    if LR_SWAY_IN_STATION_RUN:
        try:
            from .lr_sway import station_sways
            rec = station_sways(folder, prefix)
            n = sum(1 for r in rec["pairs"] if "video" in r)
            print(f"######## {folder.name}: {n} left-right sway videos in {rec['seconds']:.0f} s", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"######## {folder.name}: the left-right sway was not made ({type(e).__name__}: {e})", flush=True)


# 1.1.0 (Christian, 2 Dec 2026): the left-right sway (rover_photogrammetry.ibr.lr_sway) of every stereo pair takes about 2 minutes a
# pair, some 10-20 minutes a station: off in the station run until Christian asks for it; python -m rover_photogrammetry.ibr.lr_sway makes it.
LR_SWAY_IN_STATION_RUN = False


def check_model(folder: Path, out_root: PathLike, label: str) -> None:
    """1.0.7 (Christian, 24 Nov 2026: "continuously test for quality and consistency in the ods and full 3d outputs"):
    the full 3D model drawn from the pivot against the panorama and from eyes off the pivot
    (:mod:`rover_photogrammetry.ibr.model_check`); the record beside the model and, one line a station, in ``model_checks.json`` of the
    output root.  Never fails the run."""
    prefix = _scape_prefix(folder)
    if prefix is None:
        return
    try:
        from .model_check import check_folder
        rec = check_folder(folder, prefix, images=True)
    except Exception as e:                                       # noqa: BLE001
        rec = {"failed": f"{type(e).__name__}: {e}", "flags": [f"the check did not run ({type(e).__name__}: {e})"]}
    f = Path(out_root) / MODEL_CHECKS
    try:
        allc = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        allc = {}
    pv = rec.get("pivot") or {}
    allc[label] = {"rpp": _rpp_version(), "checked": time.strftime("%Y-%m-%dT%H:%M:%S"), "shell": rec.get("shell"),
                   "terrain_mean": (pv.get("terrain") or {}).get("mean"), "shell_mean": (pv.get("shell") or {}).get("mean"),
                   "sky_mean": (pv.get("sky") or {}).get("mean"), "holes": (rec.get("off_pivot") or {}).get("worst_holes"),
                   "curtains": (rec.get("off_pivot") or {}).get("worst_curtains"), "flags": rec.get("flags") or [],
                   "warnings": rec.get("warnings") or [],                                       # 1.1.2 z83
                   "opposition_ratio": ((rec.get("watch") or {}).get("opposition") or {}).get("ratio"),
                   "git": ((rec.get("provenance") or {}).get("git") or {}).get("commit"),
                   "cmods": ((rec.get("provenance") or {}).get("cmods") or {}).get("hash")}
    try:
        f.write_text(json.dumps(allc, indent=1), encoding="utf-8")
    except OSError:
        pass
    print(f"######## {label}: model check - " + ("; ".join(rec.get("flags") or []) or "no flag"), flush=True)
    if rec.get("warnings"):
        print(f"######## {label}: model check warnings (published anyway) - " + "; ".join(rec["warnings"]), flush=True)


def rover_surface_current(run: Dict[str, Any]) -> bool:
    """1.0.9 (Christian, 27 Nov 2026: "Best not to texture the rover from the ods"): the station's rover surface is
    made from the frame-textured rover part (:func:`rover_photogrammetry.ibr.rover_surface.from_frames`)."""
    from . import rover_surface
    d = Path(run["out"]) / "with_rover"
    return not d.is_dir() or not list(d.glob("*" + rover_surface.SUFFIX)) or rover_surface.current(d)


# z113 (Christian, 7 Dec 2026, 14:18: "let's skip the compressed textures for now to save time"): no KTX2 copies in the
# station runs - about 10 minutes a station.  The viewer list takes only KTX2 files not older than their .glb
# (ktx2.listed), so a station whose model is made again is shown with the .glb's own JPEG pictures.
# z115 (Christian, 8 Dec 2026, 09:37: "let's build KTX2 models and display them by default in the headset viewer"):
# on again, ETC1S only (KTX2_PASS_MODES) - the mode the headset takes by default, about 3-4 minutes a station against
# about 8 for both (Sol0248, 1 Dec: ETC1S 74-101 s per 8K terrain picture, UASTC 251-321 s).  RPP_KTX2_MODES set in
# the environment wins ("uastc,etc1s" for both).  Set here, not in rover_photogrammetry.ibr.ktx2: that file is inside the code key.
KTX2_IN_PASS = True
KTX2_PASS_MODES = "etc1s"


def _ktx2_modes_default() -> None:
    import os
    from .. import env as rpp_env
    if not rpp_env.is_set("RPP_KTX2_MODES"):
        os.environ["RPP_KTX2_MODES"] = KTX2_PASS_MODES


def ktx2_wanted(run: Dict[str, Any]) -> bool:
    """1.0.9: the station's 3D files have no KTX2 record of this version while an encoder is there.  z115: also when
    a 3D file is newer than the record (the model was made again since: its KTX2 copies are stale and not listed);
    a record newer than every 3D file stands, so pictures that failed are not tried again at every pass."""
    from . import ktx2
    if not KTX2_IN_PASS or not ktx2.wanted() or ktx2.encoder()[0] is None:
        return False
    base = Path(run["out"])
    for d in (base, base / "with_rover"):
        glbs = [g for p in ktx2.GLB_PATTERNS for g in d.glob(p)] if d.is_dir() else []
        if glbs:
            rec_f = d / ktx2.RECORD
            rec = _read(rec_f)
            if rec.get("version") != ktx2.KTX2_VERSION or not rec_f.is_file():
                return True
            if max(g.stat().st_mtime for g in glbs) > rec_f.stat().st_mtime:
                return True
    return False


def make_ktx2(base: Path) -> None:
    """1.0.9 (Christian, 26 Nov 2026: "add UASTC compressed textures to the standard processing" ... "use ETC1S and
    UASTC"): the KTX2 copies of the 3D files' pictures of both variants (:mod:`rover_photogrammetry.ibr.ktx2`).  Never fails."""
    from . import ktx2
    if not KTX2_IN_PASS:                                         # z113: off; z115: on again
        return
    _ktx2_modes_default()                                        # z115: ETC1S only unless RPP_KTX2_MODES says
    for d in (base, base / "with_rover"):
        if d.is_dir() and any(d.glob(p) for p in ktx2.GLB_PATTERNS):
            try:
                rec = ktx2.station_ktx2(d)
                made = sum(1 for v in rec["files"].values() if not v.get("kept"))
                print(f"######## {d.name}: KTX2 - {made} made, {len(rec['failed'])} failed"
                      + (f" ({rec['skipped']})" if rec.get("skipped") else ""), flush=True)
            except Exception as e:                               # noqa: BLE001
                print(f"######## {d.name}: KTX2 not made ({type(e).__name__}: {e})", flush=True)


def install(dest: PathLike) -> Path:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    f = d / BAT_NAME
    f.write_bytes(BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
    if (d / OLD_BAT_NAME).is_file():                  # 0.97.0: the bat of before, replaced by BAT_NAME
        (d / OLD_BAT_NAME).unlink()
    g = d / SQUARES_BAT_NAME                          # 10 Nov: the squares alone, the left eye on top
    g.write_bytes(SQUARES_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
    return f


def add_parser(sub) -> None:
    from ..viewer.server import add_parser as _view_parser            # 1.2.0: rpp view, here so that no station's key changes
    _view_parser(sub)
    from .placed import add_parser as _placed_parser                  # 25 Dec 2026: rpp ods-placed, here for the same reason
    _placed_parser(sub)
    p = sub.add_parser("single-sites", help="the single-station test sites of rover_photogrammetry/data/single_sites.json - dense, "
                       "mesh, depthmaps, ods, rover masked and shown (rover_photogrammetry.ibr.single_sites)")
    p.add_argument("labels", nargs="*", help="stations of the config (default: all but the experimental ones)")
    p.add_argument("--all", action="store_true", help="every station of the config, the experimental ones too "
                   "(the Mastcam-Z 34 mm station), the last one first")
    p.add_argument("--config", default=None, help="the config file (default rover_photogrammetry/data/single_sites.json)")
    p.add_argument("--root", default=None, help="the blocks' root (default RPP_SCAPES or D:\\rover_blocks)")
    p.add_argument("--out", default=None, help="the output root (default <root>/<config 'out'>)")
    p.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    p.add_argument("--variants", nargs="+", default=None, choices=VARIANTS)
    p.add_argument("--width", type=int, default=None, metavar="PX",
                   help="the panorama's width for this run (default: the config's, else rpp ods' own - 0.99.40: 16384 for "
                        "full-resolution Navcam and Mastcam-Z stations, 8192 for binned Navcam; 8192 for 8K) - give "
                        "--out as well to keep the panoramas already made")
    p.add_argument("--squares-only", action="store_true", help="only stack the eye images already there into "
                   "360_3DTD.jpg / .png")
    p.add_argument("--retone", action="store_true", help="only make the 8-bit panoramas and squares again from the "
                   "16-bit ones already there (no rendering)")
    p.add_argument("--unpublish", nargs="+", default=None, metavar="LABEL", help="take these stations off "
                   "the viewer page (panos.json; with --upload pushed) - a later run of a station puts it back")
    p.add_argument("--viewer-only", nargs="+", default=None, metavar="LABEL",
                   help="1.1.2: the viewer page lists these stations and no other (panos.json; with --upload pushed; the "
                        "other stations' pictures stay where they are hosted) - a later run of a station puts it back")
    p.add_argument("--viewer-keep-zcam", action="store_true",
                   help="1.1.2: with --viewer-only: the Mastcam-Z versions stay listed too")
    p.add_argument("--zcam-rovers", action="store_true",
                   help="1.1.2: only this - every Mastcam-Z version on the viewer shows its rover with the texture of the "
                        "nearest good Navcam station (rover_photogrammetry.ibr.rover_swap); with --upload sent")
    p.add_argument("--no-zcam-rovers", dest="zcam_rovers_after", action="store_false", default=True,
                   help="1.1.2: after a publish with --upload the Mastcam-Z rovers are NOT brought to the nearest good "
                        "Navcam station's texture (default: they are)")
    p.add_argument("--publish-passed", action="store_true",
                   help="1.1.2: with --publish or --upload: a station is published only when its model check raised no "
                        "flag (<label>_model_check.json); one with a flag, or without a check, keeps what the viewer shows")
    p.add_argument("--recolor", action="store_true", help="no meshing, projection or rendering - the color "
                   "processing of every made station again from its 16-bit panoramas and textures (8-bit eyes, enhanced "
                   "and color products, mesh textures, color skins, the .glb files), then published and uploaded")
    p.add_argument("--reverse", action="store_true", help="the latest sol first (after --first)")
    p.add_argument("--first", nargs="+", default=[], metavar="NAME", help="the stations whose block folder "
                   "holds one of these (e.g. rockytop) before all others")
    p.add_argument("--instance", default=None, help="the name of this run (its own status file "
                   "single_sites_status_<name>.json; another run's station is left alone while its log is written)")
    p.add_argument("--skip-done", action="store_true", help="leave out every station whose panoramas a good run "
                   "already made in the output root, with any code version (recolor_rpv.bat gives it; --force wins)")
    p.add_argument("--force", action="store_true", help="run every step again (default: a mesh, depthmaps or ods "
                   "step whose command, code, cloud and upstream steps are unchanged since its last good run is skipped)")
    p.add_argument("--publish", metavar="DIR", default=None,
                   help="after the run, the stations' stereo JPEGs into DIR/panos and DIR/panos.json for the web "
                        "viewer (the page, rover_photogrammetry.viewer, is copied into DIR)")
    p.add_argument("--publish-only", action="store_true", help="with --publish or --upload: no steps, publish what --out holds")
    p.add_argument("--sketchfab", action="store_true", help="1.0.6: after a station is published, its full 3D models "
                   "(with the rover, and the terrain alone) to Sketchfab as DRAFTS - the account's API token from the "
                   "environment variable RPP_SKETCHFAB_TOKEN; a failure never fails the run (rover_photogrammetry.ibr.sketchfab)")
    p.add_argument("--sketchfab-license", default=None, metavar="SLUG", help="the license of new Sketchfab models (default: none set)")
    p.add_argument("--sketchfab-test", action="store_true", help="1.0.6: nothing made - the token checked and the first "
                   "named station that has a full 3D model uploaded as drafts; exit 0 when both went up")
    p.add_argument("--page-only", action="store_true", help="1.0.5: only the viewer page (index.html, vendor/) of this "
                   "installation into the viewer checkout (--publish DIR, default the RPV checkout), committed and "
                   "pushed (--no-upload: not) - no station is touched")
    p.add_argument("--no-upload", action="store_true",
                   help="no upload, also when --upload is given (run_single_site_ibr.bat gives it)")
    p.add_argument("--upload", action="store_true",
                   help="after the run, publish (into the viewer's checkout, see rover_photogrammetry.ibr.web.viewer_dir, unless --publish names a folder), "
                        "commit the panoramas there and push the branch to origin - the code's commits go with it")
    p.add_argument("--host", choices=("hf", "github"), default="hf",
                   help="where --upload puts the pictures - hf (default; Christian, 16 Nov 2026: \"v0p99 should upload "
                        "rpv products to hugging face\"): the dataset RPP_HF_DATASET (ctate7163/rpp-rpv), one commit per "
                        "station, panos.json on GitHub pointing at it (rover_photogrammetry.ibr.hf); github: the pictures committed into the "
                        "viewer's checkout as before 0.99.3")
    p.add_argument("--no-hf-record", dest="hf_record", action="store_false", default=True,
                   help="with --host hf, the viewer's pictures only (default: also each station's record - the 16-bit "
                        "stacked panoramas, the pivot's 16-bit depth, ods.json, station.json; about 0.35 GB a station)")
    p.add_argument("--publish-width", type=int, default=8192, metavar="PX", help="wider images are reduced to this (default 8192)")
    p.add_argument("--publish-views", nargs="+", default=None, metavar="VIEW",
                   help="standard, 'raw color', 'enhanced local', 'enhanced tone', 'dcs color', 'normal map', 'distance "
                        "map', enhanced, ... (default: rover_photogrammetry.ibr.web.DEFAULT_VIEWS - 0.99.37: all of these but enhanced; the "
                        "page's names 'standard color' and 'enhanced color' and the old normal and 'range log' are read too)")
    p.add_argument("--no-rover-surface", dest="rover_surface", action="store_false",
                   help="without the rover's 3D surface (and the panorama from the pivot it is made from)")
    p.add_argument("--rover-surface", action="store_true", default=True,
                   help="0.98.2, experimental: also render the with-rover panorama from the pivot and make the rover a "
                        "textured surface from it (<prefix>_rover_surface.glb; the viewer lays it on the terrain-only view)")
    p.add_argument("--no-station-mesh", dest="station_mesh", action="store_false", default=True,
                   help="without the station mesh (the textured terrain within 10 m and the rover: the viewer's "
                        "fourth mode, 3D terrain and rover; rover_photogrammetry.ibr.station_mesh)")
    p.add_argument("--photometry-videos", action="store_true",
                   help="1.1.1: after each station, the full photometry - the per-frame maps and pictures of its frames "
                        "and front Hazcams (the depthmaps step with --photometry, whatever the config says), the full 3D "
                        "model through every frame's camera (_render.jpg, _filled.jpg) - and the left-right sway video "
                        "of every stereo pair (_lr_sway.mp4, about 2-4 minutes a pair)")
    p.add_argument("--station-mesh-only", action="store_true",
                   help="only the station meshes of stations whose panoramas exist (rpp ods --station-mesh-only "
                        "for each variant, then the .glb; with --publish / --upload the fourth mode is published)")
    p.add_argument("--block-cameras", default=None, metavar="FAMILIES",
                   help="the block terrain from the frames of these camera families (NFR: every engineering "
                        "camera of the block, every size, fused into one cloud - rpp dense --block-cameras; default: the "
                        "config's 'block_cameras', else Navcam alone)")
    p.add_argument("--terrain", default=None, choices=("block", "own", "regular"),
                   help="the terrain of every station of this run, whatever the config says - block: the whole "
                        "block's cloud (also for the stations with a named terrain set); own: the station's own frames; "
                        "regular (1.0.5): as block, but of a LARGE or HUGE block only the frames of the regular block "
                        "of the same place (its sols in the site definitions) or, where none serves, of the stations "
                        f"within {REGULAR_NEAR_M:g} m - fewer depth maps, the same alignment")
    p.add_argument("--no-zcam", dest="zcam_companions", action="store_false", default=True,
                   help="without the Mastcam-Z 34 mm versions of the stations that have a Z34 360 (default, in a "
                        "run of the whole list - no station named, or --all: each is made right after its Navcam station)")
    p.add_argument("--wait-for-blocks", type=float, nargs="?", const=36.0, default=None, metavar="HOURS",
                   help="after the stations whose block is aligned, wait for the others' blocks and run them as "
                        "they come in (looked at every --poll-min minutes); stops when no station is left, or when no "
                        "block has come in for HOURS (default 36)")
    p.add_argument("--poll-min", type=float, default=15.0, help="--wait-for-blocks: minutes between looks (default 15)")
    p.add_argument("--any-block", action="store_true",
                   help="run stations whose block has not finished its alignment too (default: skipped)")
    p.add_argument("--check-done", action="store_true", help="1.0.5: nothing run - exit 0 when every station of the run "
                   "is made as these arguments would make it (its steps and its full 3D model up to date), else 1")
    p.add_argument("--finish-made", metavar="VERSION", default=None,
                   help="1.0.7: no mesh, depth map or panorama is made (1.0.8: but the full 3D model alone, where its code changed) - every station whose panoramas a run of RPP VERSION "
                        "or newer finished gets what is made from finished products (the full 3D model's shell from the "
                        "panorama, the model's check), is published and uploaded, one station at a time; a station done "
                        "this way is left alone the next time (post.json in its folder)")
    p.add_argument("--fast", action="store_true",
                   help="1.1.0, with --finish-made: the first pass of a two-pass rerun - the post steps alone (display "
                        "views, clean sky, shell, the full 3D model put together, check, publish, upload) on what each "
                        "station has; nothing remade, no model made again (--remake and --remake-older are ignored)")
    p.add_argument("--remake", nargs="*", metavar="LABEL", default=None,
                   help="1.0.8, with --finish-made: these stations are made again by a normal run (mesh, maps, panorama, "
                        "model) when the pass reaches them, once for this code, then finished")
    p.add_argument("--remake-older", metavar="VERSION", default=None,
                   help="1.0.9, with --finish-made: every station whose panoramas an RPP older than VERSION made (or that "
                        "has none yet) is made again by a normal run (mesh, maps, panorama, model - the dense cloud stays) "
                        "when the pass reaches it, then finished")
    p.add_argument("--stop-next", metavar="FILE", default=None,
                   help="1.0.8, with --finish-made: the pass ends before the next station when FILE is there (a newer run file)")
    p.add_argument("--stop-bundles", metavar="PATTERN", default=None,
                   help="1.0.8, with --finish-made and --stop-bundle-in-use: the pass ends before the next station when the "
                        "newest file matching PATTERN is not the bundle in use (newer code waits)")
    p.add_argument("--stop-bundle-in-use", metavar="FILE", default=None, help="1.0.8: see --stop-bundles")
    p.add_argument("--done-file", metavar="FILE", default=None,
                   help="1.0.8: --finish-made writes this file after a pass that had nothing more to finish (and takes it "
                        "away when a pass has work) - the run file starts what comes after the stations")
    p.add_argument("--stop-file", metavar="FILE", default=None,
                   help="1.0.7: --finish-made ends before its next station when this file is there (and its first "
                        "word is not 'run')")
    p.add_argument("--wait-align", metavar="FILE", default=None,
                   help="1.0.9: skip the stations whose block is listed in FILE (one block folder name after its sol a "
                        "line, 'after: <ISO time>') until that block has finished an alignment after that time")
    p.add_argument("--list", action="store_true", help="the stations of the config")
    p.add_argument("--dry-run", action="store_true", help="the commands, not run")
    p.add_argument("--install", metavar="DIR", default=None, help=f"write {BAT_NAME} (and make_square.bat) into DIR and stop")


def _console_log() -> None:
    """0.99.45: the console for the publishing's log lines - only when the rpp logger has no handler of its own (under
    ``python -m rover_photogrammetry`` it has one, and a second one on the root logger printed every line twice)."""
    if not logging.getLogger("rpp").handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")


def cmd_single_sites(a: argparse.Namespace) -> int:
    """0.99.44 (Christian, 19 Nov 2026: "run only on aligned blocks. Skip a bock if it doesn't exist and come back to it
    later. When there are no more stations to run, then stop"): with ``--wait-for-blocks`` the run is repeated for the
    stations whose block was not aligned yet (and the Mastcam-Z versions whose block was not), every ``--poll-min``
    minutes, until none is left - or no block has come in for ``--wait-for-blocks`` hours."""
    if getattr(a, "unpublish", None):                    # 0.99.51: off the viewer page, nothing else
        from .web import upload, viewer_dir
        d = a.publish or str(viewer_dir())
        r = unpublish(d, a.unpublish)
        print(f"single-sites: off the viewer: {', '.join(r['removed']) or 'none of them was listed'} ({r['left']} stations left)")
        if getattr(a, "upload", False) and r["removed"]:
            up = upload(d, list(a.unpublish))
            print(("uploaded: " if up["ok"] else "NOT uploaded: ") + up["message"])
            return 0 if up["ok"] else 1
        return 0
    if getattr(a, "viewer_only", None):                  # 1.1.2: the viewer lists these and no other, nothing else
        from .web import upload, viewer_dir
        d = a.publish or str(viewer_dir())
        r = viewer_only(d, a.viewer_only, keep_zcam=getattr(a, "viewer_keep_zcam", False))
        print(f"single-sites: the viewer lists {', '.join(r['kept']) or 'no station'}; taken off: {len(r['removed'])}"
              + (f"; not listed before: {', '.join(r['missing'])}" if r["missing"] else ""))
        if getattr(a, "upload", False) and r["removed"]:
            up = upload(d, list(r["removed"])[:4])
            print(("uploaded: " if up["ok"] else "NOT uploaded: ") + up["message"])
            return 0 if up["ok"] else 1
        return 0
    if getattr(a, "zcam_rovers", False):                  # 1.1.2: the Mastcam-Z rovers' texture, nothing else
        return _zcam_rovers_and_upload(a)
    wait_h = getattr(a, "wait_for_blocks", None)
    INSTANCE["name"] = getattr(a, "instance", None)
    if getattr(a, "recolor", False):                     # 0.99.50: the made stations once, nothing waited for
        a.retone = True
    if wait_h is None or a.dry_run or getattr(a, "any_block", False) or getattr(a, "recolor", False):
        rc = _single_sites_pass(a)
        # 1.2.0: stations asked for by name, and none of them could be made for want of its block: not a success (it
        # ended with exit code 0 and "0 station(s) to run", which a script or a notebook takes for done)
        if rc == 0 and a.labels and not a.dry_run and getattr(a, "_late", None) and not getattr(a, "_ran", None):
            print("single-sites: nothing was made. Align the block first: rpp run SITE with the same --root "
                  "(rpp sites list names the sites)")
            return 1
        return rc
    import time
    done: set = set()
    rc, last = 0, time.time()
    while True:
        a._skip = set(done)
        r = _single_sites_pass(a)
        rc = rc or r
        ran, late = list(getattr(a, "_ran", [])), list(getattr(a, "_late", []))
        done |= set(ran)
        if ran:
            last = time.time()
        if not late:
            print(f"single-sites: no station left to run ({len(done)} done)", flush=True)
            return rc
        if not ran and getattr(a, "root", None) and not freeze_alive(a.root):        # 0.99.50: no freeze on the root - no block will come in
            print(f"single-sites: no freeze runs on {a.root} - stopped with {len(late)} left: {', '.join(late)}", flush=True)
            return rc
        if time.time() - last >= float(wait_h) * 3600.0:      # >=: Windows' clock ticks every ~16 ms, so a 0 h wait looped
            print(f"single-sites: no block came in for {float(wait_h):g} h - stopped with {len(late)} left: {', '.join(late)}", flush=True)
            return rc
        print(f"single-sites: {len(done)} done, waiting for the blocks of {len(late)}: {', '.join(late)}", flush=True)
        time.sleep(max(1.0, float(getattr(a, "poll_min", 15.0))) * 60.0)


def _zcam_rovers_and_upload(a: argparse.Namespace, out_root: Optional[PathLike] = None) -> int:
    """--zcam-rovers (and after a publish with --upload): :func:`zcam_rovers`, then with --upload the changed
    stations' new files to Hugging Face and ``panos.json`` to GitHub."""
    from .web import upload, viewer_dir
    from . import hf
    d = a.publish or str(viewer_dir())
    if out_root is None:
        cfg = load_config(a.config)
        root = Path(a.root or rpp_env.get("RPP_SCAPES") or r"D:\rover_blocks")
        out_root = Path(a.out) if a.out else root / cfg.get("out", "single_sites")
    up = bool(getattr(a, "upload", False)) and getattr(a, "host", "hf") == "hf"
    try:
        before = json.loads((Path(d) / "panos.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    r = zcam_rovers(d, out_root, hf.stage_dir(out_root) if up else None)
    print(f"single-sites: Mastcam-Z rovers with a Navcam station's texture: {', '.join(r['changed']) or 'none changed'}"
          f" (good Navcam stations: {', '.join(r['donors']) or 'none'})"
          + ("; not: " + "; ".join(f"{k} ({v})" for k, v in r["skipped"].items()) if r["skipped"] else ""), flush=True)
    if not (getattr(a, "upload", False) and r["changed"]):
        return 0
    ok = True
    if up:
        doc = json.loads((Path(d) / "panos.json").read_text(encoding="utf-8"))
        res = hf.publish(d, doc, r["changed"], out_root, previous=before, record=False)
        print(res["message"], flush=True)
        ok = bool(res["ok"])
    u = upload(d, r["changed"][:4])
    print(("uploaded: " if u["ok"] else "NOT uploaded: ") + u["message"], flush=True)
    return 0 if (ok and u["ok"]) else 1


def unpublish(web_dir: PathLike, labels: Sequence[str]) -> Dict[str, Any]:
    """0.99.51 (Christian, 20 Nov 2026: "how do I remove a site from showing up on the RPV viewer? specifically,
    Sol0362_S011D0108 should be taken down until it is regenerated"): the stations ``labels`` out of ``panos.json``
    (their pictures stay where they are hosted).  Returns {"removed", "left"}."""
    f = Path(web_dir) / "panos.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    want = {short_label(str(x)).upper() for x in labels}         # 1.0: a station by its new name or its old one
    hit = lambda p: short_label(str(p.get("id", ""))).upper() in want      # noqa: E731
    keep = [p for p in doc.get("panos", []) if not hit(p)]
    removed = [p.get("id") for p in doc.get("panos", []) if hit(p)]
    doc["panos"] = keep
    from .stations_file import write_index
    write_index(f.parent, doc)                           # 1.1.5.dev24: panos.json and mars2020_stations.json
    return {"removed": removed, "left": len(keep)}


ZCAM_ID = re.compile(r"_Z\d+$")              # a Mastcam-Z version's label (Sol1968_Z34)


def viewer_only(web_dir: PathLike, labels: Sequence[str], keep_zcam: bool = False) -> Dict[str, Any]:
    """1.1.2 (Christian, 5 Dec 2026: "For now the rpv viewer should just show the five minus Sol1454"): ``panos.json``
    keeps the stations ``labels`` and no other (the pictures stay where they are hosted; the list before is saved as
    ``panos_before_viewer_only.json`` beside it, once).  ``keep_zcam`` (Christian, 10:39: "Leave the existing zcam sites
    and hide the rest until related remade"): the Mastcam-Z versions stay too.  The welcome view stays.  Returns {"kept",
    "removed", "missing"}."""
    f = Path(web_dir) / "panos.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    want = {short_label(str(x)).upper() for x in labels}
    hit = lambda p: (short_label(str(p.get("id", ""))).upper() in want or p.get("welcome")     # noqa: E731
                     or (keep_zcam and bool(ZCAM_ID.search(str(p.get("id", ""))))))
    keep = [p for p in doc.get("panos", []) if hit(p)]
    removed = [p.get("id") for p in doc.get("panos", []) if not hit(p)]
    have = {short_label(str(p.get("id", ""))).upper() for p in keep}
    back = f.with_name("panos_before_viewer_only.json")
    if removed and not back.is_file():
        back.write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    doc["panos"] = keep
    from .stations_file import write_index
    write_index(f.parent, doc)                           # 1.1.5.dev24: panos.json and mars2020_stations.json
    return {"kept": [p.get("id") for p in keep], "removed": removed,
            "missing": [str(x) for x in labels if short_label(str(x)).upper() not in have]}


def zcam_rovers(web_dir: PathLike, out_root: PathLike, files_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """1.1.2 (Christian, 5 Dec 2026, 10:39: "the zcam Rover texture is ugly, so swap out with the nearest sites good
    texture until they are remade"): every Mastcam-Z version listed in ``panos.json`` shows its rover with the texture
    of the nearest good Navcam station (:func:`rover_photogrammetry.ibr.rover_swap.good_donor`, nearest in sol) - its own geometry, the
    other's texture where the two sit the same on the rover (:func:`rover_photogrammetry.ibr.rover_swap.swap`).  The file goes to
    ``files_dir`` (the Hugging Face stage) or ``web_dir/panos``; the entry's rover surface points at it ("panos/<name>",
    so the next upload sends it) and names the donor (``rover_from``, ``rover_texture_from``).  A station whose donor
    is unchanged and whose file is current is left as it is.  Returns {"changed": [labels], "donors", "skipped"}."""
    from . import rover_swap as RS
    web, root = Path(web_dir), Path(out_root)
    f = web / "panos.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    donors = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_") and RS.good_donor(d))
    dst_dir = Path(files_dir) if files_dir else web / "panos"
    dst_dir.mkdir(parents=True, exist_ok=True)
    changed, skipped = [], {}
    for p in doc.get("panos", []):
        lab = str(p.get("id", ""))
        if not ZCAM_ID.search(lab) or p.get("welcome"):
            continue
        rdir = root / lab / "with_rover"
        try:                                                     # "until they are remade": one made by 1.1.2 keeps its own
            sw = str(json.loads((root / lab / "ods.json").read_text(encoding="utf-8")).get("software") or "")
        except (OSError, ValueError):
            sw = ""
        if tuple(int(x) for x in re.findall(r"\d+", sw)[:3]) >= (1, 1, 2):
            skipped[lab] = f"made again by {sw}: its own rover"
            continue
        dn = RS.nearest_donor(lab, donors)
        if dn is None or not rdir.is_dir():
            skipped[lab] = "no good Navcam station yet" if dn is None else "no with_rover folder"
            continue
        glb = rdir / f"{lab}_{RS.SUFFIX.format(donor=dn)}"
        dpart = RS.load_part(root / dn / "with_rover")
        if p.get("rover_texture_from") == dn and glb.is_file() and glb.stat().st_mtime >= Path(dpart["jpg"]).stat().st_mtime:
            continue
        try:
            rec = RS.swap(rdir, root / dn / "with_rover", glb)
        except Exception as e:                                   # noqa: BLE001 - the station keeps what it shows
            skipped[lab] = f"{type(e).__name__}: {e}"
            continue
        shutil.copy2(glb, dst_dir / glb.name)
        rs = {"file": "panos/" + glb.name, "triangles": rec["triangles"], "experimental": True, "texture_from": dn}
        for v in p.get("variants", []):
            if v.get("rover_surface") is not None:
                v["rover_surface"] = dict(rs)
        p["rover_from"], p["rover_texture_from"] = dn, dn
        changed.append(lab)
    from .stations_file import write_index
    write_index(f.parent, doc)                           # 1.1.5.dev24: panos.json and mars2020_stations.json
    return {"changed": changed, "donors": donors, "skipped": skipped}


PUBLISH_EVERY_FINISHED = True    # 1.1.2 z85 (Christian, 5 Dec 2026, 18:07: "Every finished station should go live until I ask
#                                  to take it down"): --publish-passed publishes a finished station whatever its model check
#                                  says, and prints the flags; a station comes down only by name (viewer panos_hidden.json)


# 1.1.2 z86 (Christian, 5 Dec 2026, 18:16: "Publish them as they finish unless there is something terribly wrong"):
# what holds a finished station back.  Everything else - the model check's ordinary flags - goes live with its flags
# printed.  Several times the flag limits, so a near-miss is published and a broken station is not.
TERRIBLE = {"shell_mean": 12.0,          # levels the shell is off its own panorama (flag at 4)
            "shell_bad": 0.20,           # share of the shell's pixels off the panorama (flag at 2 %)
            "terrain_mean": 18.0,        # levels the near terrain is off (flag at 6)
            "wrong_deg2": 200.0,         # square degrees in one piece not drawn or far off, from the pivot (flag at 5)
            "holes": 0.05}               # share of the view in holes from the viewer's eyes (flag at 0.2 %)


def terribly_wrong(out_dir: PathLike, label: str) -> List[str]:
    """1.1.2 z86: why the finished station ``label`` (folder ``out_dir``) must not go live even under
    :data:`PUBLISH_EVERY_FINISHED` - [] when nothing is terribly wrong: no panorama or no model check (the run did not
    get that far), a check that did not run, a terrain with no measured surface (a fitted plane), a rover model away from
    the pivot (another frame of the block), or a check value past :data:`TERRIBLE`."""
    d = Path(out_dir)
    if not d.is_dir():
        return ["no station folder"]
    if not (d / "ods.json").is_file():
        return ["no panorama (ods.json)"]
    try:
        rec = json.loads((d / f"{label}_model_check.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["no model check"]
    if rec.get("failed"):
        return [f"the model check did not run ({rec['failed']})"]
    why = []
    if rec.get("terrain_support_points") == 0:
        why.append("the terrain has no measured surface (a fitted ground plane)")
    for f in rec.get("flags") or []:
        if "rover model is" in str(f):
            why.append(str(f))
    pv = rec.get("pivot") or {}
    sh, te = pv.get("shell") or {}, pv.get("terrain") or {}
    if (sh.get("mean") or 0) > TERRIBLE["shell_mean"]:
        why.append(f"the shell is {sh['mean']} levels off the panorama")
    if (sh.get("bad") or 0) > TERRIBLE["shell_bad"]:
        why.append(f"{100 * sh['bad']:.0f} % of the shell is off the panorama")
    if (te.get("mean") or 0) > TERRIBLE["terrain_mean"]:
        why.append(f"the near terrain is {te['mean']} levels off the panorama")
    if (pv.get("largest_wrong_deg2") or 0) > TERRIBLE["wrong_deg2"]:
        why.append(f"{pv['largest_wrong_deg2']} square degrees in one piece not drawn or far off")
    if ((rec.get("off_pivot") or {}).get("worst_holes") or 0) > TERRIBLE["holes"]:
        why.append(f"holes off the pivot: {100 * rec['off_pivot']['worst_holes']:.1f} % of the view")
    return why


# 1.1.2 z88 (Christian, 5 Dec 2026, 19:28: "Add publish_sol1454_when_done_v1p12 as a special task in the next updated
# version"; 19:29: "Add a fail prove run of deck_promptda_v1p12 too so that we have results soon"): one-off tasks the
# finishing pass (the heavy pass) does at its start, each once (SPECIAL_FILE in the stations' root records it), each
# in a try of its own - a task that fails is logged and the pass goes on.
SPECIAL_FILE = "special_tasks.json"
# z89 (Christian, 5 Dec 2026, 20:30): the five of 5 Dec made again whole (mesh, maps, panoramas, model; the dense cloud
# stays) with the newest code - the spike and wall guards of z84 among it - first in the heavy pass, once for this tag
# z90 (20:44: "Do the mesh and depth maps need to be remade? It would save a lot of time if those could be reused.
# Add south arm to the early remake list"): the mesh and the panoramas again (the z84 spike rule is in the mesh step;
# the panoramas are rendered from the mesh); the per-image depth maps kept - nothing after them reads them, and the
# mesh changes only where unsupported slivers go.  South Arm (Sol1412_Z34) second, so the wall guard is seen there.
# z98 (6 Dec, 14:05, Christian: "Rerun the six primary ones first to prove we have a clean process"): the panorama
# step only - mesh.py has not changed since the z90 remake, so their mesh.ply and depth maps stand; the ods step holds
# every change since (z92-z95 rock faces, z97 Hazcam rover fit, z98 no plane beyond the mesh, z91 rear Hazcam context).
# z102 (18:00, Christian: "Oeb zcam should use both the z34 mosaics"): Sol0011_Z34 after the six, its panorama step with
# sol 3's 34 mm 360 added (its terrain is the block's, so no mesh step); the six keep their z98_six remakes.
# Marble Mountain's Mastcam-Z version (taken down 13:57) is not here: it is 1.1.0.dev0, older than the z84 mesh-step
# spike guards, so it needs every step - --remake-older 1.1.2 makes it whole in its turn and z91 lists it again.
# z110 (7 Dec, Christian: "at the next update, go back an remake what you need in the test six stations"; "the black
# surfaces and vertical wrinkles (not wiggles) are priority"): the seven again, panorama step only, for the shell's two
# fixes (the circle's angle limited in slope over azimuth, the near terrain's holes closed with disc texture); the shell
# is rebuilt with its new table when the panorama step changes what it is made from.
# z112 (7 Dec, 12:50): the z110 remake changed nothing - the panorama step's key had not changed (shell.py is outside
# the code key), so the step was skipped and the shell of before stood (Sol0474: no knee table, terrain_holes None).
# shell.SHELL_VERSION 10 now makes the post step build each station's shell again; the seven again under a new tag.
# z113 (14:18, Christian: "remove Sol1412_Z34 from the short list"): the same tag, without South Arm's Z34 version
# (the stations already remade under z112_six are not made again: their remade.json carries the tag).
# z114 (14:24, Christian: "remove Sol0011_Z34 from the list. It'll be the second station remade once it start from the
# first station and goes in chronological order"): the four left.
SPECIAL_REMAKE: Dict[str, Any] = {"tag": "z112_six", "steps": ["ods"],
                                  "labels": ["Sol0474", "Sol1454", "Sol0052", "Sol1965", "Sol2022"]}
SPECIAL_TASKS = [
    {"name": "publish_sol1454", "kind": "publish", "label": "Sol1454", "made_by": "1.1.2"},
    {"name": "deck_promptda_quick", "kind": "launch", "cmd": "deck_promptda_v1p12.cmd", "args": ["quick"],
     "unless": "../rover_hardware_promptda/added_promptda_vits.npz"},
    # z94: the 5 Dec run loaded no model (every pair kept SGBM); again with the Large weights, the GPU if it is there
    {"name": "deck_promptda_large", "kind": "launch", "cmd": "deck_promptda_v1p12.cmd", "args": [],
     "unless": "../rover_hardware_promptda/added_promptda.npz"},
    # z96: that run read the Small run's cache (every pair SGBM) and computed nothing; once more, with caches per model
    {"name": "deck_promptda_large_2", "kind": "launch", "cmd": "deck_promptda_v1p12.cmd", "args": []},
    # z99 (6 Dec, 14:25, Christian: "Build a test and put in the rpv run after the pda [test]"): RSM pointing vs the
    # camera models on the deck targets; its launcher waits for deck_promptda_large_2 to finish
    {"name": "pointing_split", "kind": "launch", "cmd": "pointing_split_v1p12.cmd", "args": []},
    # z100 (15:22, Christian: "Does fitted correction largely remove the mast offset ... of the label?"): again with the
    # 6-parameter fit through each camera, the camera shift and the temperature slopes (the 14:40 run loaded z99)
    {"name": "pointing_split_2", "kind": "launch", "cmd": "pointing_split_v1p12b.cmd", "args": []},
    # z101 (16:58, Christian: "Prepare a test to measure those [temperature terms] from both the deck and block joints")
    {"name": "thermal_split", "kind": "launch", "cmd": "thermal_split_v1p12.cmd", "args": []},
    # z104 (18:14, Christian: "Run a test using the z34 deck pans and judge if it agrees with ncam")
    {"name": "zcam_pointing", "kind": "launch", "cmd": "zcam_pointing_v1p12.cmd", "args": []},
    # z108 (7 Dec 09:42, Christian: "Roll from stereo correspondences test"): Navcam and front Hazcam rigs from the
    # 2-D correspondences of every finished block
    {"name": "stereo_roll", "kind": "launch", "cmd": "stereo_roll_v1p12.cmd", "args": []},
]


def special_tasks(runs: List[Dict[str, Any]], finish, out_root: PathLike, transfer: Optional[PathLike] = None,
                  tasks: Optional[List[Dict[str, Any]]] = None, launch=None) -> Dict[str, Any]:
    """z88: :data:`SPECIAL_TASKS` not yet done.  "publish": the station once a run of ``made_by`` or newer finished
    it - published by ``finish`` (so under :data:`PUBLISH_EVERY_FINISHED`: live unless :func:`terribly_wrong`); a
    station not made yet is left for the next start.  "launch": a launcher of ``transfer`` started in a window of its
    own at low priority, not waited for, unless its result (``unless``, from the stations' root) is there.  Returns the
    record (also written to SPECIAL_FILE)."""
    out_root = Path(out_root)
    f = out_root / SPECIAL_FILE
    rec = _read(f) or {}
    for task in (SPECIAL_TASKS if tasks is None else tasks):
        name = task["name"]
        if (rec.get(name) or {}).get("done"):
            continue
        try:
            if task["kind"] == "publish":
                r = next((x for x in runs if x["label"] == task["label"]), None)
                if r is None:
                    rec[name] = {"done": False, "note": f"{task['label']} is not among this pass's stations"}
                elif not made_since(r, task["made_by"]):
                    rec[name] = {"done": False, "note": f"{task['label']} not made by RPP {task['made_by']} yet"}
                else:
                    bad = terribly_wrong(r["out"], r["label"])
                    msg = "not published - terribly wrong: " + "; ".join(bad) if bad else finish([r["label"]])
                    rec[name] = {"done": True, "note": str(msg)}
            elif task["kind"] == "launch":
                if task.get("unless") and (out_root / task["unless"]).exists():
                    rec[name] = {"done": True, "note": f"{task['unless']} is there already"}
                else:
                    cmd = Path(transfer or r"D:\rover_blocks\_transfer") / task["cmd"]
                    if not cmd.is_file():
                        rec[name] = {"done": False, "note": f"{cmd} is not there"}
                    else:
                        (launch or _launch_window)(cmd, task.get("args") or [])
                        rec[name] = {"done": True, "note": f"started {cmd.name} {' '.join(task.get('args') or [])}"}
        except Exception as e:                                   # noqa: BLE001 - never stops the pass
            rec[name] = {"done": False, "note": f"failed: {type(e).__name__}: {e}"}
        rec[name]["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"######## special task {name}: {rec[name]['note']}", flush=True)
    try:
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    except OSError:
        pass
    return rec


def _launch_window(cmd: Path, args: Sequence[str]) -> None:
    """A Windows launcher in a window of its own, low priority, not waited for."""
    import subprocess
    subprocess.Popen(["cmd", "/c", "start", f"special: {cmd.stem}", "/low", "cmd", "/c", str(cmd), *args],
                     cwd=str(cmd.parent), creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


def passed_check(out_dir: PathLike, label: str) -> Tuple[bool, str]:
    """1.1.2 (Christian, 5 Dec 2026: the viewer shows "the recently updated versions if they pass quality tests"): the
    station's model check (``<label>_model_check.json`` in its folder) raised no flag -> (True, "no flag"); else
    (False, why): its flags, a check that did not run, or no check at all."""
    f = Path(out_dir) / f"{label}_model_check.json"
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "no model check"
    if rec.get("failed"):
        return False, f"the model check did not run ({rec['failed']})"
    flags = [str(x) for x in (rec.get("flags") or [])]
    return (not flags), ("; ".join(flags) if flags else "no flag")


def freeze_alive(root: PathLike) -> bool:
    """0.99.50: a freeze runs on ``root`` (its ``mppp_pipeline/freeze_status.json`` "running" with a heartbeat in the
    last 30 minutes) - the blocks still to come; True when that cannot be read (no early stop on a doubt)."""
    import datetime
    f = Path(root) / "mppp_pipeline" / "freeze_status.json"
    if not f.is_file():
        return False
    try:
        st = json.loads(f.read_text(encoding="utf-8"))
        age = (datetime.datetime.now() - datetime.datetime.fromisoformat(st.get("heartbeat"))).total_seconds()
    except (OSError, ValueError, TypeError):
        return True
    return st.get("state") == "running" and age < 1800


def page_only(web_dir: Optional[PathLike] = None, upload: bool = True) -> int:
    """1.0.5 (Christian, 22 Nov 2026: "In the meantime, remove the sites that don't have any full 3d model" - the
    page that hides them had to wait for a station to be made): the viewer page of this installation into the viewer
    checkout, committed and pushed - no station is touched."""
    from . import web
    web_dir = Path(web_dir) if web_dir else Path(web.viewer_dir())
    git_dir = web_dir / ".git"
    plock = FileLock((git_dir if git_dir.is_dir() else web_dir) / PUBLISH_LOCK)
    plock.acquire(what="the viewer page")
    try:
        if not web.install_viewer(web_dir):
            print("the viewer page (rover_photogrammetry/viewer/index.html, vendor/) is not in this installation")
            return 1
        if not upload:
            print(f"the viewer page is in {web_dir} (not uploaded)")
            return 0
        up = web.upload(web_dir, [])
        print(("uploaded: " if up["ok"] else "NOT uploaded: ") + up["message"], flush=True)
        return 0 if up["ok"] else 1
    finally:
        plock.release()


def _single_sites_pass(a: argparse.Namespace) -> int:
    if a.install:
        print(f"written: {install(a.install)}")
        return 0
    if getattr(a, "page_only", False):
        return page_only(a.publish, upload=not getattr(a, "no_upload", False))
    if getattr(a, "sketchfab_test", False):                      # 1.0.6: once, before a long run
        from . import sketchfab as _sf
        c = _sf.check()
        print("single-sites --sketchfab-test:", c["message"], flush=True)
        if not c["ok"]:
            return 1
        cfg_ = load_config(a.config)
        root_ = Path(a.root or rpp_env.get("RPP_SCAPES") or r"D:\rover_blocks")
        out_ = Path(a.out) if a.out else root_ / cfg_.get("out", "single_sites")
        for lab in (a.labels or sol_order(list(cfg_["stations"]))):
            if _sf.station_files(out_ / lab):
                st_ = cfg_["stations"].get(lab) or {}
                sols = viewer_sols(st_, lab) or []
                name = f"Perseverance Sol {sols[0]}: {viewer_name(st_, lab)}" if sols else lab
                r = _sf.upload_station(out_ / lab, lab, title=name, license_slug=getattr(a, "sketchfab_license", None))
                print(r["message"], flush=True)
                for v, m in r["models"].items():
                    print(f"   {v}: {m.get('shading', '')}")
                return 0 if r["ok"] and len(r["models"]) == 2 else 1
        print(f"single-sites --sketchfab-test: no station with a full 3D model under {out_}")
        return 1
    cfg = load_config(a.config)
    if getattr(a, "photometry_videos", False):                   # 1.1.1 (Christian, 3 Dec 2026: "Add an option to also
        cfg["photometry"] = True                                 # render the full photometry and lr sway videos after
        global LR_SWAY_IN_STATION_RUN                            # the heavy rerun of that station")
        LR_SWAY_IN_STATION_RUN = True
        for st_ in (cfg.get("stations") or {}).values():
            st_.pop("photometry", None)
    root = Path(a.root or rpp_env.get("RPP_SCAPES") or r"D:\rover_blocks")
    out_root = Path(a.out) if a.out else root / cfg.get("out", "single_sites")
    apply_overrides(cfg, out_root, print)                        # 1.1.3: the station fixes of <out>/station_overrides.json
    if a.list:
        for lab, st in cfg["stations"].items():
            print(f"{lab}  {st['station']:>9}  {st.get('site') or st.get('work')}  {st.get('note', '')}")
        return 0
    given = list(a.labels) if a.labels else None
    if getattr(a, "all", False) and not a.labels:                # 0.99.3: the experimental stations too
        a.labels = sol_order(list(cfg["stations"]))              # 0.99.46: in sol order
    if getattr(a, "station_mesh_only", False):                   # 0.99.26
        a.steps, a.station_mesh = ["ods"], True
    pairs = None
    # only in a run of the whole list (no station named, or --all): a run of named stations is those stations
    # 1.0.9 (30 Nov 2026, "run just the sol 1968 zcam site"): or a named station that is not in the config - a Mastcam-Z
    # version (Sol1968_Z34), which comes from its block; the run is still only the stations named
    named_z = bool(given) and any(g not in cfg["stations"] for g in given)
    if getattr(a, "zcam_companions", True) and (given is None or getattr(a, "all", False) or named_z) \
            and not (a.squares_only or (a.retone and not getattr(a, "recolor", False)) or a.publish_only):
        try:                                                     # 0.99.43: the Z34 versions, where a block has a Z34 360
            pairs = zcam_companions(cfg, root)
            new = [z for z in pairs.values() if cfg["stations"][z].get("derived_from")]
            if new:
                print(f"single-sites: {len(new)} Mastcam-Z 34 mm station(s) from the blocks: {', '.join(new)}")
        except Exception as e:                                   # noqa: BLE001 - the Navcam stations run without them
            print(f"single-sites: no Mastcam-Z companions ({type(e).__name__}: {e})")
    runs = plan(cfg, root, out_root, a.labels, a.steps, a.variants, ods_width=a.width,
                rover_surface=getattr(a, "rover_surface", False),
                station_mesh="only" if getattr(a, "station_mesh_only", False) else getattr(a, "station_mesh", False),
                companions=pairs, block_cameras=getattr(a, "block_cameras", None), terrain=getattr(a, "terrain", None),
                only_named=given is not None and not getattr(a, "all", False))
    if getattr(a, "check_done", False):                          # 1.0.5: made? (for a batch file)
        left = [r["label"] for r in runs if not steps_made(r)]
        print(f"single-sites --check-done: {len(runs) - len(left)} of {len(runs)} made" + (f"; not: {', '.join(left)}" if left else ""))
        return 0 if not left else 1
    if getattr(a, "recolor", False):                            # 0.99.50: the stations made in the output root
        gone = [r for r in runs if not has_16bit(r)]
        runs = [r for r in runs if r not in gone]
        print(f"single-sites --recolor: {len(runs)} station(s) with their 16-bit panoramas"
              + (f", {len(gone)} without (not made yet, or before 0.99.38)" if gone else ""))
        a.any_block = True
    under_run = [r for r in runs if block_busy(r["work"])]      # 1.0.1: a block under a run is left alone (also with
    for r in under_run:                                         # --any-block); --wait-for-blocks comes back to it
        print(f"single-sites: {r['label']} skipped - a run of its block {r['work']} is going on")
    runs = [r for r in runs if r not in under_run]
    waiting = waiting_for_align(runs, getattr(a, "wait_align", None))      # 1.0.9: blocks queued for an alignment
    for r, why in waiting:
        print(f"single-sites: {r['label']} skipped - {why}")
    # z94 (Christian, 6 Dec 2026, 09:35: "Find out why 2022 [did not] run"): Hippo Pools is in aligning_v1p10.txt,
    # waiting for an alignment after pf3 that pf3's stop did not bring, so the heavy pass left Sol2022 out and the
    # special remake never saw it.  A station of SPECIAL_REMAKE is made from the alignment its block has (the one its
    # live version was made from) - its remake does not wait
    if getattr(a, "finish_made", None) and waiting:
        sp_ = set(SPECIAL_REMAKE.get("labels") or ())
        let = [w for w in waiting if w[0]["label"] in sp_]
        for r, _ in let:
            print(f"single-sites: {r['label']} not skipped after all - a special remake (made from its block as aligned)")
        waiting = [w for w in waiting if w not in let]
    runs = [r for r in runs if r not in [w[0] for w in waiting]]
    under_run = under_run + [w[0] for w in waiting]
    if not getattr(a, "any_block", False):                      # 0.99.28 (Christian, 18 Nov 2026: "The next ods should use
        late = [r for r in runs if not block_aligned(r["work"])]   # the post freeze blocks. Skip an ods site if the block
        for r in late:                                          # has not aligned yet")
            print(f"single-sites: {r['label']} skipped - its block {r['work']} has not finished its alignment (no colmap\\run_done.json)")
        runs = [r for r in runs if r not in late]
        if late:
            print(f"single-sites: {len(runs)} station(s) to run, {len(late)} skipped for blocks not aligned yet")
        a._late = [r["label"] for r in late] + [f"{k} (Z34?)" for k in (cfg.get("_zcam_pending") or {}) if pairs is not None]
    if under_run:
        a._late = list(getattr(a, "_late", [])) + [r["label"] for r in under_run]
    if getattr(a, "skip_done", False) and not getattr(a, "force", False) and not (a.squares_only or a.retone or a.publish_only):
        done_ = [r for r in runs if station_done(r)]             # 0.99.47 (Christian, 19 Nov 2026: "recolor_rpv.bat should
        for r in done_:                                          # skip sites already processed")
            if r["label"] not in getattr(a, "_done_before", set()):     # once, not on every pass of --wait-for-blocks
                print(f"single-sites: {r['label']} skipped - already made in {r['out']} (--force makes it again)")
        runs = [r for r in runs if r not in done_]
        a._done_before = getattr(a, "_done_before", set()) | {r["label"] for r in done_}
    mine = getattr(a, "_mine", set())
    # 1.0.8 (26 Nov 2026: Sol0461 was passed over by the pass that started ten minutes after the one before it was
    # stopped there - its log was 10 minutes old): the finishing pass goes by the station's lock alone, which a run
    # that has ended does not hold
    busy = [] if getattr(a, "finish_made", None) else [r for r in runs if busy_elsewhere(r, mine)]   # 0.99.50: another run's station - looked at again later
    for r in busy:
        print(f"single-sites: {r['label']} skipped - another run is making it (its log changed in the last "
              f"{BUSY_S // 60} minutes)")
    runs = [r for r in runs if r not in busy]
    if busy and hasattr(a, "_late"):
        a._late = list(a._late) + [r["label"] for r in busy]
    if getattr(a, "first", None) or getattr(a, "reverse", False):
        runs = run_order(runs, pairs, first=getattr(a, "first", []) or [], reverse=getattr(a, "reverse", False))
    a._mine = set(mine) | {r["label"] for r in runs}
    skip = getattr(a, "_skip", None)
    if skip is not None:                                         # 0.99.44: a later pass of --wait-for-blocks
        runs = [r for r in runs if r["label"] not in skip]
        a._ran = [r["label"] for r in runs]
        if not runs:
            return 0
    if a.dry_run and getattr(a, "finish_made", None):
        for r in runs:
            state = ("not made by RPP %s or newer" % a.finish_made) if not made_since(r, a.finish_made) else \
                    ("done (post %d)" % POST_VERSION if post_current(r) else "to finish: shell, check, publish, upload")
            if made_since(r, a.finish_made) and stale_models(r):     # 1.0.8
                state = ("the full 3D model again (%s)%s, then shell, check, publish, upload"
                         % (", ".join(stale_models(r)), "" if model_wanted(r) else " - tried by this code, not again"))
            print(f"{r['label']}: {state}")
        return 0
    if a.dry_run and getattr(a, "recolor", False):
        for r in runs:
            print(f"{r['label']}: recolor {r['out']} ({', '.join(r['variants'])}) and upload")
        return 0
    if a.dry_run:
        for r in runs:
            print(f"{r['label']}: {r['work']} -> {r['out']}" + (f"  [terrain: {r['terrain_part']}]" if r.get("terrain_part") else ""))
            for c in r["commands"]:
                print(f"   [{c['variant']}] python -m rover_photogrammetry " + " ".join(c["argv"]))
        return 0
    if getattr(a, "no_upload", False) or a.dry_run or a.squares_only:   # 0.97.24: the batch file asks for the upload by default
        a.upload = False
    if getattr(a, "upload", False) and not a.publish:    # 0.97.21: the checkout's own viewer folder;
        from .web import viewer_dir                      # 0.98.29: the RPV checkout (RPP_VIEWER_DIR, or ..\\RPV)
        a.publish = str(viewer_dir())
        print(f"single-sites: publishing to {a.publish}")
    st_cfg = cfg.get("stations") or {}

    def finish(labels, quiet=False):
        """The rover surfaces (--rover-surface), the publishing and the upload of these stations; a line saying what happened."""
        if getattr(a, "station_mesh", False) and not a.squares_only:      # 1.0.7: the display step, before what is cut from the views
            for r in runs:
                if r["label"] in labels:
                    post_display(Path(r["out"]), is_zcam_station(st_cfg.get(r["label"]) or {}))
        if getattr(a, "rover_surface", False) and not a.squares_only:      # experimental: never fails the run
            from . import rover_surface as _rs
            _console_log()
            for r in runs:
                if r["label"] in labels:
                    try:
                        _rs.from_folder(Path(r["out"]) / "with_rover")
                    except Exception as e:               # noqa: BLE001
                        print(f"rover surface of {r['label']}: failed ({e})")
        viewed = set()                                           # stations whose frame renders this run made
        if getattr(a, "station_mesh", False) and not a.squares_only:      # 0.99.26: never fails the run
            from . import station_mesh as _sm
            _console_log()
            for r in runs:
                if r["label"] in labels:
                    try:
                        _sm.assemble(Path(r["out"]))
                        post_model(Path(r["out"]))               # 1.0.7: the shell from the finished panorama
                        from .shell import assemble_scape as _assemble_scape
                        _assemble_scape(Path(r["out"]))          # 0.99.32: the fifth mode (1.0.7: with that shell)
                        check_model(Path(r["out"]), out_root, r["label"])   # 1.0.7: against the panorama, off the pivot
                        frame_views(Path(r["out"]))              # 1.1.0: the model through the frames' cameras
                        viewed.add(r["label"])
                    except Exception as e:               # noqa: BLE001
                        print(f"station mesh of {r['label']}: failed ({e})")
                    make_ktx2(Path(r["out"]))                    # 1.0.9: never fails the station
        # 1.1.1 (Christian, 4 Dec 2026: "rpv_process photometry should make the _render products with the others"): a run
        # that made the photometry pictures without the model step (--steps depthmaps, --no-station-mesh, --squares-only)
        # draws the frames' renders from the station's existing full 3D model too (frame_views: nothing without one)
        for r in runs:
            if r["label"] in labels and r["label"] not in viewed and any(
                    "--photometry" in c["argv"] for c in r.get("commands", [])):
                frame_views(Path(r["out"]))
        if not a.publish:
            return "not published"
        if getattr(a, "publish_passed", False):                  # 1.1.2: only what passed its model check
            ok_labels = []
            for r in runs:
                if r["label"] in labels:
                    good, why = passed_check(r["out"], r["label"])
                    if good:
                        ok_labels.append(r["label"])
                    elif PUBLISH_EVERY_FINISHED and not terribly_wrong(r["out"], r["label"]):
                        ok_labels.append(r["label"])              # 1.1.2 z85/z86: live anyway; the flags are printed
                        print(f"######## {r['label']}: published although its model check says: {why} "
                              "(PUBLISH_EVERY_FINISHED; panos_hidden.json takes a station down)", flush=True)
                    elif PUBLISH_EVERY_FINISHED:
                        print(f"######## {r['label']}: NOT published - terribly wrong: "
                              f"{'; '.join(terribly_wrong(r['out'], r['label']))}; the viewer keeps what it shows", flush=True)
                    else:
                        print(f"######## {r['label']}: NOT published - {why} (--publish-passed); the viewer keeps what it shows", flush=True)
            labels = ok_labels
            if not labels:
                return "not published: no station passed its model check"
        # 1.2.1 (Christian, 22 Dec 2026: "Yes to all three"): a station that fails a gate keeps its last good public
        # version; the new one goes to the review list
        from . import review
        made = {r["label"]: _remade_at(r) for r in runs if r["label"] in labels}
        labels, held = review.sort_out(a.publish, [(r["label"], r["out"], made[r["label"]]) for r in runs if r["label"] in labels],
                                       say=lambda m: print(m, flush=True))
        try:                                                     # z91: a hidden station remade since is let back in
            # 1.1.4.dev14 (Christian, 13 Dec 2026: "Why isn't Bell island live on RPV?"): with or without --publish-passed,
            # and "remade" is the newest of remade.json's time and the panorama steps' own times - a station made again
            # by a plain or forced run (the RPV runners) never wrote remade.json, so Sol1454, taken down "until it is
            # rebuilt" (9 Dec), stayed down after its rebuild of 13 Dec
            from .web import unhide_remade
            rem = {r["label"]: _remade_at(r) for r in runs if r["label"] in labels}
            back = unhide_remade(Path(a.publish), {k: v for k, v in rem.items() if v})
            for lab in back:
                print(f"######## {lab}: remade since it was taken down - listed in the viewer again", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"######## the hidden list was not looked at ({type(e).__name__}: {e})", flush=True)
        _console_log()
        titles = {k: {"title": v.get("title") or viewer_name(v, k),   # 0.98.19: the page puts "Sol 0xxx" before it
                      "site_name": viewer_name(v, k),     # 0.99.36: before the mark's name (made with the panorama)
                      "sols": viewer_sols(v, k),          # 0.99.36: a Mastcam-Z station's first sol only
                      "note": v.get("web_note"), "yaw_deg": v.get("yaw_deg")} for k, v in st_cfg.items()}
        use_hf = bool(getattr(a, "upload", False)) and getattr(a, "host", "hf") == "hf"
        before = None                                    # 0.99.3: the pictures to Hugging Face, panos.json to GitHub;
        git_dir = Path(a.publish) / ".git"                     # 0.99.53: one run publishes and uploads at a time
        plock = FileLock((git_dir if git_dir.is_dir() else Path(a.publish)) / PUBLISH_LOCK)
        plock.acquire(what="the viewer page")
        try:
            if held:
                _to_review(held, titles, use_hf)
            if labels:
                msg = _publish_and_upload(labels, quiet, titles, use_hf, before)
            else:
                msg = "not public: every station failed a check (review.json)"
                if getattr(a, "upload", False):
                    msg += " | " + web_upload(a.publish, [h[0] for h in held])["message"]
            if getattr(a, "upload", False) and getattr(a, "zcam_rovers_after", True):   # 1.1.2: a nearer good rover
                try:
                    _zcam_rovers_and_upload(a, out_root)
                except Exception as e:                           # noqa: BLE001 - never fails the publish
                    print(f"Mastcam-Z rovers: failed ({type(e).__name__}: {e})", flush=True)
        finally:
            plock.release()
        if getattr(a, "sketchfab", False):                       # 1.0.6: drafts of the full 3D models; never fails the run
            from . import sketchfab as _sf
            for lab in labels:
                try:
                    t = titles.get(lab) or {}
                    sols = t.get("sols") or []
                    name = f"Perseverance Sol {sols[0]}: {t.get('site_name') or lab}" if sols else str(t.get("title") or lab)
                    r = _sf.upload_station(Path(out_root) / lab, lab, title=name, license_slug=getattr(a, "sketchfab_license", None))
                    print(r["message"], flush=True)
                except Exception as e:                           # noqa: BLE001
                    print(f"Sketchfab {lab}: failed ({type(e).__name__}: {e})", flush=True)
        return msg

    def web_upload(where, labels):
        from . import web
        up = web.upload(where, labels)
        finish.failed = getattr(finish, "failed", False) or not up["ok"]
        return up

    def _to_review(held, titles, use_hf):
        """1.2.1: the entries of the stations that failed a check, made in a folder of their own, on the review list."""
        import tempfile
        from . import hf, review, web
        with tempfile.TemporaryDirectory() as t:
            files = Path(t) / "files"
            doc = web.publish(out_root, Path(t) / "web", stations=[h[0] for h in held], width=a.publish_width, titles=titles,
                              views=[web.OLD_VIEW_NAMES.get(v, v) for v in (a.publish_views or web.DEFAULT_VIEWS)],
                              files_dir=files, map_pictures=False)
            api, up = None, None
            if use_hf:
                try:
                    api = hf._api(None)
                    hf.ensure_dataset(hf.dataset(), api)
                    up = lambda lab, e: dict(hf.upload_station(lab, e, files, api=api, record=False)["entry"], hosted="huggingface")   # noqa: E731
                except Exception as e:                           # noqa: BLE001
                    print(f"######## the review list was not written: the dataset cannot be used ({type(e).__name__}: {e})", flush=True)
                    finish.failed = True
                    return
            bad = review.put(a.publish, held, doc, files, up)
        if bad:
            finish.failed = True
            print(f"######## not on the review list: {', '.join(bad)}", flush=True)

    def _publish_and_upload(labels, quiet, titles, use_hf, before):
        from . import review, web
        if use_hf:
            from . import hf
            try:                                             # read under the lock: another run may have published
                before = json.loads((Path(a.publish) / "panos.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                before = {}
        doc = web.publish(out_root, a.publish, stations=list(labels), views=[web.OLD_VIEW_NAMES.get(v, v) for v in (a.publish_views or web.DEFAULT_VIEWS)], width=a.publish_width, titles=titles,
                          render_map=True, files_dir=hf.stage_dir(out_root) if use_hf else None,
                          ortho_root=root)             # 1.1.3: the map's mosaics are under the blocks' root, wherever --out is
        if not web.install_viewer(a.publish):
            print("the viewer page (rover_photogrammetry/viewer/index.html, vendor/) is not in this installation")
        msg = f"published: {len(doc['panos'])} stations in {Path(a.publish) / 'panos.json'}"
        ok, not_up = True, {}
        if getattr(a, "upload", False):
            parts = []
            if use_hf:
                res = hf.publish(a.publish, doc, list(labels), out_root, previous=before, record=getattr(a, "hf_record", True))
                ok, not_up = bool(res["ok"]), res["failed"]
                parts.append(res["message"])
            review.drop(a.publish, [x for x in labels if x not in not_up])      # 1.2.1: public now, before the lists go up
            up = web.upload(a.publish, list(labels))
            ok = ok and bool(up["ok"])
            parts.append(up["message"])
            msg = ("uploaded: " if ok else "NOT (all) uploaded: ") + " | ".join(parts)
        else:
            review.drop(a.publish, labels)
        if not quiet:
            print(msg, flush=True)
        finish.failed = getattr(finish, "failed", False) or not ok
        return msg

    if getattr(a, "finish_made", None):                          # 1.0.7: the finished stations' post steps alone
        FAST_PASS["on"] = bool(getattr(a, "fast", False))
        if not a.dry_run:                                        # z88: the one-off tasks first
            sb = getattr(a, "stop_bundles", None)
            special_tasks(runs, finish, out_root, transfer=Path(sb).parent if sb else None)
        return finishing_pass(runs, a.finish_made, finish, upload=bool(getattr(a, "upload", False)),
                              stop_file=getattr(a, "stop_file", None), out_root=out_root,
                              remake=list(getattr(a, "remake", None) or []), done_file=getattr(a, "done_file", None),
                              remake_older=getattr(a, "remake_older", None),
                              remaker=lambda r: run_all([r], out_root, force=False),
                              stop_check=lambda: newer_code(getattr(a, "stop_next", None), getattr(a, "stop_bundles", None),
                                                            getattr(a, "stop_bundle_in_use", None)))
    each = (lambda run: finish([run["label"]])) if (a.publish and not a.publish_only and not a.squares_only) else None
    rc = 0 if (a.publish and a.publish_only) else run_all(runs, out_root, squares_only=a.squares_only, retone=a.retone,
                                                          force=getattr(a, "force", False), after_station=each)
    if BUSY_SKIPPED and not (a.publish and a.publish_only):      # 0.99.53: another run's: looked at again later
        a._ran = [x for x in getattr(a, "_ran", []) if x not in BUSY_SKIPPED]
        a._late = list(getattr(a, "_late", [])) + [x for x in BUSY_SKIPPED if x not in getattr(a, "_late", [])]
        runs = [r for r in runs if r["label"] not in BUSY_SKIPPED]
    if each is None or getattr(finish, "failed", False):         # all at once, or again what an upload left behind
        finish([r["label"] for r in runs])
    rc = rc or (1 if getattr(finish, "failed", False) and getattr(a, "upload", False) else 0)
    return rc
