"""The calibration results the standard figures show: the ones the camera models in use were promoted from (1.1.0).

Christian, 30 Nov 2026: "make_figures.bat should use the last valid calibration results, which are not from f3 final."

Until 1.0.9 ``make_figures.bat`` took the NEWEST ``navcal_tied_*`` folder by date, and ``paper_figures`` the newest
Mastcam-Z joint and Hazcam fit.  The newest is often a test (``navcal_tied_fxfy_test_aniso`` drew every figure of
30 Nov) or a run that was never promoted - freeze 3's own Navcam joint of 24 Nov (``navcal_tied_20261124``) has an
exact degeneracy (G_NR_cy ~ DS[1], r = +1.000) and was not promoted.  The valid results are the ones a promotion
accepted, and the promotion record says which: ``CHANGES.md`` of the camera models in use (``RPP_CMODS``, else
the package's ``rpp/data/cmods``) lists every promotion as ``## <stamp> - <what>`` followed by
"`<file>` <sha> from `<source path>`" lines.

:func:`promoted_sources` reads that record and returns, per camera, the folder of the newest promotion:

    navcam   the Navcam joint folder (``navcal_tied_*``; the ``navcam_joint`` subfolder's parent)
    zcam<NN> each Mastcam-Z zoom's joint folder (``zcam<NN>_joint_*``)
    hazcam   the Hazcam fit folder (``hazcam_fit_*``; a ``candidate`` subfolder's parent)

Paths recorded under ``/tmp``, ``/home`` or ``/mnt`` (promotions made in a cloud session) are not on the PC: such a
camera has no source and keeps the old rule (the newest folder).  ``python -m rpp_studies.paper.calib_sources``
prints the folders, or one as ``--get navcam`` for the batch file.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Tuple, Union

PathLike = Union[str, os.PathLike]
_HEAD = re.compile(r"^##\s+(\d{8}-\d{6})\s+-\s+(.*)$")
_LINE = re.compile(r"^\s*-\s+`(?P<file>[^`]+)`\s+\S+\s+from\s+`(?P<src>[^`]+)`")
_ZOOM = re.compile(r"ZCAM(\d{3})_focus_model", re.I)
CLOUD_PREFIXES = ("/tmp", "/home", "/mnt", "/root")


def cmods_folder(folder: Optional[PathLike] = None) -> Path:
    """The camera models the figures show: ``folder`` when given; else, of ``RPP_CMODS`` (through :mod:`rpp.env`) and
    the freeze's models (``<RPP_FREEZE_ROOT>/cmods_freeze3``, default ``D:\\rover_blocks_f3``), the one whose
    ``CHANGES.md`` holds the newest promotion (1.1.0, Christian 1 Dec 2026: "do not see the ncam temp and tend laws
    plotted. Please add those using the latest results" - the PC's RPP_CMODS, D:\\scapes\\cmods, last took a
    hand-made Navcam package of 15 Nov, so no Navcam figure was drawn; freeze 3 promoted the 18 Nov joint after it);
    else the package's."""
    from rpp import env as rpp_env
    if folder and Path(folder).is_dir() and (Path(folder) / "CHANGES.md").is_file():
        return Path(folder)
    fr = rpp_env.get("RPP_FREEZE_ROOT") or r"D:\rover_blocks_f3"
    found = []
    for f in (rpp_env.get("RPP_CMODS"), str(Path(fr) / "cmods_freeze3")):
        if f and Path(f).is_dir() and (Path(f) / "CHANGES.md").is_file():
            stamps = [p[0] for p in promotions(Path(f) / "CHANGES.md")]
            found.append((max(stamps) if stamps else "", Path(f)))
    if found:
        return max(found, key=lambda x: x[0])[1]
    import rpp
    return Path(rpp.__file__).parent / "data" / "cmods"


def _camera_of(file: str) -> Optional[str]:
    m = _ZOOM.search(file)
    if m:
        return f"zcam{int(m.group(1))}"
    up = file.upper()
    if up.startswith("M2020_N"):
        return "navcam"
    if up.startswith(("M2020_FL", "M2020_FR", "M2020_RL", "M2020_RR", "M2020_F_", "M2020_R_")):
        return "hazcam"
    return None


def _study_folder(src: str) -> str:
    """The study folder of a promoted file: its parent, past a ``navcam_joint`` / ``candidate`` subfolder."""
    p = PureWindowsPath(src) if ("\\" in src or re.match(r"^[A-Za-z]:", src)) else Path(src)
    d = p.parent
    if d.name.lower() in ("navcam_joint", "candidate", "hazcam_fit"):
        d = d.parent
    return str(d)


def _name_of(src: str) -> str:
    return (PureWindowsPath(src) if ("\\" in src or re.match(r"^[A-Za-z]:", src)) else Path(src)).name


def _is_navcam_joint(src: str) -> bool:
    """A folder the Navcam figures can be drawn from: a tied joint (``navcal_tied_*``), a pf3 loop's joint
    (``N<loop>``), or any folder with the joint's ``rig_residuals.json``."""
    name = _name_of(src).lower()
    if name.startswith("navcal_tied") or re.fullmatch(r"n\d+", name):
        return True
    try:
        return (Path(src) / "rig_residuals.json").is_file()
    except OSError:
        return False


def promotions(changes: PathLike) -> List[Tuple[str, str, Dict[str, str]]]:
    """[(stamp, title, {camera: study folder})] of a CHANGES.md, in the file's order."""
    out: List[Tuple[str, str, Dict[str, str]]] = []
    for ln in Path(changes).read_text(encoding="utf-8", errors="replace").splitlines():
        h = _HEAD.match(ln)
        if h:
            out.append((h.group(1), h.group(2), {}))
            continue
        m = _LINE.match(ln)
        if m and out:
            cam = _camera_of(m.group("file"))
            if cam:
                out[-1][2][cam] = _study_folder(m.group("src"))
    return out


def promoted_sources(folder: Optional[PathLike] = None, on_disk: bool = True) -> Dict[str, str]:
    """{camera: the study folder of its newest promotion} of the camera models in use (see the module).  With
    ``on_disk`` a folder that is not there (a cloud path, a deleted run) is left out."""
    f = cmods_folder(folder) / "CHANGES.md"
    if not f.is_file():
        return {}
    best: Dict[str, Tuple[str, str]] = {}
    for stamp, _title, cams in promotions(f):
        for cam, src in cams.items():
            if src.replace("\\", "/").startswith(CLOUD_PREFIXES):
                continue
            # 1.1.0: the Navcam figures need a joint (navcal_tied_*: tied_joint.json, rig_residuals.json); a promotion
            # from a hand-made package (a rig or pp-slope change, e.g. freeze3_2026-11-15\cmods_candidate_rigT) is not one
            # 1.1.1 (4 Dec 2026): pf3's Navcam joint is <pf3>\N<loop> - the figures of 4 Dec drew the 27 Oct joint
            # (the newest navcal_tied_* under the root) although the pf3 law had been promoted
            if cam == "navcam" and not _is_navcam_joint(src):
                continue
            if cam not in best or stamp >= best[cam][0]:
                best[cam] = (stamp, src)
    out = {cam: src for cam, (_, src) in sorted(best.items())}
    if on_disk:
        out = {cam: src for cam, src in out.items() if Path(src).is_dir()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rpp_studies.paper.calib_sources",
                                 description="The calibration folders the camera models in use were promoted from.")
    ap.add_argument("--cmods", default=None, help="the camera models folder (default RPP_CMODS, else the package's)")
    ap.add_argument("--get", default=None, help="print one camera's folder only (navcam, hazcam, zcam34 ...); "
                                               "'zcam-joints' prints the Mastcam-Z joint folders on one line")
    ap.add_argument("--all", action="store_true", help="also folders that are not on this disk")
    a = ap.parse_args(argv)
    src = promoted_sources(a.cmods, on_disk=not a.all)
    if a.get == "zcam-joints":
        print(" ".join(f'"{v}"' for k, v in src.items() if k.startswith("zcam")))
    elif a.get:
        if a.get in src:
            print(src[a.get])
    else:
        print(f"camera models: {cmods_folder(a.cmods)}")
        for k, v in src.items():
            print(f"{k:8s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
