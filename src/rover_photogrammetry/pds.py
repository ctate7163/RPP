"""
Mars 2020 products straight from the PDS Imaging Node, into the local archive layout RPP reads (0.99.5).

Christian, 16 Nov 2026: "does RPP now have a way to download data directly from the PDS? ... the example data should
be downloaded directly from the pds if possible.  let's make that as easy as possible for someone testing out the
software for the first time."

    rpp pds fetch --sols 461 464                      Navcam RAD of the sols -> RPP_PDS (or --dest)
    rpp pds fetch --sols 464 --cameras zcam --match ZCAM03381    Mastcam-Z frames of one sequence
    rpp pds fetch --sols 461 464 --list               what the PDS has, nothing downloaded
    rpp example fetch                                 the example set (Rockytop, sols 461-464), from the PDS

The archive layout (``RPP_PDS``): ``datadrive/<sol5>/ids/rdr/<ncam|fcam|rcam>/`` and ``zcam/`` (flat).  Each product
comes with its PDS4 label (``.xml``).  A file already on disk is not downloaded again; a download goes to
``<name>.part`` and is renamed when complete.

Where the PDS keeps them (checked on the server, 23 Dec 2026):

* Navcam, Hazcam: ``<collection>/data/sol/<sol5>/ids/rdr/<ncam|fcam|rcam>/``;
* Mastcam-Z as calibrated by the instrument team at ASU (producer letter ``A``, e.g. ``..._0340LMA01``; the products
  RPP's sites, example and tests use): ``mars2020_mastcamz_sci_calibrated/data/<sol4>/<rad|iof>/``;
* Mastcam-Z as made by JPL's pipeline (producer letter ``J``): ``mars2020_mastcamz_ops_calibrated/data/sol/<sol5>/ids/rdr/zcam/``.

1.1.5 (found by the first practice run that downloaded instead of reading an archive already on disk): until then
every Mastcam-Z product was asked for in the JPL collection.  For a product that is not at an address the server
answers with its welcome page and "200 OK", and that page was saved under the product's name: eight ``.IMG`` and
eight ``.xml`` files of 24,999 bytes each in the example set, and ``rpp example fetch`` said it had succeeded.  Now
the address follows the product's name, a web page is never saved as a product (:func:`check_download`), and a web
page found on disk under a product's name is downloaded again.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

log = logging.getLogger("rover_photogrammetry.pds")

PathLike = Union[str, Path]
BASE = "https://planetarydata.jpl.nasa.gov/img/data/mars2020"
# The collections of JPL's operations pipeline, one per camera.  For Mastcam-Z this is the collection of the products
# with producer letter J; the instrument team's (letter A, the ones RPP uses) are in ZCAM_SCI - see folder_url.
# This dictionary and add_parser below are part of every station step's code key (tests/test_station_keys.py): they
# are left exactly as they were, or every station product would be made again for the sake of a download address.
COLLECTIONS = {"ncam": "mars2020_navcam_ops_calibrated", "fcam": "mars2020_hazcam_ops_calibrated",
               "rcam": "mars2020_hazcam_ops_calibrated", "zcam": "mars2020_mastcamz_ops_calibrated"}
ZCAM_SCI = "mars2020_mastcamz_sci_calibrated"            # Mastcam-Z as calibrated by the instrument team (ASU)
CAMERA_OF_LETTER = {"N": "ncam", "F": "fcam", "R": "rcam", "Z": "zcam"}
NAME = re.compile(r"^([NFRZ])[A-Z0-9]{2}_(\d{4})_\d{10}_\d{3}([A-Z]{3})_", re.I)
UA = {"User-Agent": "RPP (Rover Photogrammetry Pipeline; github.com/ctate7163/rpp)"}


class NotAProduct(ValueError):
    """What the server sent is not the file that was asked for (a web page, an empty answer, a label that is not
    XML).  Trying again does not help: the product is not at that address."""


def camera_of(name: str) -> str:
    """``NLF_0461_...`` -> ``ncam``; ``FLF`` -> ``fcam``; ``RLF`` -> ``rcam``; ``ZL0`` -> ``zcam``."""
    m = NAME.match(Path(name).name)
    if not m:
        raise ValueError(f"not a Mars 2020 engineering-camera or Mastcam-Z product name: {name}")
    return CAMERA_OF_LETTER[m.group(1).upper()]


def sol_of(name: str) -> int:
    m = NAME.match(Path(name).name)
    if not m:
        raise ValueError(f"not a Mars 2020 product name: {name}")
    return int(m.group(2))


def product_of(name: str) -> str:
    """The product type in the name (``RAD``, ``IOF``, ...), upper case."""
    m = NAME.match(Path(name).name)
    if not m:
        raise ValueError(f"not a Mars 2020 product name: {name}")
    return m.group(3).upper()


def producer_of(name: str) -> str:
    """The producer letter of a product name (``J`` JPL, ``A`` ASU; character 52 of the name), ``""`` when the name
    is too short to have one."""
    stem = Path(name).name.rsplit(".", 1)[0]
    return stem[51].upper() if len(stem) > 51 else ""


def folder_url(camera: str, sol: int, base: str = BASE, product: str = "RAD", producer: str = "A") -> str:
    """The PDS folder of a camera's products of one sol.  ``product`` and ``producer`` matter for Mastcam-Z only:
    the instrument team's products (producer ``A``, the default) are in the science collection by product type,
    JPL's (``J``) in the operations collection, laid out like the engineering cameras."""
    if camera == "zcam":
        if str(producer).upper() == "J":
            return f"{base}/{COLLECTIONS['zcam']}/data/sol/{int(sol):05d}/ids/rdr/zcam/"
        return f"{base}/{ZCAM_SCI}/data/{int(sol):04d}/{str(product).lower()}/"
    return f"{base}/{COLLECTIONS[camera]}/data/sol/{int(sol):05d}/ids/rdr/{camera}/"


def product_folder_url(name: str, base: str = BASE) -> str:
    """The PDS folder that holds the product of this name."""
    return folder_url(camera_of(name), sol_of(name), base, product=product_of(name), producer=producer_of(name) or "A")


def local_folder(root: PathLike, camera: str, sol: int) -> Path:
    """Where the archive layout keeps a product: ``<root>/zcam`` for Mastcam-Z, else
    ``<root>/datadrive/<sol5>/ids/rdr/<camera>``."""
    root = Path(root)
    return root / "zcam" if camera == "zcam" else root / "datadrive" / f"{int(sol):05d}" / "ids" / "rdr" / camera


def _get(url: str, timeout: float = 300.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:    # noqa: S310
        return r.read()


def listing(url: str, get: Callable[[str], bytes] = _get) -> List[str]:
    """The file names a PDS folder page links to (relative or absolute links; folders left out)."""
    text = get(url).decode("utf-8", "replace")
    names = (h.rstrip().rsplit("/", 1)[-1] for h in re.findall(r'href\s*=\s*["\']([^"\'?#]+)["\']', text, re.I))
    return sorted({n for n in names if n and "." in n})


def looks_like_web_page(head: bytes) -> bool:
    """True when the first bytes of a file are the start of an HTML page."""
    h = head[:512].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return h.startswith((b"<!doctype html", b"<html", b"<head", b"<body"))


def is_web_page_file(path: PathLike) -> bool:
    """True when the file holds a web page (what versions before 1.1.5 saved for a product the server did not have
    at the address they asked)."""
    try:
        with open(path, "rb") as f:
            return looks_like_web_page(f.read(512))
    except OSError:
        return False


def check_download(name: str, b: bytes) -> None:
    """Raise :class:`NotAProduct` when the bytes the server sent for ``name`` are not that file."""
    if not b:
        raise NotAProduct("the server sent an empty answer")
    if looks_like_web_page(b):
        raise NotAProduct("the server answered with a web page, not the file: the product is not at this address")
    if name.lower().endswith(".xml") and b"<?xml" not in b[:256] and b"<Product_" not in b[:8192]:
        raise NotAProduct("what the server sent is not a PDS4 label")


def _download(url: str, dst: Path, get: Callable[[str], bytes], tries: int = 3) -> int:
    for k in range(tries):
        try:
            b = get(url)
            check_download(dst.name, b)
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(b)
            tmp.replace(dst)
            return len(b)
        except NotAProduct as e:                                       # the same answer every time: no second try
            raise NotAProduct(f"{e} ({url})") from None
        except Exception:                                              # noqa: BLE001 - the last try re-raises
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    return 0


def fetch_products(names: Iterable[str], root: PathLike, get: Callable[[str], bytes] = _get, base: str = BASE,
                   labels: bool = True, stop_on_failure: bool = False, tries: int = 3) -> Dict[str, Any]:
    """Download the named products (``.IMG``; with their ``.xml`` labels) into ``root`` in the archive layout.
    ``stop_on_failure``: stop at the first product that cannot be had (the example set needs them all).
    A file on disk that holds a web page (see the module's text) counts as missing: it is downloaded again, and
    removed when that fails.
    Returns {"downloaded", "kept", "replaced", "bytes", "failed": [(name, error)], "files": [paths]}."""
    rep: Dict[str, Any] = {"downloaded": 0, "kept": 0, "replaced": 0, "bytes": 0, "failed": [], "files": []}
    for n in names:
        if stop_on_failure and rep["failed"]:
            break
        cam, sol = camera_of(n), sol_of(n)
        folder = local_folder(root, cam, sol)
        folder.mkdir(parents=True, exist_ok=True)
        stem = Path(n).name.rsplit(".", 1)[0]
        url = product_folder_url(n, base)
        for ext in ((".IMG", ".xml") if labels else (".IMG",)):
            dst = folder / (stem + ext)
            bad = dst.is_file() and is_web_page_file(dst)
            if dst.is_file() and dst.stat().st_size > 0 and not bad:
                rep["kept"] += 1
                rep["files"].append(str(dst))
                continue
            if bad:
                log.warning("%s holds a web page, not the product (saved by a version before 1.1.5): downloading it again", dst)
            try:
                rep["bytes"] += _download(url + stem + ext, dst, get, tries=tries)
                rep["downloaded"] += 1
                rep["replaced"] += int(bad)
                rep["files"].append(str(dst))
            except Exception as e:                                     # noqa: BLE001
                if bad:
                    dst.unlink(missing_ok=True)                        # a web page under a product's name helps nobody
                if ext == ".IMG":
                    rep["failed"].append((stem + ext, f"{type(e).__name__}: {e}"))
                    break
                log.info("%s: no label (%s)", stem, e)                 # the product is usable without it
    return rep


def fetch_sols(root: PathLike, sols: Sequence[int], cameras: Sequence[str] = ("ncam",), product: str = "RAD",
               match: Optional[str] = None, list_only: bool = False, get: Callable[[str], bytes] = _get,
               base: str = BASE) -> Dict[str, Any]:
    """Every ``product`` (RAD) ``.IMG`` of the sols and cameras (names containing ``match``, when given), into
    ``root``.  ``list_only``: the names only.  Returns {"sols": {sol: {camera: n}}, "names": [...], and
    fetch_products' counts}."""
    rep: Dict[str, Any] = {"sols": {}, "names": [], "missing_folders": []}
    for sol in sols:
        for cam in cameras:
            url = folder_url(cam, sol, base, product=product)
            try:
                names = listing(url, get)
            except Exception as e:                                     # noqa: BLE001
                rep["missing_folders"].append(f"{url} ({type(e).__name__})")
                continue
            want = [n for n in names if n.upper().endswith(".IMG") and f"{product.upper()}_" in n.upper()
                    and (not match or match.upper() in n.upper())]
            rep["sols"].setdefault(int(sol), {})[cam] = len(want)
            rep["names"] += want
    if not list_only and rep["names"]:
        rep.update(fetch_products(rep["names"], root, get, base))
    return rep


def default_root() -> Optional[Path]:
    from . import env as rpp_env
    v = rpp_env.get("RPP_PDS")
    return Path(v) if v else None


def add_parser(sub) -> None:
    p = sub.add_parser("pds", help="0.99.5: Mars 2020 products from the PDS Imaging Node into the local archive")
    p.add_argument("what", choices=("fetch",))
    p.add_argument("--sols", nargs="+", type=int, required=True, help="FIRST LAST, or a list of sols")
    p.add_argument("--cameras", nargs="+", default=["ncam"], choices=sorted(COLLECTIONS),
                   help="ncam (default), fcam, rcam, zcam")
    p.add_argument("--match", default=None, help="only names containing this (e.g. NCAM03 or ZCAM03381)")
    p.add_argument("--product", default="RAD", help="the product type in the name (default RAD)")
    p.add_argument("--dest", default=None, help="the archive root (default RPP_PDS)")
    p.add_argument("--list", action="store_true", help="what the PDS has; nothing downloaded")


def cmd_pds(a) -> int:
    sols = [int(x) for x in a.sols]
    if len(sols) == 2 and sols[1] > sols[0] + 1:
        sols = list(range(sols[0], sols[1] + 1))
    root = Path(a.dest) if a.dest else default_root()
    if root is None and not a.list:
        print("ERROR: --dest (or RPP_PDS) is required")
        return 2
    rep = fetch_sols(root or Path("."), sols, a.cameras, a.product, a.match, a.list)
    for sol, by in sorted(rep["sols"].items()):
        print(f"sol {sol}: " + ", ".join(f"{c} {n}" for c, n in by.items()))
    for m in rep["missing_folders"]:
        print(f"not on the PDS (or not reachable): {m}")
    if not a.list:
        print(f"{rep.get('downloaded', 0)} files downloaded ({rep.get('bytes', 0) / 1e6:.0f} MB), {rep.get('kept', 0)} already "
              f"there, {len(rep.get('failed', []))} failed, into {root}")
        if rep.get("replaced"):
            print(f"{rep['replaced']} of them replace files that held a web page instead of the product (saved by a "
                  f"version before 1.1.5)")
        for n, why in rep.get("failed", [])[:10]:
            print(f"failed: {n} ({why})")
        if rep["missing_folders"] and not rep["names"]:
            print("nothing could be listed: the PDS Imaging Node was not reached from this computer (check the "
                  "connection, or a proxy that blocks it), or these sols have no such products")
        if rep.get("failed") or not rep["names"]:
            print("run the same command again to go on: the files already there are kept")
    return 0 if rep["names"] and not rep.get("failed") else 1
