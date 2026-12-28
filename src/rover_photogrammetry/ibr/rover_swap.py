"""
A station's rover shown with another station's texture (1.1.2).

Christian, 5 Dec 2026, 10:39: "Leave the existing zcam sites and hide the rest until related remade. Give the zcam
Rover texture is ugly, so swap out with the nearest sites good texture until they are remade."  A Mastcam-Z station's
frames are not a deck pan, so its rover part (``<prefix>_station_mesh_rover.npz`` / ``.jpg``, :mod:`rover_photogrammetry.ibr.station_mesh`)
is textured from few, oblique views; the Navcam stations remade by 1.1.1 and later carry a good one.

The rover is the same Perseverance model at both stations, so the texture can be carried over on the parts that sit
the same on the rover's body.  Both rovers are brought into the rover's own frame (``rover_deck.json``:
``R_block_from_rnav``, ``t_block_from_rnav``; the station's page frame from its ``ods.json`` ``station``: pivot, east,
up, north in the block); a few rounds of a rigid fit on the triangles' centers take out what the two poses leave.
A triangle of this station whose nearest triangle of the other lies within ``MATCH_M``, faces the same way and is
of about the same size takes that triangle's texture coordinates (corner to nearest corner) and the other's picture.
The rest - the arm, the mast head and the wheels where they stand otherwise, and any part the other station never
saw - keeps this station's own texture.  The geometry is this station's throughout: the arm stays where it is.

The light is the other station's (its time of day, its shadows on the deck): a stand-in until the station is made again.

``python -m rover_photogrammetry.ibr.rover_swap RECIPIENT_WITH_ROVER DONOR_WITH_ROVER OUT.glb``
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
log = logging.getLogger(__name__)

MATCH_M = 0.012               # a triangle's center within this of the other's (after the rigid fit)
NORMAL_DOT = 0.9              # and facing the same way
AREA_RATIO = (0.5, 2.0)       # and of about the same size
FIT_ROUNDS = 5
FIT_TRIM_M = (0.08, 0.04, 0.02, 0.012, 0.012)   # the pairs a round of the rigid fit uses: centers nearer than this
SUFFIX = "rover_surface_from_{donor}.glb"


def station_frame(with_rover: PathLike) -> Dict[str, np.ndarray]:
    """{"pivot", "e", "u", "n" (the page frame in the block), "R", "t" (block from the rover's frame)} of a station's
    ``with_rover`` folder; ValueError when a record is missing."""
    d = Path(with_rover)
    st = None
    for j in [*sorted(d.glob("*ods.json")), *sorted(d.parent.glob("*ods.json"))]:
        try:
            st = json.loads(j.read_text(encoding="utf-8")).get("station")
        except (OSError, ValueError):
            continue
        if st and st.get("pivot_block_m"):
            break
        st = None
    if not st:
        raise ValueError(f"{d}: no ods.json with the station's frame")
    deck = d / "rover_deck.json"
    if not deck.is_file():
        raise ValueError(f"{d}: no rover_deck.json (the rover's pose)")
    dk = json.loads(deck.read_text(encoding="utf-8"))
    return {"pivot": np.asarray(st["pivot_block_m"], float), "e": np.asarray(st["east_block"], float),
            "u": np.asarray(st["up_block"], float), "n": np.asarray(st["north_block"], float),
            "R": np.asarray(dk["R_block_from_rnav"], float), "t": np.asarray(dk["t_block_from_rnav"], float)}


def page_to_rover(V: np.ndarray, fr: Dict[str, np.ndarray]) -> np.ndarray:
    """Points (n, 3) in the page's frame about the pivot (x east, y up, z south) -> the rover's frame."""
    V = np.asarray(V, float)
    X = fr["pivot"] + V[:, :1] * fr["e"] + V[:, 1:2] * fr["u"] - V[:, 2:3] * fr["n"]
    return (X - fr["t"]) @ fr["R"]


def load_part(with_rover: PathLike) -> Optional[Dict[str, Any]]:
    """{"V", "F", "uv", "jpg" (path), "record"} of a folder's rover part; None without one."""
    from .station_mesh import _part_files
    rp = _part_files(Path(with_rover), "rover")
    if rp is None:
        return None
    with np.load(rp[0]) as z:
        V, F, uv = np.asarray(z["V"], float), np.asarray(z["F"], np.int64), np.asarray(z["uv"], float)
    try:
        rec = json.loads(rp[2].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = {}
    return {"V": V, "F": F, "uv": uv, "jpg": rp[1], "record": rec}


def _tri(V: np.ndarray, F: np.ndarray):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return (a + b + c) / 3.0, cr / np.maximum(2 * area, 1e-12)[:, None], area


def _rigid(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R A + t - B| (Kabsch)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def match(Vr: np.ndarray, Fr: np.ndarray, Vd: np.ndarray, Fd: np.ndarray) -> Dict[str, Any]:
    """Recipient triangles (Vr, Fr; rover frame) matched to donor triangles (Vd, Fd; rover frame): {"idx" (donor
    triangle per recipient triangle, -1 none), "R", "t" (donor -> recipient refinement), "rms_m", "pairs"}."""
    from scipy.spatial import cKDTree
    cr, nr, ar = _tri(Vr, Fr)
    cd, nd, ad = _tri(Vd, Fd)
    R, t = np.eye(3), np.zeros(3)
    tree_r = cKDTree(cr)
    rms, pairs = float("nan"), 0
    for k in range(FIT_ROUNDS):
        moved = cd @ R.T + t
        dist, j = tree_r.query(moved, distance_upper_bound=FIT_TRIM_M[min(k, len(FIT_TRIM_M) - 1)])
        ok = np.isfinite(dist)
        if ok.sum() < 100:
            break
        w = ok & (dist <= np.percentile(dist[ok], 90))
        Rk, tk = _rigid(moved[w], cr[j[w]])
        R, t = Rk @ R, Rk @ t + tk
        pairs, rms = int(w.sum()), float(np.sqrt(np.mean(dist[w] ** 2)))
    moved_c, moved_n = cd @ R.T + t, nd @ R.T
    dist, j = cKDTree(moved_c).query(cr, distance_upper_bound=MATCH_M)
    ok = np.isfinite(dist)
    jj = np.where(ok, j, 0)
    ok &= np.einsum("ij,ij->i", nr, moved_n[jj]) >= NORMAL_DOT
    ratio = ar / np.maximum(ad[jj], 1e-12)
    ok &= (ratio >= AREA_RATIO[0]) & (ratio <= AREA_RATIO[1])
    return {"idx": np.where(ok, j, -1), "R": R, "t": t, "rms_m": rms, "pairs": pairs,
            "area_share": float(ar[ok].sum() / max(ar.sum(), 1e-12))}


def swap(recipient: PathLike, donor: PathLike, out: Optional[PathLike] = None) -> Dict[str, Any]:
    """The rover surface of ``recipient`` (a ``with_rover`` folder) with ``donor``'s texture where the two sit the same
    on the rover (see the module): writes ``out`` (default ``<prefix>_rover_surface_from_<donor station>.glb`` in the
    recipient's folder) and a ``.json`` record beside it; returns the record."""
    from .station_mesh import glb_bytes as mesh_glb, glb_texture
    from .rover_surface import model_in_page
    t0 = time.time()
    rdir, ddir = Path(recipient), Path(donor)
    dname = ddir.parent.name
    dp = load_part(ddir)
    if dp is None:
        raise ValueError(f"{ddir}: no rover part to take the texture from")
    fr_r, fr_d = station_frame(rdir), station_frame(ddir)
    rp = load_part(rdir)
    if rp is not None:
        Vp, Fp, uvp = rp["V"], rp["F"], rp["uv"]
    else:                                                        # no own part: the model of the mesh, no texture of its own
        st = json.loads(next(iter([*sorted(rdir.glob("*ods.json")), *sorted(rdir.parent.glob("*ods.json"))])).read_text(encoding="utf-8"))["station"]
        mod = model_in_page(rdir, st)
        if mod is None:
            raise ValueError(f"{rdir}: neither a rover part nor the model in mesh.ply")
        Vp, Fp, uvp = np.asarray(mod[0], float), np.asarray(mod[1], np.int64), None
    m = match(page_to_rover(Vp, fr_r), Fp, page_to_rover(dp["V"], fr_d), dp["F"])
    idx = m["idx"]
    hit = idx >= 0
    # matched: this station's corners, the donor triangle's texture coordinates corner to nearest corner
    Vd_r = page_to_rover(dp["V"], fr_d) @ m["R"].T + m["t"]
    Vr_r = page_to_rover(Vp, fr_r)
    Fa = Fp[hit]
    Fd = dp["F"][idx[hit]]
    cr = Vr_r[Fa]                                                # (k, 3, 3) recipient corners, rover frame
    cd = Vd_r[Fd]                                                # (k, 3, 3) donor corners
    dd = np.linalg.norm(cr[:, :, None, :] - cd[:, None, :, :], axis=3)     # (k, 3 recipient, 3 donor)
    near = dd.argmin(axis=2)
    uva = dp["uv"][np.take_along_axis(Fd, near, axis=1)].reshape(-1, 2)
    VA = Vp[Fa].reshape(-1, 3)
    FA = np.arange(len(VA), dtype=np.int64).reshape(-1, 3)
    parts = [("rover", VA.astype(np.float32), FA.astype(np.uint32), uva.astype(np.float32), glb_texture(dp["jpg"], "rover"))]
    n_own = int((~hit).sum())
    if n_own:
        Fb = Fp[~hit]
        VB = Vp[Fb].reshape(-1, 3)
        FB = np.arange(len(VB), dtype=np.int64).reshape(-1, 3)
        if uvp is not None:
            uvb = uvp[Fb].reshape(-1, 2)
            parts.append(("rover", VB.astype(np.float32), FB.astype(np.uint32), uvb.astype(np.float32), glb_texture(rp["jpg"], "rover")))
        else:                                                    # the donor's gray cell (its atlas keeps one at the origin)
            uvb = np.full((len(VB), 2), 0.0005)
            parts.append(("rover", VB.astype(np.float32), FB.astype(np.uint32), uvb.astype(np.float32), "rover"))
    prefix = rdir.parent.name
    glb = Path(out) if out else rdir / f"{prefix}_{SUFFIX.format(donor=dname)}"
    rec = {"recipient": prefix, "donor": dname, "triangles": int(len(Fp)), "triangles_from_donor": int(hit.sum()),
           "area_share_from_donor": round(m["area_share"], 4), "own_triangles": n_own,
           "own_texture": rp is not None, "rigid_fit_rms_mm": round(1e3 * m["rms_m"], 2), "rigid_fit_pairs": m["pairs"],
           "rigid_fit_rotation_mdeg": round(float(np.degrees(np.arccos(np.clip((np.trace(m["R"]) - 1) / 2, -1, 1))) * 1e3), 2),
           "rigid_fit_shift_mm": round(1e3 * float(np.linalg.norm(m["t"])), 2),
           "donor_texture": Path(dp["jpg"]).name, "donor_textured_share": dp["record"].get("textured_share"),
           "match_m": MATCH_M, "note": "the recipient's geometry; the donor's texture where the triangles sit the same on the "
                                        "rover; the donor's light (1.1.2: Christian, 5 Dec 2026)"}
    glb.write_bytes(mesh_glb(parts, {"rover_surface": {"source": "rover_swap", "frame": "meters about the pivot: x east, y up, z south",
                                                       "texture_from": dname}}))
    rec.update(file=glb.name, bytes=glb.stat().st_size, seconds=round(time.time() - t0, 1))
    glb.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("rover swap: %s with %s's texture on %.0f %% of the rover's area (%d of %d triangles; rigid fit %.1f mm, %.1f mdeg)",
             prefix, dname, 100 * m["area_share"], int(hit.sum()), len(Fp), 1e3 * m["rms_m"], rec["rigid_fit_rotation_mdeg"])
    return rec


def sol_of(label: str) -> Optional[int]:
    m = re.match(r"Sol(\d+)", str(label))
    return int(m.group(1)) if m else None


def good_donor(station_out: PathLike) -> bool:
    """A station whose rover texture may be lent: a Navcam station (not a Mastcam-Z version) made by 1.1.1 or later,
    with a rover part of its own (not copied), and a model check without a flag on measured terrain."""
    d = Path(station_out)
    if re.search(r"_Z\d+$", d.name):
        return False
    p = load_part(d / "with_rover")
    if p is None or p["record"].get("copied_from"):
        return False
    try:
        sw = str(json.loads((d / "ods.json").read_text(encoding="utf-8")).get("software") or "")
    except (OSError, ValueError):
        return False
    v = tuple(int(x) for x in re.findall(r"\d+", sw)[:3])
    if v < (1, 1, 1):
        return False
    from .single_sites import passed_check
    return passed_check(d, d.name)[0]


def nearest_donor(label: str, candidates: Sequence[str]) -> Optional[str]:
    """The candidate nearest in sol (the rover's dust and wear change with time; ties: the later one)."""
    s = sol_of(label)
    c = [(abs(sol_of(x) - s), -sol_of(x), x) for x in candidates if sol_of(x) is not None] if s is not None else []
    return min(c)[2] if c else None


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.rover_swap", description=__doc__.split("\n\n")[1])
    p.add_argument("recipient"), p.add_argument("donor"), p.add_argument("out", nargs="?")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(swap(a.recipient, a.donor, a.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
