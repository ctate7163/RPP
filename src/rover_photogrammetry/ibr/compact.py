"""rover_photogrammetry.ibr.compact - small copies of the 3D files for the viewer: the same triangles, their geometry compressed.

(27 Dec 2026, Christian: "Are there efficient ways to compress the 3d shape itself?"; on the crack that rounding could open
where the far hills meet the terrain: "Watch out for this"; "Use the .08 mm grid. Sharpen the rover grid too.")

Beside a station's ``*_station_scape.glb`` and ``*_rover_surface.glb`` a ``<stem>_compact.glb`` is written.  At Sol1454 55.6 MB
become 25.9: the pictures (19.4 MB) as they are, the shape 36.1 -> 6.4 MB.

- **Every triangle is kept**, wound the same way.  Vertices stay split where the file has them split, but for the triangles that
  share no corner with another (the rover, the steep faces' own patches): their equal corners are joined, and the primitive's
  ``extras.flat_from`` says where these triangles begin, so that the page can shade them flat in the normal view as before.
- **One lattice for everything that touches.**  A position is rounded to :data:`STEP_BITS` about the pivot: 2^-14 m (0.061 mm) for the
  terrain and the far land.  The rounding depends on the coordinate alone, not on the part it is in, so a point that two parts
  share is the same point after it, to the last bit: no crack can open between them.  The rover, which shares no point with the
  ground, has a lattice of its own, 2^-16 m (0.015 mm); if a rover ever does share one, it takes the ground's.  Beyond 512 m the step
  doubles with each doubling of the coordinate (24 bits are kept), the same rule for every part.
- Texture coordinates are rounded to 16 bits (at most 0.06 px of an 8192 px picture); the pictures are copied byte for byte.
- **A second one for headsets and phones**, ``<stem>_compact_8k.glb``, where the terrain's picture is larger than :data:`SMALL_PX` (16384 px at
  the Mastcam-Z and full-resolution Navcam stations: 1.4 GB of graphics memory with its mipmaps, which a Quest 3 cannot spare): the same
  shape with that picture reduced to 8192 px (a quarter of the memory, a third of the download).

The file is a standard glTF with ``EXT_meshopt_compression`` (positions with its exponential filter).  The ``.glb`` it was made from is
not changed: it stays the download, and what the page takes when there is no small copy or it does not open.

A full 3D file whose far land is not one surface with the terrain gets no small copy: the page draws that far land without a depth
test, in the stored order of its triangles, and a small copy orders them anew.

The compressor is meshoptimizer's WebAssembly build (``rover_photogrammetry/data/meshopt_encoder.wasm``) run by the ``wasmtime`` package, as the KTX2
encoder is.  Each file is read back and compared with the original (:func:`check`) before it gets its name; one that does not pass
is not kept.  ``RPP_COMPACT`` = 0 turns it off.

    python -m rover_photogrammetry.ibr.compact D:\\rover_stations\\Sol1454 [...] [--force]
"""
from __future__ import annotations

import json
import logging
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .. import env as rpp_env

log = logging.getLogger("rover_photogrammetry.ibr")
PathLike = Union[str, Path]

VERSION = 1
SUFFIX, SUFFIX_8K = "_compact.glb", "_compact_8k.glb"
SKIN_8K = "_8k.jpg"                                              # a color skin reduced for them (small_picture)
SMALL_PX = 8192                                                  # a headset's and a phone's largest picture
JPEG_QUALITY = 90                                                # as the pictures of the 3D files (rover_photogrammetry.ibr.station_mesh)
RECORD = "compact.json"
STEP_BITS = 14                                                   # the lattice: 2^-14 m = 0.061 mm
ROVER_STEP_BITS = 16                                             # the rover's own: 2^-16 m = 0.015 mm
ROVER = "rover"
GLB_PATTERNS = ("*_station_scape.glb", "*_rover_surface.glb")
EXT = "EXT_meshopt_compression"
F32, U16, U32 = 5126, 5123, 5125
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, U16: np.uint16, U32: np.uint32, F32: np.float32}


# ---------------------------------------------------------------- meshoptimizer through wasmtime
class _Wasm:
    """One instance of a meshoptimizer module; each call below takes a new one, so its memory goes with it."""

    def __init__(self, name: str):
        import wasmtime
        eng = wasmtime.Engine()
        self.store = wasmtime.Store(eng)
        f = Path(__file__).resolve().parents[1] / "data" / name
        self.ex = wasmtime.Instance(self.store, wasmtime.Module.from_file(eng, str(f)), []).exports(self.store)
        self("__wasm_call_ctors")

    def __call__(self, name: str, *a):
        return self.ex[name](self.store, *a)

    def room(self, n: int) -> int:
        return self("sbrk", (int(n) + 15) // 16 * 16) & 0xFFFFFFFF

    def put(self, data: np.ndarray) -> int:
        b = np.ascontiguousarray(data).tobytes()
        p = self.room(len(b))
        self.ex["memory"].write(self.store, b, p)
        return p

    def get(self, p: int, n: int) -> bytes:
        return bytes(self.ex["memory"].read(self.store, p, p + n))


def switched_off() -> bool:
    """RPP_COMPACT=0: no small copies."""
    return str(rpp_env.get("RPP_COMPACT") or "1").strip().lower() in ("0", "off", "no", "false")


def available() -> Tuple[bool, str]:
    """(can small copies be made here, with what or why not)."""
    if switched_off():
        return False, "RPP_COMPACT is 0"
    import importlib.util
    if importlib.util.find_spec("wasmtime") is None:
        return False, "the wasmtime package is not installed"
    return True, "meshoptimizer 1.3 (wasmtime)"


def _by_locality(tri: np.ndarray, n: int) -> np.ndarray:
    """The triangles (indices of ``n`` vertices) in an order that compresses well and draws with few vertex runs."""
    if not len(tri):
        return tri
    w = _Wasm("meshopt_encoder.wasm")
    ip = w.put(tri.astype(np.uint32))
    w("meshopt_optimizeVertexCacheStrip", ip, ip, len(tri), n)
    return np.frombuffer(w.get(ip, 4 * len(tri)), np.uint32)


def _by_first_use(tri: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """(triangles, order): the vertices numbered as the triangles first use them; ``order[new] = old``."""
    used, first = np.unique(tri, return_index=True)
    order = used[np.argsort(first, kind="stable")].astype(np.int64)
    new = np.full(n, 0, np.uint32)
    new[order] = np.arange(len(order), dtype=np.uint32)
    return new[tri], order


def _encode(data: np.ndarray, count: int, stride: int, triangles: bool = False) -> bytes:
    w = _Wasm("meshopt_encoder.wasm")
    if triangles:
        w("meshopt_encodeIndexVersion", 1)
        bound = w("meshopt_encodeIndexBufferBound", count, int(data.max()) + 1)
        tp = w.room(bound)
        n = w("meshopt_encodeIndexBuffer", tp, bound, w.put(data.astype(np.uint32)), count)
    else:
        bound = w("meshopt_encodeVertexBufferBound", count, stride)
        tp = w.room(bound)
        n = w("meshopt_encodeVertexBufferLevel", tp, bound, w.put(data), count, stride, 2, 0)       # version 0: what the extension allows
    if n <= 0:
        raise RuntimeError("meshoptimizer could not encode")
    return w.get(tp, n)


def _decode(src: bytes, count: int, stride: int, mode: str, filt: str) -> bytes:
    w = _Wasm("meshopt_decoder.wasm")
    tp, sp = w.room(count * stride), w.put(np.frombuffer(src, np.uint8))
    rc = w("meshopt_decodeIndexBuffer" if mode == "TRIANGLES" else "meshopt_decodeVertexBuffer", tp, count, stride, sp, len(src))
    if rc:
        raise RuntimeError(f"meshoptimizer could not decode ({rc})")
    if filt == "EXPONENTIAL":
        w("meshopt_decodeFilterExp", tp, count, stride)
    return w.get(tp, count * stride)


# ---------------------------------------------------------------- the rounding
def pack(xyz: np.ndarray, bits: int = STEP_BITS) -> np.ndarray:
    """Coordinates (m) as the exponential filter's 32-bit integers: 8 bits of exponent, 24 of mantissa.  The exponent is
    ``-bits`` wherever the mantissa has room, else the next that has: the result depends on the coordinate and ``bits`` alone."""
    v = np.asarray(xyz, np.float64)
    if not np.isfinite(v).all():
        raise ValueError("a position is not finite")
    e = np.full(v.shape, -int(bits), np.int64)
    m = np.rint(np.ldexp(v, int(bits))).astype(np.int64)
    while True:
        big = np.abs(m) > (1 << 23) - 1
        if not big.any():
            return (((e & 0xFF) << 24) | (m & 0xFFFFFF)).astype(np.uint32)
        e[big] += 1
        m[big] = np.rint(np.ldexp(v[big], -e[big])).astype(np.int64)


def unpack(q: np.ndarray) -> np.ndarray:
    """:func:`pack` undone: float32 coordinates, exact."""
    q = np.asarray(q, np.uint32)
    m, e = (q & 0xFFFFFF).astype(np.int64), (q >> 24).astype(np.int64)
    m, e = np.where(m >= 1 << 23, m - (1 << 24), m), np.where(e >= 128, e - 256, e)
    return np.ldexp(m.astype(np.float64), e).astype(np.float32)


def pack_uv(uv: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(uv, np.float64) * 65535).astype(np.uint32)


# ---------------------------------------------------------------- reading a .glb
def read_glb(path: PathLike) -> Tuple[Dict[str, Any], bytes]:
    """(its JSON, its binary chunk)."""
    b = Path(path).read_bytes()
    if b[:4] != b"glTF" or struct.unpack("<I", b[8:12])[0] != len(b):
        raise ValueError(f"{Path(path).name} is not a whole .glb file")
    n = struct.unpack("<I", b[12:16])[0]
    o = 20 + n
    size = struct.unpack("<I", b[o:o + 4])[0] if len(b) > o else 0
    return json.loads(b[20:o].decode("utf-8")), b[o + 8:o + 8 + size]


def accessor(j: Dict[str, Any], data: bytes, i: int) -> np.ndarray:
    """An accessor's values as a reader gets them: decompressed, normalized integers as numbers from 0 to 1."""
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    k, t = NCOMP[a["type"]], np.dtype(DTYPE[a["componentType"]])
    c = (v.get("extensions") or {}).get(EXT)
    if c:
        o = c.get("byteOffset", 0)
        raw, stride, off = _decode(data[o:o + c["byteLength"]], c["count"], c["byteStride"], c["mode"], c.get("filter", "NONE")), c["byteStride"], a.get("byteOffset", 0)
    else:
        raw, stride, off = data, v.get("byteStride") or k * t.itemsize, v.get("byteOffset", 0) + a.get("byteOffset", 0)
    if stride != k * t.itemsize:
        raise ValueError("interleaved values are not read here")
    out = np.frombuffer(raw, t, a["count"] * k, off).reshape(-1, k)
    if a.get("normalized"):
        out = (out.astype(np.float64) / np.iinfo(t).max).astype(np.float32)
    return out if k > 1 else out[:, 0]


def _parts(j: Dict[str, Any], data: bytes) -> List[Dict[str, Any]]:
    """The parts of a file: name, positions, texture coordinates, triangles, and which triangles share no corner."""
    out = []
    for me in j["meshes"]:
        for pr in me["primitives"]:
            name = me.get("name") or "mesh"
            if pr.get("mode", 4) != 4 or "indices" not in pr or set(pr["attributes"]) - {"POSITION", "TEXCOORD_0"}:
                raise ValueError(f"part {name}: {sorted(pr['attributes'])}, mode {pr.get('mode', 4)} is not known here")
            xyz = accessor(j, data, pr["attributes"]["POSITION"])
            tri = accessor(j, data, pr["indices"]).astype(np.int64)
            uv = accessor(j, data, pr["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in pr["attributes"] else None
            flat = (pr.get("extras") or {}).get("flat_from")
            if flat is None:                                     # as rpp writes its files: corners of their own or not
                alone = (np.bincount(tri, minlength=len(xyz))[tri.reshape(-1, 3)] == 1).all(axis=1)
            else:
                alone = np.arange(len(tri) // 3) >= flat // 3
            out.append({"name": name, "xyz": xyz, "uv": uv, "tri": tri, "alone": alone, "primitive": pr})
    return out


def shared_points(parts: Sequence[Dict[str, Any]]) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """For every two parts with a point in common: (a, b, vertices of a, vertices of b), one of each per point."""
    keys = [np.ascontiguousarray(p["xyz"] + 0.0).view("V12").ravel() for p in parts]           # (+ 0.0: -0 and 0 are one place)
    out = []
    for a in range(len(parts)):
        for b in range(a + 1, len(parts)):
            _, ia, ib = np.intersect1d(keys[a], keys[b], return_indices=True)
            if len(ia):
                out.append((a, b, ia, ib))
    return out


def lattice(parts: Sequence[Dict[str, Any]]) -> List[int]:
    """Each part's step (bits): the rover's own where it stands apart from every other part."""
    touch = {i for a, b, _, _ in shared_points(parts) for i in (a, b)}
    return [ROVER_STEP_BITS if p["name"] == ROVER and i not in touch else STEP_BITS for i, p in enumerate(parts)]


def one_surface(j: Dict[str, Any]) -> bool:
    ex = ((j.get("asset") or {}).get("extras") or {}).get("station_scape")
    return ex is None or bool(ex.get("one_surface")) or not any(m.get("name") == "horizon" for m in j["meshes"])


# ---------------------------------------------------------------- the small copy
def reduced(picture: bytes, side: int = SMALL_PX) -> Tuple[bytes, Optional[Dict[str, Any]]]:
    """The picture with its longer side at most ``side`` (JPEG, averaged over the area) and what was done; one that is small enough as it is."""
    import cv2
    img = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("a picture could not be read")
    h, w = img.shape[:2]
    if max(h, w) <= side:
        return picture, None
    k = side / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    del img
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    back = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else None
    if back is None or back.shape != small.shape:
        raise RuntimeError("a reduced picture could not be written")
    off = float(cv2.absdiff(back, small).mean())
    if off > 20:                                                 # (1 to 2 on real terrain)
        raise RuntimeError(f"a reduced picture is {off:.1f} levels off")
    return enc.tobytes(), {"from": [w, h], "to": [small.shape[1], small.shape[0]], "levels_off": round(off, 2)}


def small_picture(jpg: PathLike, out: Optional[PathLike] = None) -> Optional[Path]:
    """``<stem>_8k.jpg``: a color skin whose picture is larger than :data:`SMALL_PX`, reduced to it for headsets and phones; made here when
    missing or older than ``jpg``.  None: it is small enough as it is, or no copy could be made - the page then takes the full one and
    reduces it as it opens it."""
    from .xmp import image_size
    jpg = Path(jpg)
    dst = Path(out) if out else jpg.with_name(jpg.stem + SKIN_8K)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        if switched_off() or max(image_size(jpg)) <= SMALL_PX:
            return None
        if not (dst.is_file() and dst.stat().st_mtime >= jpg.stat().st_mtime):
            t0 = time.time()
            picture, how = reduced(jpg.read_bytes(), SMALL_PX)
            tmp.write_bytes(picture)
            tmp.replace(dst)
            log.info("compact: %s - %.1f MB (was %.1f), %d px (was %d) (%.1f s)", dst.name, dst.stat().st_size / 1e6, jpg.stat().st_size / 1e6,
                     max(how["to"]), max(how["from"]), time.time() - t0)
        return dst
    except Exception as e:                                       # noqa: BLE001 - the full picture is served
        tmp.unlink(missing_ok=True)
        log.warning("compact: no small copy of %s (%s: %s)", jpg.name, type(e).__name__, str(e)[:200])
        return None


def make(glb: PathLike, out: Optional[PathLike] = None) -> Dict[str, Dict[str, Any]]:
    """The small copies of ``glb``: {file name: its record (sizes, the check)} - ``<stem>_compact.glb`` (``out``), and ``..._8k.glb`` when a
    picture is larger than :data:`SMALL_PX`.  Raises when one cannot be made or is not the same model; then neither is left."""
    glb = Path(glb)
    dst = Path(out) if out else glb.with_name(glb.stem + SUFFIX)
    dst8 = dst.with_name(dst.stem + "_8k.glb")
    t0 = time.time()
    j, data = read_glb(glb)
    if not one_surface(j):
        raise ValueError("its far land is not one surface with the terrain: the page draws that in the stored order")
    new = json.loads(json.dumps(j))
    chunks: List[bytes] = []
    views: List[Dict[str, Any]] = []
    accs: List[Dict[str, Any]] = []
    at, plain = [0], [0]                                         # bytes in the file; bytes the compressed views stand for

    def add(b: bytes) -> int:
        o, b = at[0], b + b"\0" * (-len(b) % 4)
        chunks.append(b)
        at[0] += len(b)
        return o

    def packed(raw: np.ndarray, count: int, stride: int, mode: str, target: int, filt: Optional[str] = None) -> int:
        b = _encode(raw, count, stride, mode == "TRIANGLES")
        ext: Dict[str, Any] = {"buffer": 0, "byteOffset": add(b), "byteLength": len(b), "byteStride": stride, "count": count, "mode": mode}
        if filt:
            ext["filter"] = filt
        v: Dict[str, Any] = {"buffer": 1, "byteOffset": plain[0], "byteLength": count * stride, "target": target, "extensions": {EXT: ext}}
        if mode == "ATTRIBUTES":
            v["byteStride"] = stride
        plain[0] += count * stride
        views.append(v)
        return len(views) - 1

    parts, rec_parts = _parts(j, data), {}
    steps = lattice(parts)
    prims = [pr for me in new["meshes"] for pr in me["primitives"]]
    for p, bits, pr in zip(parts, steps, prims):
        cols = [pack(p["xyz"], bits)]
        if p["uv"] is not None:
            if p["uv"].min() < 0 or p["uv"].max() > 1:
                raise ValueError(f"part {p['name']}: texture coordinates outside 0 to 1")
            cols.append(pack_uv(p["uv"]))
        row = np.ascontiguousarray(np.concatenate(cols, axis=1))
        tri, n = p["tri"].reshape(-1, 3), len(row)
        alone = p["alone"]
        both = [tri[~alone].ravel(), tri[alone].ravel()]
        if len(both[1]):                                         # the corners nobody shares: one of each kind is enough
            _, first, inv = np.unique(row[both[1]].view([("", row.dtype)] * row.shape[1]).ravel(), return_index=True, return_inverse=True)
            both[1] = both[1][first][inv.reshape(-1)]
        idx, order = _by_first_use(np.concatenate([_by_locality(t, n) for t in both]).astype(np.int64), n)
        row, n = row[order], len(order)
        x = unpack(row[:, :3])
        accs.append({"bufferView": packed(row[:, :3], n, 12, "ATTRIBUTES", 34962, "EXPONENTIAL"), "componentType": F32, "count": n, "type": "VEC3",
                     "min": [float(c) for c in x.min(0)], "max": [float(c) for c in x.max(0)]})
        attr = {"POSITION": len(accs) - 1}
        if p["uv"] is not None:
            accs.append({"bufferView": packed(row[:, 3:5].astype(np.uint16), n, 4, "ATTRIBUTES", 34962), "componentType": U16, "normalized": True,
                         "count": n, "type": "VEC2"})
            attr["TEXCOORD_0"] = len(accs) - 1
        accs.append({"bufferView": packed(idx, len(idx), 4, "TRIANGLES", 34963), "componentType": U32, "count": len(idx), "type": "SCALAR"})
        pr["attributes"], pr["indices"] = attr, len(accs) - 1
        pr["extras"] = dict(pr.get("extras") or {}, flat_from=int(len(both[0])))
        rec_parts[p["name"]] = {"triangles": len(idx) // 3, "vertices": n, "vertices_before": len(p["xyz"]), "step_mm": round(1000 * 2.0 ** -bits, 4)}
    new["accessors"] = accs
    for key in ("extensionsUsed", "extensionsRequired"):
        new[key] = sorted(set(new.get(key) or []) | {EXT})
    pictures, out_rec = _pictures(j, data), {}

    def write(to: Path, pics: Sequence[bytes], more: Dict[str, Any]) -> None:
        n_chunks, n_views, end = len(chunks), len(views), at[0]
        for im, b in zip(new.get("images") or [], pics):
            views.append({"buffer": 0, "byteOffset": add(b), "byteLength": len(b)})
            im["bufferView"], im["mimeType"] = len(views) - 1, "image/png" if b[:4] == b"\x89PNG" else "image/jpeg"
        new["bufferViews"] = views
        new["buffers"] = [{"byteLength": at[0]}, {"byteLength": plain[0], "extensions": {EXT: {"fallback": True}}}]
        js = json.dumps(new, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        body = b"".join(chunks)
        del chunks[n_chunks:], views[n_views:]                   # the shape is there for the next file; its pictures are not
        at[0] = end
        tmp = to.with_name(to.name + ".tmp")
        try:
            tmp.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(js) + len(body)) + struct.pack("<I", len(js)) + b"JSON" + js
                            + struct.pack("<I", len(body)) + b"BIN\0" + body)
            rec = check(glb, tmp, pics)
            if not rec["ok"]:
                raise ValueError(f"the small copy is not the same model: {json.dumps(rec)}")
            tmp.replace(to)
        finally:
            tmp.unlink(missing_ok=True)
        out_rec[to.name] = dict({"file": to.name, "bytes": to.stat().st_size, "bytes_before": glb.stat().st_size, "parts": rec_parts, "check": rec},
                                **more, seconds=round(time.time() - t0, 1))

    try:
        write(dst, pictures, {})
        small = [reduced(b) for b in pictures]
        if any(how for _, how in small):
            write(dst8, [b for b, _ in small], {"pictures": [how for _, how in small]})
        else:
            dst8.unlink(missing_ok=True)
    except Exception:
        for f in (dst, dst8):
            f.unlink(missing_ok=True)
        raise
    return out_rec


def _corners(p: Dict[str, Any], bits: int) -> np.ndarray:
    """The part's triangles, a row each: whether it stands alone and its three corners (rounded position, texture coordinates),
    from the corner that sorts first, the winding kept; the rows sorted.  Two parts are the same surface when these are."""
    cols = [pack(p["xyz"], bits)] + ([pack_uv(p["uv"])] if p["uv"] is not None else [])
    row = np.ascontiguousarray(np.concatenate(cols, axis=1))
    uniq, inv = np.unique(row.view([("", row.dtype)] * row.shape[1]).ravel(), return_inverse=True)
    t, n = inv.reshape(-1)[p["tri"]].reshape(-1, 3), max(len(uniq), 1)
    k = np.argmin(np.stack([t[:, s] * n + t[:, (s + 1) % 3] for s in range(3)], axis=1), axis=1)       # (two equal corners: the pair decides)
    t = np.stack([t[np.arange(len(t)), (k + s) % 3] for s in range(3)], axis=1)
    o = np.lexsort((p["alone"], t[:, 2], t[:, 1], t[:, 0]))
    u = uniq.view(row.dtype).reshape(-1, row.shape[1])
    return np.concatenate([p["alone"][o, None].astype(np.uint32), u[t[o]].reshape(len(t), -1)], axis=1)


def check(glb: PathLike, small: PathLike, pictures: Optional[Sequence[bytes]] = None) -> Dict[str, Any]:
    """Is ``small`` the model of ``glb``?  Read back from the file, not from what was meant to be written:

    - each part has the same triangles, corner by corner, as often and wound the same way (``same_triangles``);
    - how far a point moved: ``move_max_mm`` within 512 m of the pivot, and beyond;
    - the points two parts share (``seam_points``): each is still one point (``seam_open`` counts those that are not);
    - its pictures are, byte for byte, those of ``glb`` (or ``pictures``, the reduced ones)."""
    (j0, d0), (j1, d1) = read_glb(glb), read_glb(small)
    a, b = _parts(j0, d0), _parts(j1, d1)
    rec: Dict[str, Any] = {"ok": [p["name"] for p in a] == [p["name"] for p in b], "move_max_mm": 0.0, "seam_points": 0, "seam_open": 0, "parts": {}}
    steps, moved = lattice(a), []
    if not rec["ok"]:
        return rec
    for p, q, bits in zip(a, b, steps):
        c0, c1 = _corners(p, bits), _corners(q, bits)
        same = c0.shape == c1.shape and bool((c0 == c1).all())
        x = unpack(pack(p["xyz"], bits))
        moved.append(x)
        d = np.linalg.norm(x.astype(np.float64) - p["xyz"], axis=1) * 1000
        near = np.abs(p["xyz"]).max(axis=1) < 512
        r = {"same_triangles": same, "triangles": len(q["tri"]) // 3, "move_max_mm": round(float(d[near].max()), 4) if near.any() else 0.0}
        if not near.all():
            r["move_max_mm_beyond_512_m"] = round(float(d[~near].max()), 4)
        rec["parts"][p["name"]] = r
        rec["ok"] &= same
        rec["move_max_mm"] = max(rec["move_max_mm"], r["move_max_mm"])
    for i, k, vi, vk in shared_points(a):                        # (the triangles are the same, so x is where the file has each point)
        rec["seam_points"] += len(vi)
        rec["seam_open"] += int((moved[i][vi] != moved[k][vk]).any(axis=1).sum())
    rec["pictures_same"] = list(pictures if pictures is not None else _pictures(j0, d0)) == _pictures(j1, d1)
    rec["ok"] = bool(rec["ok"] and rec["pictures_same"] and rec["seam_open"] == 0)
    return rec


def _pictures(j: Dict[str, Any], data: bytes) -> List[bytes]:
    v = [j["bufferViews"][im["bufferView"]] for im in j.get("images") or []]
    return [data[x.get("byteOffset", 0):x.get("byteOffset", 0) + x["byteLength"]] for x in v]


def same_rover(scape: PathLike, surface: PathLike) -> bool:
    """Is the rover of the rover surface file the one the full 3D file has already, value for value, its picture too?  1.0.9 makes the first from
    the second at a Navcam station: the page would load it twice and draw both at one place.  At a Mastcam-Z station the two are the
    same model with another brightness (the Navcam station's picture, 5 % dimmer: Christian, 23 Nov 2026): False, both stay."""
    try:
        got = []
        for f in (scape, surface):
            j, d = read_glb(f)
            for me in j["meshes"]:
                if me.get("name") == ROVER:
                    (pr,) = me["primitives"]
                    tex = j["materials"][pr["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                    got.append(([accessor(j, d, a) for a in (pr["attributes"]["POSITION"], pr["attributes"]["TEXCOORD_0"], pr["indices"])],
                                _pictures(j, d)[j["textures"][tex]["source"]]))
        (a, pa), (b, pb) = got
        return pa == pb and all(np.array_equal(x, y) for x, y in zip(a, b))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        log.warning("compact: the two rovers were not compared (%s: %s)", type(e).__name__, e)
        return False


# ---------------------------------------------------------------- a station
def current(glb: PathLike, suffix: str = SUFFIX) -> Optional[Path]:
    """The small copy beside ``glb``, when it is not older than it."""
    glb = Path(glb)
    f = glb.with_name(glb.stem + suffix)
    return f if f.is_file() and f.stat().st_mtime >= glb.stat().st_mtime else None


def _record(d: Path) -> Dict[str, Any]:
    try:
        rec = json.loads((d / RECORD).read_text(encoding="utf-8"))
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def ensure(glb: PathLike) -> Dict[str, Path]:
    """The small copies of ``glb``: {"compact": file} and, where there is one, {"compact_8k": file}; made now when missing or older than ``glb``
    (:func:`folder`).  {} when it has none; one that could not be made is not tried again until the file is new."""
    glb = Path(glb)
    if current(glb) is None:
        rec = glb.parent / RECORD
        tried = glb.name in (_record(glb.parent).get("none") or {}) and rec.stat().st_mtime >= glb.stat().st_mtime
        if not tried:
            folder(glb.parent)
    got = {"compact": current(glb), "compact_8k": current(glb, SUFFIX_8K)}
    return {k: f for k, f in got.items() if f is not None} if got["compact"] else {}


def folder(where: PathLike, force: bool = False) -> Dict[str, Any]:
    """The small copies of one folder's 3D files (where missing or older than their file) and ``compact.json``.  Never raises: a file
    without a small copy is served as it is, and the record says why."""
    d = Path(where)
    rec: Dict[str, Any] = {"version": VERSION, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}, "none": {}}
    was = _record(d).get("files") or {}
    ok, rec["with"] = available()
    for glb in sorted({g for p in GLB_PATTERNS for g in d.glob(p)}):
        names = [glb.stem + x for x in (SUFFIX, SUFFIX_8K)]
        if current(glb) and not force:
            rec["files"].update({n: was.get(n) or {"file": n, "bytes": (d / n).stat().st_size} for n in names if (d / n).is_file()})
            continue
        for n in names:                                          # never one of an earlier model
            (d / n).unlink(missing_ok=True)
        if not ok:
            rec["none"][glb.name] = rec["with"]
            continue
        try:
            for n, r in make(glb).items():
                rec["files"][n] = r
                log.info("compact: %s - %.1f MB (was %.1f), no point moved more than %.3f mm, %d points shared by two parts, %d apart", n,
                         r["bytes"] / 1e6, r["bytes_before"] / 1e6, r["check"]["move_max_mm"], r["check"]["seam_points"], r["check"]["seam_open"])
        except Exception as e:                                   # noqa: BLE001
            rec["none"][glb.name] = f"{type(e).__name__}: {str(e)[:600]}"
            log.warning("compact: no small copy of %s (%s: %s)", glb.name, type(e).__name__, str(e)[:200])
    if rec["files"] or rec["none"]:
        try:
            (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        except OSError as e:
            log.warning("compact: %s was not written (%s)", d / RECORD, e)
    return rec


def station(out: PathLike, force: bool = False) -> Dict[str, Any]:
    """:func:`folder` for a station's folder and its ``with_rover``: {folder name: record}."""
    return {d.name: folder(d, force) for d in (Path(out), Path(out) / "with_rover") if d.is_dir()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m rover_photogrammetry.ibr.compact", description="small copies of a station's 3D files for the viewer")
    p.add_argument("stations", nargs="+", help="station folders")
    p.add_argument("--force", action="store_true", help="make them again")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    bad = 0
    for s in a.stations:
        for name, rec in station(s, a.force).items():
            for f, r in rec["files"].items():
                print(f"{Path(s).name}: {f} {r['bytes'] / 1e6:.1f} MB" + (f" (was {r['bytes_before'] / 1e6:.1f}), largest move {r['check']['move_max_mm']} mm, "
                      f"{r['check']['seam_points']} shared points, {r['check']['seam_open']} apart" if "check" in r else ""))
            for f, why in rec["none"].items():
                print(f"{Path(s).name}: NO small copy of {f}: {why}")
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
