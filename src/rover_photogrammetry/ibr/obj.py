"""
A station's full 3D model in Wavefront OBJ form (1.1.3; Christian, 8 Dec 2026: "Save full-3d mesh in obj wavefront
format too (no need to upload it for now)").

:func:`glb_to_obj` reads a binary glTF written by :func:`rover_photogrammetry.ibr.station_mesh.glb_bytes` (one mesh per part:
positions, texture coordinates, triangles, one JPEG texture) and writes, in ``<stem>_obj/``:

    <stem>.obj     every part as an object (``o <part>``) with its material
    <stem>.mtl     one material per texture
    <stem>_<n>.jpg the textures

The frame is the model's: meters about the station's pivot, x east, y up, z south.  The folder is not published
(``rover_photogrammetry.ibr.web`` publishes named files only).

    python -m rover_photogrammetry.ibr.obj <model.glb> [...]
"""
from __future__ import annotations

import json
import logging
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

log = logging.getLogger("rover_photogrammetry.ibr.obj")
PathLike = Union[str, Path]
_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
OBJ_FOLDER_SUFFIX = "_obj"


def _chunks(data: bytes):
    if data[:4] != b"glTF":
        raise ValueError("not a binary glTF file")
    off, doc, blob = 12, None, b""
    while off < len(data):
        n, kind = struct.unpack_from("<II", data, off)
        body = data[off + 8:off + 8 + n]
        if kind == 0x4E4F534A:
            doc = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942:
            blob = body
        off += 8 + n
    if doc is None:
        raise ValueError("no JSON chunk")
    return doc, blob


def _accessor(doc: Dict[str, Any], blob: bytes, i: int) -> np.ndarray:
    a = doc["accessors"][i]
    v = doc["bufferViews"][a["bufferView"]]
    dt, k = np.dtype(_DTYPE[a["componentType"]]), _NCOMP[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride") or dt.itemsize * k
    if stride == dt.itemsize * k:
        out = np.frombuffer(blob, dt, a["count"] * k, off)
    else:
        raw = np.frombuffer(blob, np.uint8, a["count"] * stride, off).reshape(a["count"], stride)
        out = raw[:, :dt.itemsize * k].copy().view(dt)
    return out.reshape(a["count"], k) if k > 1 else out.reshape(-1)


def glb_to_obj(glb: PathLike, out_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """Write the OBJ form of ``glb`` (module docstring) into ``out_dir`` (default ``<glb stem>_obj`` beside it).
    Returns {"folder", "obj", "parts": [names], "vertices", "triangles", "textures": [names]}."""
    glb = Path(glb)
    doc, blob = _chunks(glb.read_bytes())
    d = Path(out_dir) if out_dir else glb.with_name(glb.stem + OBJ_FOLDER_SUFFIX)
    d.mkdir(parents=True, exist_ok=True)
    stem = glb.stem
    tex_of_image: Dict[int, str] = {}
    for i, im in enumerate(doc.get("images") or []):
        if "bufferView" in im:
            v = doc["bufferViews"][im["bufferView"]]
            ext = ".png" if "png" in str(im.get("mimeType", "")) else ".jpg"
            name = f"{stem}_{i}{ext}"
            (d / name).write_bytes(blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]])
            tex_of_image[i] = name
    mat_tex: Dict[int, Optional[str]] = {}
    for i, m in enumerate(doc.get("materials") or []):
        t = ((m.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}).get("index")
        if t is None:
            t = (m.get("emissiveTexture") or {}).get("index")
        src = doc["textures"][t].get("source") if t is not None else None
        mat_tex[i] = tex_of_image.get(src) if src is not None else None
    mtl = [f"# materials of {stem}.obj (RPP station model)"]
    for i, tex in mat_tex.items():
        mtl += ["", f"newmtl m{i}", "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "illum 0"] + ([f"map_Kd {tex}"] if tex else [])
    (d / f"{stem}.mtl").write_text("\n".join(mtl) + "\n", encoding="utf-8")
    mesh_names: Dict[int, str] = {}
    for n in doc.get("nodes") or []:
        if "mesh" in n:
            mesh_names.setdefault(n["mesh"], n.get("name") or "")
    nv = nt = 0
    parts: List[str] = []
    with open(d / f"{stem}.obj", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {stem}: an RPP station model (research product; not a mission product)\n"
                 "# frame: meters about the station's pivot - x east, y up, z south\n"
                 f"mtllib {stem}.mtl\n")
        v0 = t0 = 1
        for mi, mesh in enumerate(doc.get("meshes") or []):
            name = mesh.get("name") or mesh_names.get(mi) or f"part{mi}"
            for pi, prim in enumerate(mesh.get("primitives") or []):
                V = _accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
                uv = _accessor(doc, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in prim["attributes"] else None
                F = (_accessor(doc, blob, prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(V), dtype=np.int64).reshape(-1, 3))
                pname = name if pi == 0 else f"{name}_{pi}"
                parts.append(pname)
                fh.write(f"o {pname}\n")
                np.savetxt(fh, V, fmt="v %.5f %.5f %.5f")
                if uv is not None:
                    np.savetxt(fh, np.c_[uv[:, 0], 1.0 - uv[:, 1]], fmt="vt %.6f %.6f")       # glTF v runs down, OBJ's up
                if prim.get("material") is not None:
                    fh.write(f"usemtl m{prim['material']}\n")
                if uv is not None:
                    a, b = F + v0, F + t0
                    np.savetxt(fh, np.c_[a[:, 0], b[:, 0], a[:, 1], b[:, 1], a[:, 2], b[:, 2]], fmt="f %d/%d %d/%d %d/%d")
                    t0 += len(uv)
                else:
                    np.savetxt(fh, F + v0, fmt="f %d %d %d")
                v0 += len(V)
                nv += len(V)
                nt += len(F)
    rec = {"folder": str(d), "obj": f"{stem}.obj", "parts": parts, "vertices": int(nv), "triangles": int(nt),
           "textures": sorted(tex_of_image.values()), "source": glb.name}
    (d / f"{stem}_obj.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log.info("obj: %s - %d parts, %d triangles, %d textures", d / rec["obj"], len(parts), nt, len(rec["textures"]))
    return rec


def write_beside(glb: PathLike) -> Optional[Dict[str, Any]]:
    """The OBJ form beside a model just written, unless ``RPP_SCAPE_OBJ`` is 0; a failure is logged, never raised (the
    model itself is made)."""
    from .. import env as rpp_env
    if str(rpp_env.get("RPP_SCAPE_OBJ") or "1").strip().lower() in ("0", "false", "no"):
        return None
    try:
        return glb_to_obj(glb)
    except Exception as e:                                       # noqa: BLE001
        log.warning("obj: %s was not written in OBJ form (%s: %s)", Path(glb).name, type(e).__name__, e)
        return None


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = list(argv if argv is not None else sys.argv[1:])
    if not files:
        print(__doc__)
        return 2
    for f in files:
        r = glb_to_obj(f)
        print(f"{r['folder']}: {r['triangles']} triangles in {len(r['parts'])} parts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
