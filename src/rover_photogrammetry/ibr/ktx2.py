"""rover_photogrammetry.ibr.ktx2 - GPU-compressed copies of the 3D files' textures (1.0.9; Christian, 26 Nov 2026: "add UASTC compressed
textures to the standard processing" ... "Actually, use ETC1S and UASTC").

For every color picture inside a station's 3D files (``*_station_scape.glb``, ``*_station_mesh.glb``,
``*_rover_surface.glb``) two KTX2 files are written beside the file: ``<glb stem>_img<N>_uastc.ktx2`` (UASTC LDR 4x4:
close to the JPEG, several times its size) and ``<glb stem>_img<N>_etc1s.ktx2`` (ETC1S: about the JPEG's size,
softer).  Both have mipmaps.  The page loads one of them in place of the JPEG when it is opened with ``?ktx2=uastc``
or ``?ktx2=etc1s`` (rover_photogrammetry.viewer); without the switch, or when a KTX2 file is missing or fails, it uses the JPEG as
before.  The JPEGs and the .glb files are never changed.

The encoder is Basis Universal's ``basisu``:
- a native ``basisu`` program, when ``RPP_BASISU`` names it (or it is on the PATH);
- else its WebAssembly build (``basisu_st.wasm``, from the Basis Universal repository's ``bin/``) run by the
  ``wasmtime`` Python package, when ``RPP_BASISU_WASM`` names the file (or it is in ``rover_photogrammetry/data/``) and wasmtime is
  installed.
Without either nothing is made and the station goes on as before (``ktx2.json`` says why).

Each picture is encoded in its own process with a time limit, so a crash or a hang of the encoder cannot stop the
station.  ``RPP_KTX2`` = 0 turns it off; ``RPP_KTX2_WORKERS`` (default 2) processes at a time; ``RPP_KTX2_MINUTES``
(default 25) for the whole station; ``RPP_KTX2_MODES`` (default "uastc,etc1s").
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .. import env as rpp_env

log = logging.getLogger("rover_photogrammetry.ibr")
PathLike = Union[str, Path]

KTX2_VERSION = 1
RECORD = "ktx2.json"
MODES = ("uastc", "etc1s")
SETTINGS = {                                                     # basisu's options per mode (LDR, sRGB, with mipmaps)
    "uastc": ["-uastc", "-quality", "75", "-effort", "0", "-mipmap", "-ktx2"],
    "etc1s": ["-etc1s", "-quality", "90", "-effort", "1", "-mipmap", "-ktx2"],
}
TOKTX = {                                                        # the same with KTX-Software's toktx (not tried here)
    "uastc": ["--t2", "--encode", "uastc", "--uastc_quality", "1", "--uastc_rdo_l", "1.0", "--zcmp", "18", "--genmipmap", "--assign_oetf", "srgb"],
    "etc1s": ["--t2", "--encode", "basis-lz", "--clevel", "1", "--qlevel", "200", "--genmipmap", "--assign_oetf", "srgb"],
}
WASM_MAX_MPX = 50.4             # basisu's 32-bit WebAssembly build refuses larger pictures (8192 x 6144 went, 8192 x 8184 not)
GLB_PATTERNS = ("*_station_scape.glb", "*_station_mesh.glb", "*_rover_surface.glb")
SECONDS_PER_MPX = {"uastc": 8.0, "etc1s": 3.5}                  # the WebAssembly encoder, one process (Sol0474, 27 Nov)


def _int(name: str, default: int) -> int:
    try:
        return int(rpp_env.get(name) or default)
    except ValueError:
        return default


def wanted() -> bool:
    return str(rpp_env.get("RPP_KTX2") or "1").strip().lower() not in ("0", "no", "off", "false")


def modes() -> List[str]:
    got = [m.strip() for m in str(rpp_env.get("RPP_KTX2_MODES") or ",".join(MODES)).split(",")]
    return [m for m in got if m in SETTINGS]


def _wasm_file() -> Optional[Path]:
    env = rpp_env.get("RPP_BASISU_WASM")
    for f in ([Path(env)] if env else []) + [Path(__file__).resolve().parents[1] / "data" / "basisu_st.wasm"]:
        if f.is_file():
            return f
    return None


def encoder() -> Tuple[Optional[List[str]], str]:
    """(the command that runs basisu, or None; what it is or why there is none)."""
    exe = rpp_env.get("RPP_BASISU") or shutil.which("basisu")
    if exe and Path(exe).is_file():
        return [str(exe)], f"basisu {exe}"
    tok = rpp_env.get("RPP_TOKTX") or shutil.which("toktx")   # KTX-Software's toktx (its Windows installer puts it on the PATH)
    if tok and Path(tok).is_file():
        return [str(tok), "--toktx"], f"toktx {tok}"
    wasm = _wasm_file()
    if wasm is None:
        return None, "no encoder: RPP_BASISU (basisu program) or RPP_BASISU_WASM (basisu_st.wasm) not set"
    import importlib.util
    try:
        if importlib.util.find_spec("wasmtime") is None:
            raise ImportError("wasmtime")
    except Exception as e:                                       # noqa: BLE001
        return None, f"no encoder: {wasm} is there but the wasmtime package is not ({type(e).__name__})"
    return [sys.executable, "-m", "rover_photogrammetry.ibr.ktx2", "wasm", str(wasm)], f"basisu WebAssembly {wasm.name} (wasmtime)"


def _run_wasm(wasm: str, args: Sequence[str]) -> int:
    """basisu's WebAssembly build with ``args``; every path argument must be under /in or /out (mapped below)."""
    import wasmtime
    a = list(args)
    i_in, i_out = a.index("--in-dir"), a.index("--out-dir")
    din, dout = a[i_in + 1], a[i_out + 1]
    a = [x for k, x in enumerate(a) if k not in (i_in, i_in + 1, i_out, i_out + 1)]
    eng = wasmtime.Engine()
    store = wasmtime.Store(eng)
    linker = wasmtime.Linker(eng)
    linker.define_wasi()
    cfg = wasmtime.WasiConfig()
    cfg.argv = ["basisu"] + a
    cfg.inherit_stdout()
    cfg.inherit_stderr()
    cfg.preopen_dir(din, "/in")
    cfg.preopen_dir(dout, "/out")
    store.set_wasi(cfg)
    inst = linker.instantiate(store, wasmtime.Module.from_file(eng, wasm))
    try:
        inst.exports(store)["_start"](store)
        return 0
    except wasmtime.ExitTrap as e:
        return int(e.code)


def encode(src: PathLike, dst: PathLike, mode: str, cmd: Sequence[str], timeout_s: float) -> Dict[str, Any]:
    """One picture to one KTX2 file in a process of its own.  {"ok", "seconds", "bytes" | "error"}."""
    src, dst = Path(src), Path(dst)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="rpp_ktx2_") as tmp:
        tmp = Path(tmp)
        inp = tmp / ("in" + src.suffix.lower())
        shutil.copyfile(src, inp)
        out = tmp / "out.ktx2"
        wasm = len(cmd) > 1 and cmd[-2] == "wasm"
        tok = len(cmd) > 1 and cmd[-1] == "--toktx"
        if tok:                                                  # toktx takes PNG: the picture as PNG first
            import cv2
            png = tmp / "in.png"
            a = cv2.imread(str(inp), cv2.IMREAD_COLOR)
            if a is None or not cv2.imwrite(str(png), a):
                return {"ok": False, "error": "the picture could not be read", "seconds": round(time.time() - t0, 1)}
            argv = [cmd[0]] + TOKTX[mode] + [str(out), str(png)]
        elif wasm:
            argv = list(cmd) + ["--in-dir", str(tmp), "--out-dir", str(tmp)] + SETTINGS[mode] + ["-output_file", "/out/out.ktx2", "/in/" + inp.name]
        else:
            argv = list(cmd) + SETTINGS[mode] + ["-output_file", str(out), str(inp)]
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"over {timeout_s:.0f} s", "seconds": round(time.time() - t0, 1)}
        except OSError as e:
            return {"ok": False, "error": str(e), "seconds": round(time.time() - t0, 1)}
        if p.returncode != 0 or not out.is_file() or out.stat().st_size < 64 or out.read_bytes()[:12] != KTX2_MAGIC:
            tail = ((p.stderr or "") + (p.stdout or "")).strip().splitlines()[-2:]
            return {"ok": False, "error": f"exit {p.returncode}: {' | '.join(tail)[:300]}", "seconds": round(time.time() - t0, 1)}
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(out, part)
        os.replace(part, dst)
    return {"ok": True, "seconds": round(time.time() - t0, 1), "bytes": dst.stat().st_size}


KTX2_MAGIC = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])


def glb_images(glb: PathLike) -> List[Tuple[int, str, bytes, Optional[Tuple[int, int]]]]:
    """The color pictures of a .glb: [(image index, mime type, bytes, (width, height))] - JPEG and PNG only; the
    projected rover's range picture (image 1 of a file with ``asset.extras.projection``) left out."""
    b = Path(glb).read_bytes()
    if len(b) < 20 or struct.unpack_from("<I", b, 0)[0] != 0x46546C67:
        raise ValueError(f"{glb}: not a .glb file")
    n = struct.unpack_from("<I", b, 12)[0]
    doc = json.loads(b[20:20 + n].decode("utf-8"))
    bin0 = 20 + n + 8
    proj = bool(((doc.get("asset") or {}).get("extras") or {}).get("projection"))
    out = []
    for i, im in enumerate(doc.get("images") or []):
        if proj and i == 1:
            continue
        mt = im.get("mimeType") or ""
        if mt not in ("image/jpeg", "image/png") or "bufferView" not in im:
            continue
        v = doc["bufferViews"][im["bufferView"]]
        data = b[bin0 + (v.get("byteOffset") or 0): bin0 + (v.get("byteOffset") or 0) + v["byteLength"]]
        out.append((i, mt, data, _size(data)))
    return out


REDUCED_SIDE = 8192               # 1.0.9: a larger texture whose compression fails is compressed at this side


def _reduced(src: PathLike, wh: Optional[Tuple[int, int]], side: int, max_mpx: Optional[float]) -> Tuple[Optional[Path], Optional[Tuple[int, int]]]:
    """The picture ``src`` reduced so its longer side is at most ``side`` and (``max_mpx``) its size at most that many
    megapixels: (the new file beside it, (w, h)), or (None, None)."""
    try:
        import cv2
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None, None
        h, w = img.shape[:2]
        k = min(1.0, side / max(w, h))
        if max_mpx:
            k = min(k, (max_mpx * 1e6 / (w * h)) ** 0.5 * 0.995)
        w2, h2 = max(4, int(w * k) // 4 * 4), max(4, int(h * k) // 4 * 4)
        if (w2, h2) == (w, h):
            return None, None
        out = Path(src).with_name(Path(src).stem + f"_{w2}x{h2}.jpg")
        cv2.imwrite(str(out), cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return out, (w2, h2)
    except Exception:                                            # noqa: BLE001 - the JPEG then stands
        return None, None


def _size(data: bytes) -> Optional[Tuple[int, int]]:
    try:
        import cv2
        import numpy as np
        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
        return None if a is None else (a.shape[1] * 8, a.shape[0] * 8)
    except Exception:                                            # noqa: BLE001
        return None


def ktx2_name(glb: Path, index: int, mode: str) -> str:
    return f"{glb.stem}_img{index}_{mode}.ktx2"


def station_ktx2(folder: PathLike, minutes: Optional[float] = None, workers: Optional[int] = None,
                 cmd: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The KTX2 files of a station folder's 3D files (made where missing or older than their .glb) and ``ktx2.json``
    with what was made, how long it took and what failed.  Never raises."""
    d = Path(folder)
    rec: Dict[str, Any] = {"version": KTX2_VERSION, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}, "failed": {}}
    t0 = time.time()
    try:
        if not wanted():
            rec["skipped"] = "RPP_KTX2 is 0"
            return _write(d, rec)
        if cmd is None:
            cmd, what = encoder()
        else:
            what = " ".join(cmd)
        rec["encoder"] = what
        if not cmd:
            rec["skipped"] = what
            return _write(d, rec)
        wasm_only = len(cmd) > 1 and cmd[-2] == "wasm"
        budget = 60.0 * (minutes if minutes is not None else float(rpp_env.get("RPP_KTX2_MINUTES") or 25))
        jobs, same, reduced = [], {}, {}                                      # same picture in two files (the full 3D file and the
        glbs = sorted({g for p in GLB_PATTERNS for g in d.glob(p)})   # station mesh share terrain and rover): made once, copied
        tmp = Path(tempfile.mkdtemp(prefix="rpp_ktx2_src_"))
        try:
            for glb in glbs:
                for idx, mt, data, wh in glb_images(glb):
                    import hashlib
                    h = hashlib.sha1(data).hexdigest()
                    src = tmp / f"{glb.stem}_img{idx}{'.jpg' if mt == 'image/jpeg' else '.png'}"
                    src.write_bytes(data)
                    mpx = (wh[0] * wh[1] / 1e6) if wh else 16.0
                    for mode in modes():
                        dst = d / ktx2_name(glb, idx, mode)
                        if dst.is_file() and dst.stat().st_mtime >= glb.stat().st_mtime:
                            rec["files"][dst.name] = {"glb": glb.name, "image": idx, "mode": mode, "bytes": dst.stat().st_size, "kept": True}
                            continue
                        if wasm_only and mpx > WASM_MAX_MPX:
                            # 1.0.9 (Christian, 30 Nov 2026: "If the 16k texture compression fails then use the 8k
                            # version"): the texture at REDUCED_SIDE (and smaller, as the WebAssembly encoder allows)
                            r_src, r_wh = _reduced(src, wh, REDUCED_SIDE, WASM_MAX_MPX)
                            if r_src is None:
                                rec["failed"][dst.name] = (f"{wh[0]} x {wh[1]} is too large for the WebAssembly encoder - the JPEG "
                                                           "is used; a native encoder (RPP_BASISU or toktx) makes it")
                                continue
                            reduced[dst.name] = {"from": list(wh), "to": list(r_wh)}
                            src, mpx = r_src, r_wh[0] * r_wh[1] / 1e6
                        if (h, mode) in same:
                            same[(h, mode)].append((glb, idx, dst))
                            continue
                        same[(h, mode)] = []
                        jobs.append((glb, idx, mode, src, dst, mpx, h))
            jobs.sort(key=lambda j: -j[5])                       # the largest first: the time limit cuts small ones
            n_work = max(1, workers or _int("RPP_KTX2_WORKERS", 2))

            def one(job):
                glb, idx, mode, src, dst, mpx, h = job
                left = budget - (time.time() - t0)
                if left < 30:
                    return job, {"ok": False, "error": "the station's time for KTX2 is over"}
                lim = min(left, max(120.0, 4.0 * SECONDS_PER_MPX[mode] * mpx))
                r = encode(src, dst, mode, cmd, lim)
                if not r.get("ok") and dst.name not in reduced:       # 1.0.9: a 16k texture that failed - its 8k version
                    wh_ = _size(Path(src).read_bytes())
                    if wh_ and max(wh_) > REDUCED_SIDE:
                        r_src, r_wh = _reduced(src, wh_, REDUCED_SIDE, WASM_MAX_MPX if wasm_only else None)
                        left = budget - (time.time() - t0)
                        if r_src is not None and left >= 30:
                            r2 = encode(r_src, dst, mode, cmd, min(left, max(120.0, 4.0 * SECONDS_PER_MPX[mode] * r_wh[0] * r_wh[1] / 1e6)))
                            if r2.get("ok"):
                                reduced[dst.name] = {"from": list(wh_), "to": list(r_wh), "after": r.get("error")}
                                return job, r2
                return job, r

            with ThreadPoolExecutor(n_work) as pool:
                for (glb, idx, mode, src, dst, mpx, h), r in pool.map(one, jobs):
                    if r.get("ok"):
                        rec["files"][dst.name] = {"glb": glb.name, "image": idx, "mode": mode, "bytes": r["bytes"],
                                                  "seconds": r["seconds"], "mpx": round(mpx, 1)}
                        if dst.name in reduced:                  # 1.0.9: made from the texture at a smaller size
                            rec["files"][dst.name]["reduced"] = reduced[dst.name]
                        for g2, i2, d2 in same.get((h, mode), []):
                            shutil.copyfile(dst, d2)
                            rec["files"][d2.name] = {"glb": g2.name, "image": i2, "mode": mode, "bytes": d2.stat().st_size, "copy_of": dst.name}
                    else:
                        rec["failed"][dst.name] = r.get("error")
                        if dst.is_file() and dst.stat().st_mtime < glb.stat().st_mtime:
                            dst.unlink()                         # an old file of an older .glb: not listed, not kept
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:                                       # noqa: BLE001 - never stops the station
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 1)
    return _write(d, rec)


def _write(d: Path, rec: Dict[str, Any]) -> Dict[str, Any]:
    try:
        (d / RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    except OSError:
        pass
    made = [k for k, v in rec["files"].items() if not v.get("kept")]
    log.info("ktx2: %s - %d made, %d kept, %d failed (%s s)%s", d.name, len(made), len(rec["files"]) - len(made), len(rec["failed"]),
             rec.get("seconds", 0), (" - " + rec["skipped"]) if rec.get("skipped") else (" - " + rec["error"]) if rec.get("error") else "")
    return rec


def listed(glb: Path) -> Dict[str, Dict[str, str]]:
    """{mode: {"img<N>": file name}} of the KTX2 files beside ``glb`` that are current (not older than it)."""
    out: Dict[str, Dict[str, str]] = {}
    for f in sorted(glb.parent.glob(f"{glb.stem}_img*_*.ktx2")):
        rest = f.stem[len(glb.stem) + 4:]
        idx, _, mode = rest.partition("_")
        if idx.isdigit() and mode in SETTINGS and f.stat().st_mtime >= glb.stat().st_mtime and f.stat().st_size > 64:
            out.setdefault(mode, {})[f"img{idx}"] = f.name
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["wasm"]:                                        # the child process of encode()
        return _run_wasm(a[1], a[2:])
    if a[:1] == ["station"]:
        for f in a[1:]:
            print(json.dumps(station_ktx2(f), indent=1)[:2000])
        return 0
    print("python -m rover_photogrammetry.ibr.ktx2 station <station folder> ...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
