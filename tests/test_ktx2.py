import json
import struct
from pathlib import Path

import numpy as np


def _glb(path: Path, images):
    """A minimal .glb holding ``images`` (bytes) as JPEG pictures."""
    blob, views, ims = b"", [], []
    for data in images:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        ims.append({"bufferView": len(views) - 1, "mimeType": "image/jpeg"})
        blob += data + b"\0" * ((4 - len(data) % 4) % 4)
    doc = json.dumps({"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "images": ims}).encode()
    doc += b" " * ((4 - len(doc) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(doc) + 8 + len(blob)) + struct.pack("<II", len(doc), 0x4E4F534A) + doc
    out += struct.pack("<II", len(blob), 0x004E4942) + blob
    path.write_bytes(out)


def _jpeg(seed):
    import cv2
    a = (np.random.RandomState(seed).rand(64, 64, 3) * 255).astype(np.uint8)
    return cv2.imencode(".jpg", a)[1].tobytes()


def test_ktx2_never_fails_the_station_and_lists_only_current_files(tmp_path, monkeypatch):
    """1.0.9: both modes for every picture, made once when two files share it; a failing encoder is recorded, not
    raised; the page's entry lists only KTX2 files not older than their .glb."""
    from rpp.ibr import ktx2, web
    monkeypatch.setenv("RPP_KTX2", "1")
    same, other = _jpeg(1), _jpeg(2)
    _glb(tmp_path / "S_station_scape.glb", [same, other])
    _glb(tmp_path / "S_station_mesh.glb", [same])
    calls = []

    def fake_encode(src, dst, mode, cmd, timeout_s):
        calls.append((Path(dst).name, mode))
        Path(dst).write_bytes(ktx2.KTX2_MAGIC + b"x" * 100)
        return {"ok": True, "seconds": 0.1, "bytes": 112}
    monkeypatch.setattr(ktx2, "encode", fake_encode)
    rec = ktx2.station_ktx2(tmp_path, cmd=["basisu"])
    assert len(calls) == 4 and not rec["failed"]                         # 2 different pictures x 2 modes
    assert rec["files"]["S_station_mesh_img0_uastc.ktx2"].get("copy_of") or rec["files"]["S_station_scape_img0_uastc.ktx2"].get("copy_of")
    got = ktx2.listed(tmp_path / "S_station_scape.glb")
    assert got == {"etc1s": {"img0": "S_station_scape_img0_etc1s.ktx2", "img1": "S_station_scape_img1_etc1s.ktx2"},
                   "uastc": {"img0": "S_station_scape_img0_uastc.ktx2", "img1": "S_station_scape_img1_uastc.ktx2"}}
    pano = tmp_path / "panos"
    pano.mkdir()
    e = web.ktx2_entry(tmp_path / "S_station_scape.glb", pano)
    assert e["uastc"]["img1"] == "panos/S_station_scape_img1_uastc.ktx2" and (pano / "S_station_scape_img1_uastc.ktx2").is_file()
    assert ktx2.station_ktx2(tmp_path, cmd=["basisu"])["files"]["S_station_scape_img0_uastc.ktx2"]["kept"]     # not made again

    def bad(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(ktx2, "glb_images", bad)
    rec = ktx2.station_ktx2(tmp_path, cmd=["basisu"])
    assert "boom" in rec["error"] and json.loads((tmp_path / "ktx2.json").read_text())["error"]
    monkeypatch.setenv("RPP_KTX2", "0")
    assert ktx2.station_ktx2(tmp_path, cmd=["basisu"])["skipped"]


def test_ktx2_without_an_encoder_makes_nothing(tmp_path, monkeypatch):
    from rpp.ibr import ktx2
    monkeypatch.setenv("RPP_KTX2", "1")
    _glb(tmp_path / "S_station_mesh.glb", [_jpeg(3)])
    monkeypatch.setattr(ktx2, "encoder", lambda: (None, "no encoder: test"))
    rec = ktx2.station_ktx2(tmp_path)
    assert rec["skipped"] == "no encoder: test" and not list(tmp_path.glob("*.ktx2"))


def test_ktx2_real_encoder_on_a_small_picture(tmp_path, monkeypatch):
    """The package's WebAssembly basisu, both modes, when wasmtime is installed."""
    import importlib.util
    import pytest
    from rpp.ibr import ktx2
    if importlib.util.find_spec("wasmtime") is None or ktx2._wasm_file() is None:
        pytest.skip("no wasmtime")
    monkeypatch.setenv("RPP_KTX2", "1")
    _glb(tmp_path / "S_rover_surface.glb", [_jpeg(4)])
    rec = ktx2.station_ktx2(tmp_path)
    assert not rec["failed"] and len(rec["files"]) == 2, rec
    for f in tmp_path.glob("*.ktx2"):
        assert f.read_bytes()[:12] == ktx2.KTX2_MAGIC
