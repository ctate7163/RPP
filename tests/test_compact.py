"""27 Dec 2026: rover_photogrammetry.ibr.compact - the viewer's small copies of the 3D files (Christian: "Watch out for this", the crack that rounding could
open where the far hills meet the terrain): the same triangles, no point apart that two parts share, the pictures as they were."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rover_photogrammetry.ibr import compact as C
from rover_photogrammetry.ibr import station_mesh as SM

ROOT = Path(__file__).resolve().parents[1]
wasm = pytest.mark.skipif(not C.available()[0], reason="wasmtime is not installed")


def picture(seed, side=64):
    import cv2
    img = cv2.resize(np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8), (side, side), interpolation=cv2.INTER_CUBIC)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def ring(r0, r1, n, rings, y0, y1, seed):
    """A band of ground about the mast from radius r0 (height y0) to r1 (y1); its two rims are the same points for the same n, radius and height."""
    r = np.geomspace(r0, r1, rings)
    a = np.arange(n) * 2 * np.pi / n + 0.1
    R, A = np.meshgrid(r, a, indexing="ij")
    Y = np.interp(R, [r0, r1], [y0, y1])
    Y[1:-1] += np.random.default_rng(seed).normal(0, 0.05, Y[1:-1].shape)
    V = np.stack([R * np.sin(A), Y, -R * np.cos(A)], -1).reshape(-1, 3).astype(np.float32)
    k = np.arange(rings * n).reshape(rings, n)
    a0, a1, b0, b1 = k[:-1], np.roll(k[:-1], -1, 1), k[1:], np.roll(k[1:], -1, 1)
    F = np.concatenate([np.stack([a0, a1, b1], -1).reshape(-1, 3), np.stack([a0, b1, b0], -1).reshape(-1, 3)])
    uv = np.stack([0.5 + 0.49 * V[:, 0] / 4000, 0.5 + 0.49 * V[:, 2] / 4000], -1).astype(np.float32)
    return V, F.astype(np.uint32), uv


def own_corners(V, F, uv):
    """Every triangle with three corners of its own, as rpp writes the rover."""
    i = F.reshape(-1)
    return V[i], np.arange(len(i), dtype=np.uint32).reshape(-1, 3), uv[i]


def box(at=(0.3, -0.6, 0.2), size=0.5):
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32) * size + np.asarray(at, np.float32)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    uv = np.random.default_rng(3).random((8, 2)).astype(np.float32)
    return own_corners(c, f, uv)


def parts(rim_y=-1.7345678):
    t = ring(1.0, 37.123456, 90, 12, -2.0, rim_y, 1)
    h = ring(37.123456, 3000.0, 90, 14, rim_y, 1234.5, 2)
    # a steep face's own patch in the terrain (corners of its own), and one flat triangle without a surface
    wv, wf, wu = own_corners(np.array([[3, -2, 0], [3, -1, 0], [3, -1, 1], [3, -2, 1]], np.float32), np.array([[0, 1, 2], [0, 2, 3]]), np.zeros((4, 2), np.float32))
    n = len(t[0])
    t = np.vstack([t[0], wv]), np.vstack([t[1], wf + n, [[5, 5, 6]]]).astype(np.uint32), np.vstack([t[2], wu])
    return [("terrain", *t, picture(1)), ("horizon", *h, "terrain"), ("rover", *box(), picture(2))]


def write(path, ps, one=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(SM.glb_bytes(ps, {"station_scape": {"parts": [p[0] for p in ps], "one_surface": one}}))
    return path


@pytest.fixture
def glb(tmp_path):
    return write(tmp_path / "Sol0001" / "Sol0001_station_scape.glb", parts())


def rows(p, bits):
    """The triangles as sets of three rounded corners, turned so that the smallest comes first."""
    q = np.concatenate([C.pack(p["xyz"], bits), C.pack_uv(p["uv"])], 1)[p["tri"].reshape(-1, 3)]
    out = []
    for t in q.tolist():
        k = min(range(3), key=lambda s: (t[s], t[(s + 1) % 3]))
        out.append(tuple(map(tuple, t[k:] + t[:k])))
    return sorted(out)


# ---------------------------------------------------------------- the rounding
def test_the_rounding_depends_on_the_coordinate_alone_and_is_fine_enough():
    x = np.random.default_rng(0).uniform(-511, 511, (20000, 3)).astype(np.float32)
    y = C.unpack(C.pack(x))
    assert np.abs(y.astype(float) - x).max() <= 0.5 * 2.0 ** -14 + 1e-12                     # half of 0.061 mm an axis
    np.testing.assert_array_equal(C.unpack(C.pack(y)), y)                                    # rounded again: the same
    one = np.array([C.unpack(C.pack(v[None]))[0] for v in x[:200]])
    np.testing.assert_array_equal(one, y[:200])                                              # alone or among others: the same
    far = np.array([[3000.0, -2999.99, 1234.567]], np.float32)
    assert np.abs(C.unpack(C.pack(far)).astype(float) - far).max() <= 0.5 * 2.0 ** -11       # 24 bits: 0.5 mm at 3 km
    assert np.abs(C.unpack(C.pack(x / 200, C.ROVER_STEP_BITS)) - x / 200).max() <= 0.5 * 2.0 ** -16 + 1e-9
    assert C.unpack(C.pack(np.zeros((1, 3)))).tolist() == [[0, 0, 0]]
    with pytest.raises(ValueError):
        C.pack(np.array([[np.nan, 0, 0]]))


# ---------------------------------------------------------------- the file
@wasm
def test_the_small_copy_is_the_same_model(glb):
    rec = C.make(glb)
    assert list(rec) == ["Sol0001_station_scape_compact.glb"]                                # small pictures: no second copy
    r = rec["Sol0001_station_scape_compact.glb"]
    f = glb.with_name(r["file"])
    assert f.stat().st_size == r["bytes"] < 0.7 * glb.stat().st_size and not list(glb.parent.glob("*.tmp"))
    ck = r["check"]
    assert ck["ok"] and ck["pictures_same"] and ck["seam_points"] == 90 and ck["seam_open"] == 0
    assert 0 < ck["move_max_mm"] <= 0.0531
    (j0, d0), (j1, d1) = C.read_glb(glb), C.read_glb(f)
    a, b = C._parts(j0, d0), C._parts(j1, d1)
    assert C.lattice(a) == [14, 14, 16]                                                      # the rover touches nothing: a finer grid
    for p, q, bits in zip(a, b, C.lattice(a)):                                               # not by the module's own comparison
        assert len(p["tri"]) == len(q["tri"]) and rows(p, bits) == rows(q, bits)
        assert int(p["alone"].sum()) == int(q["alone"].sum())
    assert b[2]["primitive"]["extras"]["flat_from"] == 0 and len(b[2]["xyz"]) < len(a[2]["xyz"])      # the rover: every triangle flat, equal corners joined
    assert b[0]["primitive"]["extras"]["flat_from"] == len(b[0]["tri"]) - 6 and b[1]["primitive"]["extras"]["flat_from"] == len(b[1]["tri"])
    assert j1["extensionsRequired"] == [C.EXT] and "KHR_materials_unlit" in j1["extensionsUsed"]
    assert j1["asset"] == j0["asset"] and j1["nodes"] == j0["nodes"]


@wasm
def test_the_rim_stays_shut_and_a_careless_rounding_is_caught(glb, monkeypatch):
    """Each part rounded to a grid of its own - what ordinary tools do - opens the rim: the check says so and no file is kept."""
    j, d = C.read_glb(glb)
    a = C._parts(j, d)
    (one,) = C.shared_points(a)
    assert one[:2] == (0, 1) and len(one[2]) == 90
    monkeypatch.setattr(C, "lattice", lambda ps: [14, 9, 16][:len(ps)])
    with pytest.raises(ValueError, match="not the same model"):
        C.make(glb)
    assert [f.name for f in glb.parent.iterdir()] == [glb.name]


@wasm
def test_a_rover_that_touches_the_ground_takes_the_ground_s_grid(tmp_path):
    ps = parts()
    V = ps[2][1].copy()
    V[0] = ps[0][1][40]                                                                      # one corner on a terrain vertex
    ps[2] = ("rover", V, *ps[2][2:])
    f = write(tmp_path / "Sol0002_station_scape.glb", ps)
    j, d = C.read_glb(f)
    assert C.lattice(C._parts(j, d)) == [14, 14, 14]
    assert next(iter(C.make(f).values()))["check"]["seam_open"] == 0


@wasm
def test_a_far_land_that_is_not_one_surface_gets_none(tmp_path):
    f = write(tmp_path / "Sol0003_station_scape.glb", parts(), one=False)
    with pytest.raises(ValueError, match="not one surface"):
        C.make(f)
    got = C.folder(tmp_path)
    assert not got["files"] and "not one surface" in got["none"][f.name]
    assert C.ensure(f) == {} and json.loads((tmp_path / C.RECORD).read_text())["none"]


@wasm
def test_a_large_terrain_picture_has_a_copy_for_headsets(glb, monkeypatch):
    import cv2
    monkeypatch.setattr(C, "SMALL_PX", 32)
    monkeypatch.setattr(C.reduced, "__defaults__", (32,))
    rec = C.make(glb)
    assert list(rec) == ["Sol0001_station_scape_compact.glb", "Sol0001_station_scape_compact_8k.glb"]
    big, small = (C.read_glb(glb.with_name(n)) for n in rec)
    for g, side in ((big, 64), (small, 32)):
        assert [cv2.imdecode(np.frombuffer(b, np.uint8), 1).shape for b in C._pictures(*g)] == [(side, side, 3)] * 2
    a, b = C._parts(*big), C._parts(*small)
    assert all(np.array_equal(p["xyz"], q["xyz"]) and np.array_equal(p["tri"], q["tri"]) and np.array_equal(p["uv"], q["uv"]) for p, q in zip(a, b))
    assert [p["from"] for p in rec["Sol0001_station_scape_compact_8k.glb"]["pictures"]] == [[64, 64]] * 2
    assert set(C.ensure(glb)) == {"compact", "compact_8k"}
    # an earlier model's second copy never stays beside a new one that has none
    monkeypatch.setattr(C.reduced, "__defaults__", (8192,))
    write(glb, parts(rim_y=-1.5))
    os.utime(glb, (2e9, 2e9))
    assert set(C.ensure(glb)) == set()                                                       # (a file from the future: its copies are older)
    assert not glb.with_name("Sol0001_station_scape_compact_8k.glb").is_file()


def test_a_file_cut_short_is_not_read(glb):
    glb.write_bytes(glb.read_bytes()[:-100])
    with pytest.raises(ValueError, match="not a whole"):
        C.read_glb(glb)


# ---------------------------------------------------------------- a station
@wasm
def test_ensure_makes_a_copy_once_and_again_for_a_new_file(glb):
    (f,) = C.ensure(glb).values()
    t = f.stat().st_mtime_ns
    assert C.ensure(glb) == {"compact": f} and f.stat().st_mtime_ns == t                      # there already
    write(glb, parts(rim_y=-1.5))
    os.utime(f, (1, 1))
    assert C.current(glb) is None
    assert C.ensure(glb) == {"compact": f} and C.check(glb, f)["ok"]
    rec = json.loads((glb.parent / C.RECORD).read_text())
    assert rec["files"][f.name]["check"]["seam_open"] == 0


def test_a_failure_is_not_tried_at_every_publish_and_stops_nothing(glb, monkeypatch):
    n = []
    monkeypatch.setattr(C, "available", lambda: (True, "a test"))
    monkeypatch.setattr(C, "make", lambda g: n.append(1) or (_ for _ in ()).throw(RuntimeError("no")))
    assert C.ensure(glb) == {} and C.ensure(glb) == {} and len(n) == 1
    os.utime(glb, (2e9, 2e9))                                                                # a new file: tried again
    assert C.ensure(glb) == {} and len(n) == 2
    monkeypatch.setattr(C, "available", lambda: (False, "RPP_COMPACT is 0"))
    assert C.folder(glb.parent)["none"] == {glb.name: "RPP_COMPACT is 0"}


def test_switched_off(monkeypatch):
    monkeypatch.setenv("RPP_COMPACT", "0")
    assert C.available() == (False, "RPP_COMPACT is 0")


@wasm
def test_the_page_s_entry_names_the_copies_and_not_the_rover_twice(glb, tmp_path):
    from rover_photogrammetry.ibr import web
    ps = parts()
    rover = write(glb.parent / "with_rover" / "Sol0001_rover_rover_surface.glb", ps[2:])
    pano = tmp_path / "web" / "panos"
    pano.mkdir(parents=True)
    got = web.compact_entry(glb, pano)
    assert got == {"compact": "panos/Sol0001_station_scape_compact.glb"} and (pano / "Sol0001_station_scape_compact.glb").is_file()
    assert web.compact_entry(rover, pano) == {"compact": "panos/Sol0001_rover_rover_surface_compact.glb"}
    assert web.rover_twice(glb.parent, rover.parent)                                          # the full 3D file has this very rover
    dim = write(tmp_path / "Sol0009" / "with_rover" / "Sol0009_rover_rover_surface.glb", [(*ps[2][:4], picture(5))])
    assert not web.rover_twice(glb.parent, dim.parent)                                        # another brightness: both stay
    V = ps[2][1].copy()
    V[3, 1] += 1e-4
    moved = write(tmp_path / "Sol0010" / "with_rover" / "Sol0010_rover_rover_surface.glb", [("rover", V, *ps[2][2:])])
    assert not web.rover_twice(glb.parent, moved.parent) and not web.rover_twice(glb.parent, tmp_path)
    src = (ROOT / "src/rover_photogrammetry/ibr/web.py").read_text(encoding="utf-8")
    assert src.count("out.update(compact_entry(glb, dst.parent))") == 2 and "if rs and rover_twice(" in src


def test_a_headset_s_color_views_have_8k_copies(tmp_path, monkeypatch):
    """27 Dec 2026 (Christian: "headsets, load 8k by default"): the color skins too, not only the file's own picture."""
    import cv2
    from rover_photogrammetry.ibr import web
    from rover_photogrammetry.ibr.xmp import image_size
    monkeypatch.setattr(C, "SMALL_PX", 32)
    st, pano = tmp_path / "Sol0001", tmp_path / "web" / "panos"
    st.mkdir()
    pano.mkdir(parents=True)
    names = {"enhanced local": "Sol0001_station_scape_disc_enhlocal.jpg", "dcs color": "Sol0001_station_scape_disc_dcs.jpg",
             "raw color": "Sol0001_station_scape_disc_raw.jpg"}
    for k, (key, n) in enumerate(names.items()):
        (st / n).write_bytes(picture(k, 64 if key != "dcs color" else 32))                   # the DCS one is small enough as it is
    skins = {k: "panos/" + n for k, n in names.items()}
    got = web.skins_8k(st, skins, pano)
    assert got == {"enhanced local": "panos/Sol0001_station_scape_disc_enhlocal_8k.jpg"}      # and none of raw: the page does not load it
    f = pano / "Sol0001_station_scape_disc_enhlocal_8k.jpg"
    assert image_size(f) == (32, 32) and image_size(st / names["enhanced local"]) == (64, 64)
    want = cv2.resize(cv2.imread(str(st / names["enhanced local"])), (32, 32), interpolation=cv2.INTER_AREA)
    assert np.abs(cv2.imread(str(f)).astype(int) - want).mean() < 12                                                      # (a noisy little picture)
    t = (st / f.name).stat().st_mtime_ns
    assert web.skins_8k(st, skins, pano) == got and (st / f.name).stat().st_mtime_ns == t     # not made again
    (st / names["enhanced local"]).write_bytes(picture(7, 64))                                # a new skin: a new copy
    os.utime(st / f.name, (1, 1))
    assert web.skins_8k(st, skins, pano) == got and np.abs(cv2.imread(str(f)).astype(int) - want).mean() > 24
    (st / names["enhanced local"]).write_bytes(b"\xff\xd8 not a picture")                    # none: the full one is served, nothing stops
    os.utime(st / f.name, (1, 1))
    assert web.skins_8k(st, skins, pano) == {} and not list(st.glob("*.tmp"))
    (st / names["enhanced local"]).write_bytes(picture(7, 64))
    monkeypatch.setenv("RPP_COMPACT", "0")
    assert web.skins_8k(st, skins, pano) == {}
    assert 'out["skins_8k"] = small' in (ROOT / "src/rover_photogrammetry/ibr/web.py").read_text(encoding="utf-8")


def test_no_station_step_is_made_again_for_it():
    from rover_photogrammetry.ibr import single_sites as SS
    assert "compact.py" in SS.NOT_IN_CODE_KEY


# ---------------------------------------------------------------- the page
def test_the_page_loads_the_copies_and_falls_back():
    h = (ROOT / "src/rover_photogrammetry/viewer/index.html").read_text(encoding="utf-8")
    assert "const glbOf = rs => new URL((COMPACT && ((terrain8k() && rs.compact_8k) || rs.compact)) || rs.file, base).href;" in h
    assert "return readGlb(new URL(rs.file, base).href);" in h                                # the file itself, when the copy does not open
    assert "if (dv.getUint32(8, true) > buf.byteLength) throw" in h                           # a download cut short is one of those
    assert "unshare(g, prim.extras.flat_from)" in h                                           # the normal view's flat triangles
    assert h.count("skinSize()") == 2                                                         # a skin and a file's own terrain picture
    assert "terrain8k() && sm.skins_8k && sm.skins_8k[k]" in h and h.count("skinUrlOf(") == 3  # the view's skin and the neighbors'
    assert "return open(fullSkin.get(url));" in h and h.count("skinPicture(") == 3            # the full skin, when the copy does not load
    v = ROOT / "src/rover_photogrammetry/viewer/vendor/meshopt_decoder.module.js"
    assert "MeshoptDecoder" in v.read_text(encoding="utf-8")
    for f in ("meshopt_encoder.wasm", "meshopt_decoder.wasm", "meshopt.LICENSE.txt"):
        assert (ROOT / "src/rover_photogrammetry/data" / f).is_file()


@wasm
def test_the_page_s_decoder_reads_the_same_numbers(glb, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    (f,) = C.ensure(glb).values()
    j, d = C.read_glb(f)
    js = tmp_path / "t.mjs"
    dec = (ROOT / "src/rover_photogrammetry/viewer/vendor/meshopt_decoder.module.js").as_uri()
    js.write_text(f"""import {{ MeshoptDecoder as D }} from {json.dumps(dec)};
import fs from 'node:fs';
await D.ready;
const b = fs.readFileSync(process.argv[2]), n = b.readUInt32LE(12), doc = JSON.parse(b.subarray(20, 20 + n)), out = [];
for (const v of doc.bufferViews) {{
  const c = v.extensions && v.extensions.EXT_meshopt_compression;
  if (!c) continue;
  const o = new Uint8Array(c.count * c.byteStride);
  D.decodeGltfBuffer(o, c.count, c.byteStride, new Uint8Array(b.buffer, b.byteOffset + 28 + n + (c.byteOffset || 0), c.byteLength), c.mode, c.filter);
  out.push(Buffer.from(o));
}}
fs.writeFileSync(process.argv[3], Buffer.concat(out));
""", encoding="utf-8")
    r = subprocess.run([node, str(js), str(f), str(tmp_path / "o.bin")], capture_output=True, text=True)
    if r.returncode:
        pytest.fail(r.stderr[-800:])
    want = b"".join(C._decode(d[c["byteOffset"]:c["byteOffset"] + c["byteLength"]], c["count"], c["byteStride"], c["mode"], c.get("filter", "NONE"))
                    for c in (v["extensions"][C.EXT] for v in j["bufferViews"] if v.get("extensions")))
    assert (tmp_path / "o.bin").read_bytes() == want
