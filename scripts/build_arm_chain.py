"""
Build ``src/rpp/data/rover/perseverance_arm_chain.npz`` - the arm's joint chain for posing the arm of
rpp.ibr.rover_model at the joint angles of a frame's label (1.1.0; Christian, 2 Dec 2026: "Same with the robotic
arm. model the shadows with the rover in the correct position it was in when the frame taken").

    python scripts/build_arm_chain.py 25042_Perseverance.glb [--out FILE]

From NASA's glTF model (the same file as scripts/build_rover_model.py): the five chain nodes' local transforms
(arm.003 shoulder azimuth about its y, arm.002 shoulder elevation z, arm elbow z, arm.004 wrist z, turret_obj
turret y), the transform A from the glTF frame to RMECH, and points of every link in the stow pose (RMECH), so
that the arm faces of perseverance_rmech.npz can be given to their links by nearest point.  The model's joint angle
of a link is the angle about its own axis from NASA's pose (build_rover_model.ARM_STOW_DEG is the stow pose).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_rover_model as B                                   # noqa: E402

POINTS_PER_LINK = 20000


def _accessor(g, raw_bin, i):
    a = g["accessors"][i]
    bv = g["bufferViews"][a["bufferView"]]
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride")
    n = a["count"]
    item = np.dtype(dt).itemsize * comps
    if stride and stride != item:
        buf = np.frombuffer(raw_bin, np.uint8, count=stride * n, offset=off).reshape(n, stride)[:, :item]
        return np.ascontiguousarray(buf).view(dt).reshape(n, comps)
    return np.frombuffer(raw_bin, dt, count=n * comps, offset=off).reshape(n, comps)


def build(glb: Path, out: Path) -> dict:
    from scipy.spatial.transform import Rotation as R
    raw = glb.read_bytes()
    jlen = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20:20 + jlen])
    boff = 20 + jlen
    blen = struct.unpack("<I", raw[boff:boff + 4])[0]
    raw_bin = raw[boff + 8:boff + 8 + blen]
    nodes = g["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    idx = {n.get("name"): i for i, n in enumerate(nodes)}
    chain = [idx[n] for n in B.ARM_CHAIN]
    Ls, rest, stow = [], [], []
    Wr, Ws = np.eye(4), np.eye(4)
    for i, ax, deg in zip(chain, B.ARM_AXES, B.ARM_STOW_DEG):
        L = B._local(nodes[i])
        D = np.eye(4)
        D[:3, :3] = R.from_euler(ax, np.radians(deg)).as_matrix()
        Wr, Ws = Wr @ L, Ws @ L @ D
        Ls.append(L)
        rest.append(Wr.copy())
        stow.append(Ws.copy())
    A = np.linalg.inv(B.ICP_MODEL_FROM_MECH) @ np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, B.DECK_TOP_MODEL_Y], [0, 0, 0, 1.0]])

    def world(i):
        W = B._local(nodes[i])
        while i in parent:
            i = parent[i]
            W = B._local(nodes[i]) @ W
        return W

    def link_of(i):
        while True:
            if i in chain:
                return chain.index(i)
            if i not in parent:
                return None
            i = parent[i]

    pts = [[] for _ in chain]
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        k = link_of(i)
        if k is None:
            continue
        W = A @ stow[k] @ np.linalg.inv(rest[k]) @ world(i)
        for prim in g["meshes"][n["mesh"]]["primitives"]:
            P = _accessor(g, raw_bin, prim["attributes"]["POSITION"]).astype(float)
            pts[k].append(P @ W[:3, :3].T + W[:3, 3])
    rng = np.random.default_rng(0)
    cloud, link = [], []
    for k, p in enumerate(pts):
        p = np.vstack(p) if p else np.zeros((0, 3))
        if len(p) > POINTS_PER_LINK:
            p = p[rng.choice(len(p), POINTS_PER_LINK, replace=False)]
        cloud.append(p)
        link.append(np.full(len(p), k, np.int8))
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"chain": list(B.ARM_CHAIN), "axes": list(B.ARM_AXES), "stow_deg": list(B.ARM_STOW_DEG), "source": glb.name,
            "points_per_link": [int(len(c)) for c in cloud]}
    np.savez_compressed(out, L=np.stack(Ls), A=A, points=np.vstack(cloud).astype(np.float32), link=np.concatenate(link),
                        meta=json.dumps(meta))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("glb", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "src" / "rpp" / "data" / "rover" / "perseverance_arm_chain.npz")
    a = ap.parse_args()
    print(json.dumps(build(a.glb, a.out)))


if __name__ == "__main__":
    main()
