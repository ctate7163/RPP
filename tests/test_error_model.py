"""
Physics checks of the error model (rpp_studies.error): every test compares the
vectorized implementation against a closed-form result or an independently
written naive reference.  A failure here means the physics is wrong, not that
a plot looks odd.  (v0p90: the former ``rpp_studies.error.selftest``, as pytest tests.)
"""
from __future__ import annotations

import os
import tempfile

import numpy as np


def _check(name, ok, msg=""):
    assert ok, f"{name}: {msg}"


# --------------------------------------------------------------------------
# 10c. COLMAP round trip: write a synthetic model with KNOWN eps and theta_max,
#      read it back, and check the calibration recovers them.
# --------------------------------------------------------------------------

def _write_synthetic_colmap(d, eps_intra=0.4, eps_cross=1.1,
                            theta_max_deg=30.0, seed=11):
    import os
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    th_max = np.radians(theta_max_deg)

    def q_from_R(R):                                   # Shepperd, branch-safe
        t = np.trace(R)
        if t > 0:
            S = np.sqrt(t + 1.0) * 2
            q = [0.25*S, (R[2,1]-R[1,2])/S, (R[0,2]-R[2,0])/S, (R[1,0]-R[0,1])/S]
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            S = np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2]) * 2
            q = [(R[2,1]-R[1,2])/S, 0.25*S, (R[0,1]+R[1,0])/S, (R[0,2]+R[2,0])/S]
        elif R[1,1] > R[2,2]:
            S = np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2]) * 2
            q = [(R[0,2]-R[2,0])/S, (R[0,1]+R[1,0])/S, 0.25*S, (R[1,2]+R[2,1])/S]
        else:
            S = np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1]) * 2
            q = [(R[1,0]-R[0,1])/S, (R[0,2]+R[2,0])/S, (R[1,2]+R[2,1])/S, 0.25*S]
        q = np.array(q)
        return q / np.linalg.norm(q)

    cen = [np.array([0., 0., 1.9])]
    for _ in range(4):
        cen.append(cen[-1] + np.array([rng.uniform(6, 14), rng.uniform(-8, 8),
                                       rng.normal(0, .1)]))
    images, iid = {}, 1
    for si, C in enumerate(cen):
        for m in range(10):
            Cm = C + rng.normal(0, 0.12, 3)
            az = 2 * np.pi * m / 10
            f = np.array([np.sin(az), np.cos(az), -0.35]); f /= np.linalg.norm(f)
            r = np.cross(np.array([0, 0, 1.]), f); r /= np.linalg.norm(r)
            images[iid] = dict(R=np.vstack([r, np.cross(f, r), f]), C=Cm,
                               name=f"ST{si:02d}_F{m}.png")
            iid += 1

    FOC, W, H = 1400.0, 1280, 960
    P = np.column_stack([rng.uniform(-25, 45, 5000), rng.uniform(-30, 30, 5000),
                         np.zeros(5000)])
    pts, obs = [], {i: [] for i in images}
    for pid, X in enumerate(P, start=1):
        seen = []
        for i, im in images.items():
            dd = X - im["C"]; cam = im["R"] @ dd
            if cam[2] <= 0.2:
                continue
            u = FOC*cam[0]/cam[2] + W/2; v = FOC*cam[1]/cam[2] + H/2
            if 0 <= u < W and 0 <= v < H:
                seen.append((i, u, v, dd/np.linalg.norm(dd), im["name"][:4]))
        if len(seen) < 2:
            continue
        keep = [seen[0]]
        for o in seen[1:]:
            th = np.arccos(np.clip(o[3] @ seen[0][3], -1, 1))
            if rng.random() < np.exp(-(th/th_max) ** 4):
                keep.append(o)
        if len(keep) < 2:
            continue
        e = eps_cross if len({o[4] for o in keep}) > 1 else eps_intra
        trk = []
        for i, u, v, _, _ in keep:
            obs[i].append((u + rng.normal(0, e), v + rng.normal(0, e), pid))
            trk.append((i, len(obs[i]) - 1))
        pts.append((pid, X, e*np.sqrt(2), trk))

    open(f"{d}/cameras.txt", "w").write(
        f"# CAMERA_ID MODEL WIDTH HEIGHT PARAMS\n"
        f"1 SIMPLE_PINHOLE {W} {H} {FOC} {W/2} {H/2}\n")
    with open(f"{d}/images.txt", "w") as fh:
        fh.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for i, im in images.items():
            q = q_from_R(im["R"]); t = -im["R"] @ im["C"]
            fh.write(f"{i} {' '.join(f'{x:.10f}' for x in q)} "
                     f"{' '.join(f'{x:.6f}' for x in t)} 1 {im['name']}\n")
            fh.write(" ".join(f"{u:.3f} {v:.3f} {p}" for u, v, p in obs[i]) + "\n")
    with open(f"{d}/points3D.txt", "w") as fh:
        fh.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for pid, X, err, trk in pts:
            fh.write(f"{pid} {X[0]:.6f} {X[1]:.6f} {X[2]:.6f} 128 128 128 "
                     f"{err:.4f} " + " ".join(f"{i} {k}" for i, k in trk) + "\n")
    return len(images), len(pts)


def test_colmap_rejects_bad_quaternion():
    from rover_photogrammetry.colmap import read_colmap
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_colmap(d)
        lines = open(f"{d}/images.txt").read().split("\n")
        for k, ln in enumerate(lines):
            if ln and not ln.startswith("#") and len(ln.split()) == 10:
                t = ln.split(); t[1] = "3.0"          # break the quaternion
                lines[k] = " ".join(t)
                break
        open(f"{d}/images.txt", "w").write("\n".join(lines))
        try:
            read_colmap(d)
            _check("non-unit quaternion rejected", False, "no error raised")
        except ValueError as e:
            _check("non-unit quaternion rejected", "quaternion" in str(e).lower())


def test_colmap_handles_empty_observation_lines():
    """COLMAP writes a BLANK second line for images with no observations.
    Filtering blank lines desynchronizes the header/observation pairing."""
    from rover_photogrammetry.colmap import read_colmap
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_colmap(d)
        lines = open(f"{d}/images.txt").read().split("\n")
        blanked = 0
        for k in range(len(lines) - 1):
            if lines[k] and not lines[k].startswith("#") \
                    and len(lines[k].split()) == 10 and blanked < 3:
                lines[k + 1] = ""
                blanked += 1
        open(f"{d}/images.txt", "w").write("\n".join(lines))
        m = read_colmap(d)
        _check("empty observation lines do not desynchronise the parser",
               len(m.images) == 50 and all(
                   im.name.startswith("ST") for im in m.images.values()),
               f"{len(m.images)} images, names "
               f"{sorted(im.name for im in m.images.values())[:2]}")
