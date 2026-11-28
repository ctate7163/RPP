"""Variant B of a station's full 3D file: the v4 shell's geometry on the terrain disc texture (one texture), the sky
texels of the disc's horizon band taken from the finished panorama in their direction (land stays the frames')."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/claude/study'); sys.path.insert(0, '/home/claude/rpp/src')
import discmap as dm, glbio
from rpp.ibr import station_mesh
from pathlib import Path
R = Path("/mnt/user-data/uploads/rover_blocks_f3--single_sites")
lab = sys.argv[1]; d = R / lab
m = dm.fit(d, lab)
g = glbio.load(d / f"{lab}_station_scape.glb")
tex = cv2.imdecode(np.frombuffer(g['images'][0], np.uint8), cv2.IMREAD_COLOR)
pano = cv2.imread(str(d / f"{lab}_360_3DTD.jpg")); pano = pano[: pano.shape[0] // 2]
H0, W0 = pano.shape[:2]
z = np.load(d / f"{lab}_ods_centre_depth.npz"); rng = z["range"]
sky_p = ~(np.isfinite(rng) & (rng > 0))
print(lab, "range", rng.shape, "sky share", sky_p.mean())
# disc texels from el -2 deg outward (the band and the compressed zone)
S = m["size"]; c = S / 2.0
rho0 = float(dm.rho_of(88.0, m))
yy, xx = np.mgrid[0:S, 0:S]
dx = xx + 0.5 - c; dy = c - (yy + 0.5); rho = np.hypot(dx, dy)
sel = (rho >= rho0) & (rho <= m["rpx"])
r = rho[sel]
th = np.where(r <= m["knee_rho"], r / m["ppd"], m["knee_deg"] + (r - m["knee_rho"]) / (m["rpx"] - m["knee_rho"]) * (180 - m["knee_deg"]))
az = np.degrees(np.arctan2(dx[sel], dy[sel])) % 360
el = th - 90.0
col = (az / 360 * W0 - 0.5).astype(np.float32); row = ((90 - el) / 180 * H0 - 0.5).astype(np.float32)
def remap1(src, mx, my, interp):
    n = len(mx); k = 8192; pad = (-n) % k
    mx2 = np.concatenate([mx, np.zeros(pad, np.float32)]).reshape(-1, k); my2 = np.concatenate([my, np.zeros(pad, np.float32)]).reshape(-1, k)
    o = cv2.remap(src, mx2, my2, interp, borderMode=cv2.BORDER_WRAP)
    return o.reshape(-1, *src.shape[2:])[:n] if src.ndim == 3 else o.reshape(-1)[:n]
pc = remap1(pano, col, row, cv2.INTER_LINEAR).astype(np.float32)
sk = remap1(sky_p.astype(np.float32), (az / 360 * sky_p.shape[1] - 0.5).astype(np.float32), ((90 - el) / 180 * sky_p.shape[0] - 0.5).astype(np.float32), cv2.INTER_LINEAR)
# soften the land/sky edge by 1 disc texel; above the knee everything is the panorama's (the disc holds 1.5 px/deg there)
w = np.clip(sk, 0, 1)
w[th > m["knee_deg"]] = 1.0
cur = tex[sel].astype(np.float32)
tex2 = tex.copy()
tex2[sel] = np.clip(cur * (1 - w[:, None]) + pc * w[:, None], 0, 255).astype(np.uint8)
print("band texels", sel.sum(), "from the panorama", float((w > 0.5).mean()))
cv2.imwrite(f"/tmp/{lab}_discB.jpg", tex2, [cv2.IMWRITE_JPEG_QUALITY, 92])
jpg = open(f"/tmp/{lab}_discB.jpg", "rb").read()
T = g['meshes']['terrain'][0]; Hm = g['meshes']['horizon'][0]; Rv = g['meshes']['rover'][0]
uvh = dm.uv_of(Hm['V'].astype(float), m)
rover_jpg = g['images'][Rv['image']]
parts = [("terrain", T['V'], T['F'], T['uv'], jpg), ("horizon", Hm['V'], Hm['F'], uvh, "terrain"), ("rover", Rv['V'], Rv['F'], Rv['uv'], rover_jpg)]
out = Path(f"/tmp/kweb/{lab}_B.glb"); out.write_bytes(station_mesh.glb_bytes(parts, {"study": "shell on the disc"}))
print("written", out, out.stat().st_size / 1e6, "MB")
