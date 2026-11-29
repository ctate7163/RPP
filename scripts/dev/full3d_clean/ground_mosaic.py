"""Ground mosaic experiment (the terrain's version of rover_blur/deck_mosaic.py): the ground 2 to 6 m from the pivot
seen from above at 3 mm, colored from the station's primary Navcam frames (a) with the pipeline's blend (parallax
about the pivot's ray, the 4 strongest frames, two bands), (b) the low band blended and the detail from the best-
resolved frame (focal / range, power 64, the feather kept), (c) one frame for both bands.  Sharpness = mean
|Laplacian| where (a) mixes two frames or more; seams = the mean step of the low band across a change of (b)'s frame.
usage: ground_mosaic.py <station dir> <block colmap> <out prefix>"""
import sys, json, os, numpy as np, cv2, open3d as o3d, pycolmap
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/rover_model_study')
from colmapbin import poses
from rpp.ibr import rover_fit as rf
S, B, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MM, R0, R1 = float(os.environ.get('GM_MM', 4.0)), float(os.environ.get('GM_R0', 2.0)), float(os.environ.get('GM_R1', 5.5))
st = json.load(open(S + '/station.json')); P = np.array(st['pivot_block_m']); u = np.array(st['up_block']); e = np.array(st['east_block']); nn = np.array(st['north_block'])
ps = poses(B + '/sparse/cahv_ba', B + '/project.json')
frames = []
for n in rf.primary_frames(st):
    jp = f'{S}/photometry_jpg/{n[:-4]}_image.jpg'
    if n in ps and os.path.isfile(jp):
        mid, w, h, prm = ps[n]['cam']
        frames.append(rf.Frame(n, ps[n]['R'], ps[n]['t'], pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm)), cv2.imread(jp, cv2.IMREAD_GRAYSCALE)))
m = o3d.io.read_triangle_mesh(S + '/mesh.ply'); V = np.asarray(m.vertices); F = np.asarray(m.triangles)
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
ax = np.arange(-R1, R1, MM / 1000); GX, GY = np.meshgrid(ax, ax); H, W = GX.shape
ring = (np.hypot(GX, GY) >= R0) & (np.hypot(GX, GY) <= R1)
o = P + GX.ravel()[:, None] * e + GY.ravel()[:, None] * nn + 3.0 * u
hit = sc.cast_rays(o3d.core.Tensor(np.hstack([o, np.repeat(-u[None], len(o), 0)]).astype(np.float32)))
th = hit['t_hit'].numpy(); okg = np.isfinite(th) & ring.ravel()
gid = np.flatnonzero(okg); X = (o - th[:, None] * u)[gid]; ok = np.ones(len(X), bool); del o, th
N = len(X); K = len(frames); print('frames', K, 'pixels', int(ok.sum()), flush=True)
def samp(im, uu, vv, interp):
    out = np.zeros(len(uu), np.float32)
    for a_ in range(0, len(uu), 30000):
        out[a_:a_ + 30000] = cv2.remap(im, uu[a_:a_ + 30000].astype(np.float32)[None], vv[a_:a_ + 30000].astype(np.float32)[None], interp)[0]
    return out
img = np.zeros((K, N), np.float32); lo = np.zeros((K, N), np.float16); wpar = np.zeros((K, N), np.float32); wres = np.zeros((K, N), np.float32); fes = np.zeros((K, N), np.float32)
d_eye = X - P; d_eye /= np.maximum(np.linalg.norm(d_eye, axis=1), 1e-9)[:, None]
for k, f in enumerate(frames):
    uv, okp = f.project(np.where(ok[:, None], X, f.C + f.R[2]))
    h, w = f.image.shape
    ins = ok & okp & (uv[:, 0] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] > 2) & (uv[:, 1] < h - 3)
    dd = X - f.C; L = np.linalg.norm(dd, axis=1); dd /= np.maximum(L, 1e-9)[:, None]
    ii = np.flatnonzero(ins)
    if not len(ii): continue
    r = sc.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(f.C[None], len(ii), 0), dd[ii]]).astype(np.float32)))
    vis = np.zeros(N, bool); vis[ii] = np.abs(r['t_hit'].numpy() - L[ii]) < 0.01 + 0.002 * L[ii]
    ii = np.flatnonzero(vis)
    if not len(ii): continue
    low = cv2.GaussianBlur(f.image, (0, 0), 0.006 * min(h, w))
    img[k, ii] = samp(f.image, uv[ii, 0], uv[ii, 1], cv2.INTER_CUBIC); lo[k, ii] = samp(low, uv[ii, 0], uv[ii, 1], cv2.INTER_LINEAR)
    dist = np.minimum.reduce([uv[ii, 0], w - 1 - uv[ii, 0], uv[ii, 1], h - 1 - uv[ii, 1]])
    fe = np.clip(dist / (0.03 * min(h, w)), 0, 1); fe = fe * fe * (3 - 2 * fe)
    ang = np.arccos(np.clip((dd[ii] * d_eye[ii]).sum(1), -1, 1))
    wpar[k, ii] = fe * (1 / (1 + ang / 0.02)) ** 4
    wres[k, ii] = w / L[ii]; fes[k, ii] = fe
wp = wpar.copy(); thr = np.sort(wp, axis=0)[-4] if K >= 4 else 0; wp[wp < thr] = 0
sw = wp.sum(0); a = (wp * img).sum(0) / np.maximum(sw, 1e-9); lowmix = (wp * lo).sum(0) / np.maximum(sw, 1e-9)
neff = np.where(sw > 0, sw ** 2 / np.maximum((wp ** 2).sum(0), 1e-12), 0)
rmax = (wres * (fes > 1e-3)).max(0)
wb = fes * (np.minimum(wres / np.maximum(rmax, 1e-9), 1)) ** 64
swb = wb.sum(0); b = lowmix + (wb * (img - lo)).sum(0) / np.maximum(swb, 1e-9)
best = wb.argmax(0); c = img[best, np.arange(N)]
def full(z, fill=0):
    g = np.full(H * W, fill, z.dtype); g[gid] = z; return g
def sharp(z, msk):
    g = cv2.Laplacian(cv2.GaussianBlur(full(z).reshape(H, W).astype(np.float32), (0, 0), 0.7), cv2.CV_32F); return float(np.abs(g.ravel()[gid][msk]).mean())
def seams(z, lab, msk):                                   # the mean step of the low-passed picture across a change of frame
    zz = cv2.GaussianBlur(full(z).reshape(H, W).astype(np.float32), (0, 0), 2.0); L_ = full(lab, -1).reshape(H, W); M = full(msk, False).reshape(H, W)
    s = []
    for dy, dx in ((0, 1), (1, 0)):
        ch = (L_[dy:, dx:] != L_[:H - dy, :W - dx]) & M[dy:, dx:] & M[:H - dy, :W - dx]
        s.append(np.abs(zz[dy:, dx:] - zz[:H - dy, :W - dx])[ch])
    s = np.concatenate(s); return float(s.mean()) if len(s) else 0.0, int(len(s))
msk = (sw > 0) & (swb > 0) & (neff > 1.5)
base = (sw > 0) & (swb > 0)
rec = dict(frames=K, pixels=int(base.sum()), share_blended=round(float(msk.sum() / max(base.sum(), 1)), 3), neff_median=round(float(np.median(neff[sw > 0])), 2),
           sharp_blend=round(sharp(a, msk), 3), sharp_best_detail=round(sharp(b, msk), 3), sharp_one_frame=round(sharp(c, msk), 3),
           seam_best_detail=seams(b, best, base), seam_one_frame=seams(c, best, base), seam_blend_same_places=seams(a, best, base))
json.dump(rec, open(OUT + '.json', 'w')); print(OUT, rec)
for nm_, z in (('blend', a), ('bestdetail', b), ('oneframe', c)):
    cv2.imwrite(f'{OUT}_{nm_}.png', np.clip(full(z).reshape(H, W), 0, 255).astype(np.uint8)[::-1])
