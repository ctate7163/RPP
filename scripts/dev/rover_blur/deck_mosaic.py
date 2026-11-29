"""Deck mosaic experiment: the rover deck seen from above (RMECH, 1 mm per pixel), colored from the station's own
Navcam frames with (a) the pipeline's blend (parallax weights about the pivot ray, top 4 frames, two bands) and
(b) one frame per place for the detail band (the best-resolved frame, chosen over smooth regions), at a given
rover pose and model.  usage: deck_mosaic.py <station dir> <block colmap> <rover_deck.json> <out prefix> [base]"""
import sys, json, os, numpy as np, cv2, open3d as o3d, pycolmap
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/rover_model_study')
from colmapbin import poses
from rpp.ibr import rover_fit as rf, rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
S, B, DECK, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
if len(sys.argv) > 5 and sys.argv[5] == 'base':
    rm.ROVER_REFINED = False; rm._cache.clear()
MM = 1.0
X0, X1, Y0, Y1 = -1.15, 1.0, -0.7, 0.7                       # RMECH m: the deck
pose = json.load(open(DECK)); R, t = rf.pose_matrix(pose)
st = json.load(open(S + '/station.json')); pivot = np.array(st['pivot_block_m'])
ps = poses(B + '/sparse/cahv_ba', B + '/project.json')
frames = []
for n in rf.primary_frames(st):
    jp = f'{S}/photometry_jpg/{n[:-4]}_image.jpg'
    if n in ps and os.path.isfile(jp):
        mid, w, h, prm = ps[n]['cam']
        frames.append(rf.Frame(n, ps[n]['R'], ps[n]['t'], pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm)), cv2.imread(jp, cv2.IMREAD_GRAYSCALE)))
V, F, P = rf.model_block(pose, ('body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna'))
sc = rf._scene(V, F); nrm, _ = rf._normals(V, F)
xs = np.arange(X0, X1, MM / 1000); ys = np.arange(Y0, Y1, MM / 1000)
GX, GY = np.meshgrid(xs, ys); H, W = GX.shape
top = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, -1.2)], 1)            # 1.2 m above the deck (z down)
o = (top + MECH_IN_RNAV_M) @ R.T + t; dn = R @ np.array([0, 0, 1.0])
hit = sc.cast_rays(o3d.core.Tensor(np.hstack([o, np.repeat(dn[None], len(o), 0)]).astype(np.float32)))
th = hit['t_hit'].numpy(); ok = np.isfinite(th) & (th < 1.6)                  # the top surfaces, not the ground
X = o + th[:, None] * dn; n = nrm[hit['primitive_ids'].numpy().astype(np.int64) % len(nrm)]
N = len(X); K = len(frames)
def samp(im, u, v, interp):
    out = np.zeros(len(u), np.float32)
    for a_ in range(0, len(u), 30000):
        out[a_:a_ + 30000] = cv2.remap(im, u[a_:a_ + 30000].astype(np.float32)[None], v[a_:a_ + 30000].astype(np.float32)[None], interp)[0]
    return out
img = np.zeros((K, N), np.float32); lo = np.zeros((K, N), np.float32); wpar = np.zeros((K, N), np.float32); wres = np.zeros((K, N), np.float32); wcen = np.zeros((K, N), np.float32); fes = np.zeros((K, N), np.float32); CEN_P = float(os.environ.get('CEN_P', 8))
d_eye = X - pivot; d_eye /= np.linalg.norm(d_eye, axis=1)[:, None]
for k, f in enumerate(frames):
    uv, okp = f.project(np.where(ok[:, None], X, f.C + f.R[2]))
    h, w = f.image.shape
    ins = ok & okp & (uv[:, 0] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] > 2) & (uv[:, 1] < h - 3)
    dd = X - f.C; L = np.linalg.norm(dd, axis=1); dd /= L[:, None]
    vis = np.zeros(N, bool); ii = np.flatnonzero(ins)
    if not len(ii): continue
    r = sc.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(f.C[None], len(ii), 0), dd[ii]]).astype(np.float32)))
    vis[ii] = np.abs(r['t_hit'].numpy() - L[ii]) < 0.004
    ii = np.flatnonzero(vis)
    if not len(ii): continue
    low = cv2.GaussianBlur(f.image, (0, 0), 0.006 * min(h, w))
    img[k, ii] = samp(f.image, uv[ii, 0], uv[ii, 1], cv2.INTER_CUBIC)
    lo[k, ii] = samp(low, uv[ii, 0], uv[ii, 1], cv2.INTER_LINEAR)
    dist = np.minimum.reduce([uv[ii, 0], w - 1 - uv[ii, 0], uv[ii, 1], h - 1 - uv[ii, 1]])
    fe = np.clip(dist / (0.03 * min(h, w)), 0, 1); fe = fe * fe * (3 - 2 * fe)
    ang = np.arccos(np.clip((dd[ii] * d_eye[ii]).sum(1), -1, 1))
    wpar[k, ii] = fe * (1 / (1 + ang / 0.02)) ** 4                           # the pipeline's detail weight on near surfaces
    rr = (w / L[ii]); wcen[k, ii] = rr
    fes[k, ii] = fe
    facing = np.clip(-(dd[ii] * n[ii]).sum(1), 0, 1)
    wres[k, ii] = fe * facing * w / L[ii]                                    # px per m on the surface (resolution x facing)
# (a) the pipeline's blend: the 4 strongest frames
wp = wpar.copy(); thr = np.sort(wp, axis=0)[-4] if K >= 4 else 0; wp[wp < thr] = 0
sw = wp.sum(0); a = (wp * img).sum(0) / np.maximum(sw, 1e-9)
neff = np.where(sw > 0, sw ** 2 / np.maximum((wp ** 2).sum(0), 1e-12), 0)
# (b) the low band blended as before, the detail from one frame: the best-resolved, its choice smoothed over 15 mm
ws = np.stack([cv2.GaussianBlur(wres[k].reshape(H, W), (0, 0), 15.0).ravel() * (wres[k] > 0) for k in range(K)])
best = ws.argmax(0); has = ws.max(0) > 0
swl = wp.sum(0); lowmix = (wp * lo).sum(0) / np.maximum(swl, 1e-9)
b = np.where(has, lowmix + (img - lo)[best, np.arange(N)], 0)
c = np.where(has, img[best, np.arange(N)], 0)                               # (c) one frame, both bands
wc = fes * (wcen / np.maximum(wcen.max(0), 1e-9)) ** CEN_P
swc = wc.sum(0); dimg = (wc * img).sum(0) / np.maximum(swc, 1e-9)
neffd = np.where(swc > 0, swc ** 2 / np.maximum((wc ** 2).sum(0), 1e-12), 0)
def sharp(z, m):
    g = cv2.Laplacian(cv2.GaussianBlur(z.reshape(H, W), (0, 0), 0.7), cv2.CV_32F); return float(np.abs(g.ravel()[m]).mean())
m = (sw > 0) & has & (neff > 1.5)                                            # where the pipeline blends two frames or more
rec = dict(frames=K, pixels=int(m.sum()), neff_median=float(np.median(neff[sw > 0])), share_blended=float((neff[sw > 0] > 1.5).mean()),
           sharp_blend=sharp(a, m), sharp_best_detail=sharp(b, m), sharp_one_frame=sharp(c, m), sharp_central=sharp(dimg, m), neff_central=float(np.median(neffd[swc > 0])))
json.dump(rec, open(OUT + '.json', 'w')); print(OUT, rec)
for nm_, z in (('blend', a), ('bestdetail', b), ('oneframe', c), ('central', dimg)):
    cv2.imwrite(f'{OUT}_{nm_}.png', np.clip(z.reshape(H, W), 0, 255).astype(np.uint8))
cv2.imwrite(OUT + '_neff.png', np.clip(60 * neff.reshape(H, W), 0, 255).astype(np.uint8))
