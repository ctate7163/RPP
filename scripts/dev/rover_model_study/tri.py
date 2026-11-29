"""Multi-view triangulation of rover-surface features at one station from its own Navcam frames (SfM poses),
expressed in RMECH through the station's rover pose; compared with the NASA model.
usage: tri.py <station_dir_with_rover_deck_and_photometry> <block_colmap_dir> <out.json> [n_samples]"""
import sys, json, numpy as np, cv2, open3d as o3d, pycolmap
sys.path.insert(0, '/home/claude/rstudy'); sys.path.insert(0, '/home/claude/rpp/src')
from colmapbin import poses
from rpp.ibr import rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
S, B, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 8000
STEP, HALF = 0.0008, 20                       # 0.8 mm samples, 32 mm patch
rng = np.random.default_rng(2)
deck = json.load(open(S + '/with_rover/rover_deck.json'))
Rbn, tbn = np.array(deck['R_block_from_rnav']), np.array(deck['t_block_from_rnav'])
st = json.load(open(S + '/station.json'))
ps = poses(B + '/sparse/cahv_ba', B + '/project.json')
import glob, os
names = [os.path.basename(f)[:-10] + '.png' for f in glob.glob(S + '/photometry_jpg/N?F_*_image.jpg')]
names = [n for n in names if n in ps and n in st['images']]
PARTS = ['body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna']
V0, F0, meta = rm.load(PARTS)
Vb = (V0 + MECH_IN_RNAV_M) @ Rbn.T + tbn            # RMECH -> RNAV -> block
_, _, _, _ = rm._cache['raw']
Pf_all = rm._cache['raw'][2]; parts_all = rm._cache['raw'][3]['parts']
ids = [parts_all.index(p) for p in PARTS]
Fpart = Pf_all[np.isin(Pf_all, ids)]
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(Vb.astype(np.float32), F0.astype(np.uint32))
a, b_, c = Vb[F0[:, 0]], Vb[F0[:, 1]], Vb[F0[:, 2]]
cr = np.cross(b_ - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1); nrm = cr / np.maximum(2 * area, 1e-15)[:, None]
VFMODE = len(sys.argv) > 4 and sys.argv[4] == 'vf'
if VFMODE:
    from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
    vfj = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
    seeds = {k: np.array(v['rnav_mm']) / 1000 for k, v in vfj.items() if v.get('class') != 'stowed_arm'}
    seeds.update({k: (np.array(v) + MECH_TO_NAV_MM) / 1000 for k, v in SURVEY_MECH_MM.items()})
    seed_names = list(seeds)
    Xn = np.array([seeds[k] for k in seed_names])
    X = Xn @ Rbn.T + tbn
    cl = scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    ti = cl['primitive_ids'].numpy().astype(np.int64); n = nrm[ti]; N = len(X)
else:
    ti = rng.choice(len(F0), N, p=area / area.sum())
    u, v = rng.random(N), rng.random(N); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
    X = a[ti] + u[:, None] * (b_ - a)[ti] + v[:, None] * (c - a)[ti]; n = nrm[ti]
cams, imgs = {}, {}
for nm in names:
    mid, w, h, prm = ps[nm]['cam']
    assert mid == 10, (nm, mid)
    cams[nm] = pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm))
    imgs[nm] = cv2.cvtColor(cv2.imread(S + '/photometry_jpg/' + nm[:-4] + '_image.jpg'), cv2.COLOR_BGR2GRAY).astype(np.float32)
def proj(nm, P):
    R, t = ps[nm]['R'], ps[nm]['t']; Pc = P @ R.T + t; ok = Pc[:, 2] > 0.05
    uv = np.full((len(P), 2), np.nan)
    if ok.any(): uv[ok] = np.asarray(cams[nm].img_from_cam(Pc[ok] / Pc[ok, 2:3]))
    return uv * (imgs[nm].shape[1] / cams[nm].width) - 0.5, ok
def ray(nm, uv):
    sc = imgs[nm].shape[1] / cams[nm].width
    xy = np.asarray(cams[nm].cam_from_img((np.atleast_2d(uv) + 0.5) / sc))
    d = np.hstack([xy, np.ones((len(xy), 1))]) @ ps[nm]['R']; return d / np.linalg.norm(d, axis=1)[:, None]
see = {}
for nm in names:
    uv, ok = proj(nm, X); H, W = imgs[nm].shape
    ins = ok & (uv[:, 0] > 30) & (uv[:, 0] < W - 30) & (uv[:, 1] > 30) & (uv[:, 1] < H - 30)
    C = ps[nm]['C']; dd = X - C; L = np.linalg.norm(dd, axis=1); dd /= L[:, None]
    vis = np.zeros(N, bool)
    if ins.any():
        r = scene.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(C[None], ins.sum(), 0), dd[ins]]).astype(np.float32)))
        vis[ins] = (r['t_hit'].numpy() > L[ins] - (0.02 if VFMODE else 0.003)) & (r['t_hit'].numpy() < L[ins] + (0.02 if VFMODE else 0.003))
    cosang = np.abs((-dd * n).sum(1))
    see[nm] = vis & (cosang > 0.4)
up = np.array([0, 0, 1.0])
e1 = np.cross(n, up); bad = np.linalg.norm(e1, axis=1) < 0.2; e1[bad] = np.cross(n[bad], [1, 0, 0])
e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(n, e1)
g = (np.arange(2 * HALF) - HALF + 0.5) * STEP
GX, GY = np.meshgrid(g, g)
win = cv2.createHanningWindow((2 * HALF, 2 * HALF), cv2.CV_32F)
def patch(nm, center, i):
    P = center + GX[..., None] * e1[i] + GY[..., None] * e2[i]
    uv, ok = proj(nm, P.reshape(-1, 3))
    if not ok.all(): return None
    mx = uv[:, 0].reshape(GX.shape).astype(np.float32); my = uv[:, 1].reshape(GX.shape).astype(np.float32)
    p = cv2.remap(imgs[nm], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return p if np.isfinite(p).all() else None
def ncc(p, q):
    c = HALF // 2; p, q = p[c:-c, c:-c].ravel(), q[c:-c, c:-c].ravel()
    return float(np.corrcoef(p, q)[0, 1])
def res_px(nm, Y, uvobs):
    uv, ok = proj(nm, Y[None]); return float(np.linalg.norm(uv[0] - uvobs))
pts = []
for i in range(N):
    who = [nm for nm in names if see[nm][i]]
    if len(who) < 2: continue
    # reference: the frame seeing the point most face-on and nearest
    sc_ = [abs(np.dot(n[i], (ps[w]['C'] - X[i]) / np.linalg.norm(ps[w]['C'] - X[i]))) / np.linalg.norm(ps[w]['C'] - X[i]) * imgs[w].shape[1] for w in who]
    ref = who[int(np.argmax(sc_))]
    pr = patch(ref, X[i], i)
    if pr is None or pr.std() < 4: continue
    prn = (pr - pr.mean()) / pr.std()
    obs = {ref: proj(ref, X[i][None])[0][0]}
    for w in who:
        if w == ref: continue
        center = X[i].copy(); okm = False
        for it in range(3):                     # iterate: shift the plane point until the patches line up
            pb = patch(w, center, i)
            if pb is None or pb.std() < 4: break
            pbn = (pb - pb.mean()) / pb.std()
            (dx, dy), resp = cv2.phaseCorrelate(prn.astype(np.float32), pbn.astype(np.float32), win)
            cands = [center + (dx * e1[i] + dy * e2[i]) * STEP, center - (dx * e1[i] + dy * e2[i]) * STEP]
            best = None
            for cc in cands:
                q = patch(w, cc, i)
                if q is None: continue
                s = ncc(prn, q)
                if best is None or s > best[0]: best = (s, cc)
            if best is None: break
            center = best[1]
            if np.hypot(dx, dy) < 0.15: okm = best[0] > 0.7; break
            okm = best[0] > 0.7
        if okm and np.linalg.norm(center - X[i]) < (0.012 if VFMODE else 0.03):
            obs[w] = proj(w, center[None])[0][0]
    if len(obs) < 2: continue
    # triangulate (least squares of the rays), reprojection residuals
    A = np.zeros((3, 3)); bb = np.zeros(3)
    for w, uvw in obs.items():
        d = ray(w, uvw)[0]; Pm = np.eye(3) - np.outer(d, d); A += Pm; bb += Pm @ ps[w]['C']
    try: Y = np.linalg.solve(A, bb)
    except np.linalg.LinAlgError: continue
    rr = {w: res_px(w, Y, uvw) for w, uvw in obs.items()}
    Ymech = (Y - tbn) @ Rbn - MECH_IN_RNAV_M
    pts.append(dict(i=i, name=(seed_names[i] if VFMODE else None), Y_rnav=((Y - tbn) @ Rbn).tolist(), X_mech=((X[i] - tbn) @ Rbn - MECH_IN_RNAV_M).tolist(), Y_mech=Ymech.tolist(),
                    n_mech=(n[i] @ Rbn).tolist(), part=parts_all[int(Fpart[ti[i]])], ref=ref, frames=list(obs),
                    res_px=rr, along_n_mm=float(1000 * np.dot(Y - X[i], n[i])),
                    off_mm=float(1000 * np.linalg.norm(Y - X[i])),
                    ranges=[float(np.linalg.norm(Y - ps[w]['C'])) for w in obs]))
json.dump(dict(station=st['station'], names=names, deck=deck, pts=pts), open(OUT, 'w'))
print(len(pts), 'points triangulated')
