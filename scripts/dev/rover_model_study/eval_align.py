"""How far apart the station's frames land on the rover model (the texture blur), for a model variant:
pairwise tangent-plane shift (mm) at the same surface samples.
usage: eval_align.py <station> <block> <out.json> [pieces.json] [placement.json] [n]"""
import sys, json, numpy as np, cv2, open3d as o3d, pycolmap, glob, os
sys.path.insert(0, '/home/claude/rstudy'); sys.path.insert(0, '/home/claude/rpp/src')
from colmapbin import poses
from rpp.ibr import rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
S, B, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PJ = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != '-' else None
PL = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != '-' else None
N = int(sys.argv[6]) if len(sys.argv) > 6 else 12000
STEP, HALF = 0.001, 20
deck = json.load(open(S + '/with_rover/rover_deck.json'))
Rbn, tbn = np.array(deck['R_block_from_rnav']), np.array(deck['t_block_from_rnav'])
if PL:                                   # placement correction (RNAV mm -> RNAV mm, chain side) folded into the pose
    pl = json.load(open(PL)); Rc, tc = np.array(pl['R']), np.array(pl['t']) / 1000
    # Y_true_nav = Rc Y_nav + tc  -> the model (true) in the block: X_b = Rbn Rc^T (X_nav - tc) + tbn
    Rbn, tbn = Rbn @ Rc.T, tbn - Rbn @ Rc.T @ tc
st = json.load(open(S + '/station.json'))
ps = poses(B + '/sparse/cahv_ba', B + '/project.json')
names = [os.path.basename(f)[:-10] + '.png' for f in glob.glob(S + '/photometry_jpg/N?F_*_image.jpg')]
names = [n for n in names if n in ps and n in st['images']]
PARTS = ['body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna']
V0, F0, meta = rm.load(PARTS); V0 = V0.copy()
raw = rm._cache['raw']; Pf = raw[2][np.isin(raw[2], [raw[3]['parts'].index(p) for p in PARTS])]; pn = raw[3]['parts']
if PJ and PJ.endswith('.npz'):
    z = np.load(PJ); keep = ~np.isin(Pf, [pn.index(p) for p in ['body', 'arm_base', 'antenna']])
    Fo = F0[keep]; uo = np.unique(Fo); ro = -np.ones(len(V0), int); ro[uo] = np.arange(len(uo))
    V0 = np.vstack([V0[uo], z['V']]); F0 = np.vstack([ro[Fo], z['F'] + len(uo)])
    Pf = np.r_[Pf[keep], np.full(len(z['F']), pn.index('body'))]
elif PJ:
    FP = ['body', 'arm_base', 'antenna']
    sel = np.isin(Pf, [pn.index(p) for p in FP])
    key = np.round(V0 * 1e4).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).ravel()
    Fw = inv[F0[sel]]; n = int(inv.max()) + 1
    _, lab = connected_components(coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n)), directed=False)
    # piece ids must match fit_pieces (it numbered over the FIT_PARTS-only model): rebuild that numbering
    V1, F1, _ = rm.load(FP)
    k1 = np.round(V1 * 1e4).astype(np.int64); _, i1 = np.unique(k1, axis=0, return_inverse=True); i1 = np.asarray(i1).ravel()
    Fw1 = i1[F1]; n1 = int(i1.max()) + 1
    _, lab1 = connected_components(coo_matrix((np.ones(3 * len(Fw1)), (np.r_[Fw1[:, 0], Fw1[:, 1], Fw1[:, 2]], np.r_[Fw1[:, 1], Fw1[:, 2], Fw1[:, 0]])), shape=(n1, n1)), directed=False)
    piece1 = lab1[Fw1[:, 0]]
    # F1 is a subset of F0's rows in the same order (load filters faces by part)
    rows = np.flatnonzero(sel)
    moved = np.zeros(len(V0), bool)
    for r in json.load(open(PJ)):
        if not r.get('accept', True): continue
        fs = rows[piece1 == r['piece']]
        vi = np.unique(F0[fs]); ctr, R, t = np.array(r['center']), np.array(r['R']), np.array(r['t'])
        V0[vi] = (V0[vi] - ctr) @ R.T + ctr + t; moved[vi] = True
Vb = (V0 + MECH_IN_RNAV_M) @ Rbn.T + tbn
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(Vb.astype(np.float32), F0.astype(np.uint32))
a, b_, c = Vb[F0[:, 0]], Vb[F0[:, 1]], Vb[F0[:, 2]]
cr = np.cross(b_ - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1); nrm = cr / np.maximum(2 * area, 1e-15)[:, None]
rng = np.random.default_rng(7)
ti = rng.choice(len(F0), N, p=area / area.sum())           # the same samples for every variant (same rng, same faces)
u, v = rng.random(N), rng.random(N); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
X = a[ti] + u[:, None] * (b_ - a)[ti] + v[:, None] * (c - a)[ti]; n = nrm[ti]
cams, imgs = {}, {}
for nm in names:
    mid, w, h, prm = ps[nm]['cam']
    cams[nm] = pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm))
    imgs[nm] = cv2.cvtColor(cv2.imread(S + '/photometry_jpg/' + nm[:-4] + '_image.jpg'), cv2.COLOR_BGR2GRAY).astype(np.float32)
def proj(nm, P):
    R, t = ps[nm]['R'], ps[nm]['t']; Pc = P @ R.T + t; ok = Pc[:, 2] > 0.05
    uv = np.full((len(P), 2), np.nan)
    if ok.any(): uv[ok] = np.asarray(cams[nm].img_from_cam(Pc[ok] / Pc[ok, 2:3]))
    return uv * (imgs[nm].shape[1] / cams[nm].width) - 0.5, ok
see = {}
for nm in names:
    uv, ok = proj(nm, X); H, W = imgs[nm].shape
    ins = ok & (uv[:, 0] > 30) & (uv[:, 0] < W - 30) & (uv[:, 1] > 30) & (uv[:, 1] < H - 30)
    C = ps[nm]['C']; dd = X - C; L = np.linalg.norm(dd, axis=1); dd /= L[:, None]
    vis = np.zeros(N, bool)
    if ins.any():
        r = scene.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(C[None], ins.sum(), 0), dd[ins]]).astype(np.float32)))
        vis[ins] = np.abs(r['t_hit'].numpy() - L[ins]) < 0.003
    see[nm] = vis & (np.abs((-dd * n).sum(1)) > 0.4)
up = np.array([0, 0, 1.0])
e1 = np.cross(n, up); bad = np.linalg.norm(e1, axis=1) < 0.2; e1[bad] = np.cross(n[bad], [1, 0, 0])
e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(n, e1)
g = (np.arange(2 * HALF) - HALF + 0.5) * STEP; GX, GY = np.meshgrid(g, g)
win = cv2.createHanningWindow((2 * HALF, 2 * HALF), cv2.CV_32F)
def patch(nm, i):
    P = X[i] + GX[..., None] * e1[i] + GY[..., None] * e2[i]
    uv, ok = proj(nm, P.reshape(-1, 3))
    if not ok.all(): return None
    p = cv2.remap(imgs[nm], uv[:, 0].reshape(GX.shape).astype(np.float32), uv[:, 1].reshape(GX.shape).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return p if np.isfinite(p).all() and p.std() > 4 else None
rows_out = []
for i in range(N):
    who = [nm for nm in names if see[nm][i]]
    if len(who) < 2: continue
    P = {w: patch(w, i) for w in who}; P = {k: v for k, v in P.items() if v is not None}
    ks = list(P)
    for j in range(len(ks)):
        for k in range(j + 1, len(ks)):
            pa, pb = P[ks[j]], P[ks[k]]
            pa = ((pa - pa.mean()) / pa.std()).astype(np.float32); pb = ((pb - pb.mean()) / pb.std()).astype(np.float32)
            (dx, dy), resp = cv2.phaseCorrelate(pa, pb, win)
            M = np.float32([[1, 0, -dx], [0, 1, -dy]]); pbs = cv2.warpAffine(pb, M, pb.shape[::-1], borderMode=cv2.BORDER_REFLECT)
            cc = HALF // 2
            n1 = float(np.corrcoef(pa[cc:-cc, cc:-cc].ravel(), pbs[cc:-cc, cc:-cc].ravel())[0, 1])
            n0 = float(np.corrcoef(pa[cc:-cc, cc:-cc].ravel(), pb[cc:-cc, cc:-cc].ravel())[0, 1])
            rows_out.append([i, j, k, float(np.hypot(dx, dy)) * STEP * 1000, n0, n1, float(resp), pn[int(Pf[ti[i]])]])
json.dump(dict(names=names, rows=rows_out), open(OUT, 'w'))
r = np.array([x[3:7] for x in rows_out], float); good = (r[:, 2] > 0.6) & (r[:, 3] > 0.08) & (r[:, 0] < 20)
print('pairs %d good %d: shift median %.2f p75 %.2f p90 %.2f mm; ncc as projected %.3f' % (len(r), good.sum(), np.median(r[good, 0]), np.percentile(r[good, 0], 75), np.percentile(r[good, 0], 90), np.median(r[good, 1])))
