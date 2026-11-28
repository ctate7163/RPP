"""How far apart the Navcam frames land on the rover model at Sol0052: tangent-plane patches from each frame,
phase-correlated pairwise. 1 patch px = STEP_MM on the surface."""
import sys, json, numpy as np, cv2, open3d as o3d, pycolmap
sys.path.insert(0, '/home/claude/rstudy')
from colmapbin import poses
B = '/mnt/user-data/uploads/mars2020_sol_0015_van_zyl_overlook_huge/colmap/'
S = '/mnt/user-data/uploads/rover_blocks--single_sites/Sol0052/'
STEP_MM, HALF = 1.0, 24
rng = np.random.default_rng(1)
ps = poses(B + 'sparse/cahv_ba', B + 'project.json')
names = [n for n in ps if '0052_06715' in n and 'N0032046' in n and n[0] == 'N']
mesh = o3d.io.read_triangle_mesh(S + 'with_rover/mesh.ply')
V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
r0, r1 = json.load(open(S + 'with_rover/mesh_report.json'))['rover_triangles']
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(V.astype(np.float32), F.astype(np.uint32))
Fr = F[r0:r1]
a, b_, c = V[Fr[:, 0]], V[Fr[:, 1]], V[Fr[:, 2]]
cr = np.cross(b_ - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1); nrm = cr / np.maximum(2 * area, 1e-12)[:, None]
N = 6000
ti = rng.choice(len(Fr), N, p=area / area.sum())
u, v = rng.random(N), rng.random(N); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
X = a[ti] + u[:, None] * (b_ - a)[ti] + v[:, None] * (c - a)[ti]; n = nrm[ti]
cams, imgs = {}, {}
for nm in names:
    mid, w, h, prm = ps[nm]['cam']
    cams[nm] = pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm))
    imgs[nm] = cv2.cvtColor(cv2.imread(S + 'photometry_jpg/' + nm[:-4] + '_image.jpg'), cv2.COLOR_BGR2GRAY).astype(np.float32)
def proj(nm, P):
    R, t = ps[nm]['R'], ps[nm]['t']; Pc = P @ R.T + t
    ok = Pc[:, 2] > 0.05
    uv = np.full((len(P), 2), np.nan)
    if ok.any():
        uv[ok] = np.asarray(cams[nm].img_from_cam(Pc[ok] / Pc[ok, 2:3]))
    sc = imgs[nm].shape[1] / cams[nm].width
    return uv * sc - 0.5, ok
def visible(nm, P):
    C = ps[nm]['C']; d = P - C; L = np.linalg.norm(d, axis=1); d /= L[:, None]
    r = scene.cast_rays(o3d.core.Tensor(np.hstack([np.repeat(C[None], len(P), 0), d]).astype(np.float32)))
    return np.abs(r['t_hit'].numpy() - L) < 0.004
see = {}
for nm in names:
    uv, ok = proj(nm, X); H, W = imgs[nm].shape
    ins = ok & (uv[:, 0] > 40) & (uv[:, 0] < W - 40) & (uv[:, 1] > 40) & (uv[:, 1] < H - 40)
    vis = np.zeros(N, bool); vis[ins] = visible(nm, X[ins])
    # facing the camera, not grazing
    dirc = ps[nm]['C'] - X; dirc /= np.linalg.norm(dirc, axis=1)[:, None]
    cosang = np.abs((dirc * n).sum(1))
    see[nm] = vis & (cosang > 0.35)
    print(nm[:30], int(see[nm].sum()))
# tangent frames
up = np.array([0, 0, 1.0])
e1 = np.cross(n, up); bad = np.linalg.norm(e1, axis=1) < 0.2; e1[bad] = np.cross(n[bad], [1, 0, 0])
e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(n, e1)
g = (np.arange(2 * HALF) - HALF + 0.5) * STEP_MM / 1000
GX, GY = np.meshgrid(g, g)
win = cv2.createHanningWindow((2 * HALF, 2 * HALF), cv2.CV_32F)
def patch(nm, i):
    P = X[i] + GX[..., None] * e1[i] + GY[..., None] * e2[i]
    uv, ok = proj(nm, P.reshape(-1, 3))
    if not ok.all(): return None, None
    mx = uv[:, 0].reshape(GX.shape).astype(np.float32); my = uv[:, 1].reshape(GX.shape).astype(np.float32)
    p = cv2.remap(imgs[nm], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    # image px per surface mm (resolution of this frame here)
    du = np.hypot(mx[HALF, HALF + 1] - mx[HALF, HALF], my[HALF, HALF + 1] - my[HALF, HALF])
    return p, du
rows = []
for i in range(N):
    who = [nm for nm in names if see[nm][i]]
    if len(who) < 2: continue
    P = {}
    for nm in who:
        p, du = patch(nm, i)
        if p is not None and np.isfinite(p).all() and p.std() > 3.0: P[nm] = (p, du)
    ks = list(P)
    for j in range(len(ks)):
        for k in range(j + 1, len(ks)):
            pa, pb = P[ks[j]][0], P[ks[k]][0]
            pa = (pa - pa.mean()) / pa.std(); pb = (pb - pb.mean()) / pb.std()
            (dx, dy), resp = cv2.phaseCorrelate(pa.astype(np.float32), pb.astype(np.float32), win)
            # normalized cross-correlation after the shift, and before it
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            pbs = cv2.warpAffine(pb, M, pb.shape[::-1], borderMode=cv2.BORDER_REFLECT)
            c = HALF // 2
            ncc0 = float(np.corrcoef(pa[c:-c, c:-c].ravel(), pb[c:-c, c:-c].ravel())[0, 1])
            ncc1 = float(np.corrcoef(pa[c:-c, c:-c].ravel(), pbs[c:-c, c:-c].ravel())[0, 1])
            rows.append(dict(i=i, a=ks[j], b=ks[k], dx=dx, dy=dy, resp=resp, ncc0=ncc0, ncc1=ncc1,
                             pxmm_a=P[ks[j]][1], pxmm_b=P[ks[k]][1],
                             rng_a=float(np.linalg.norm(X[i] - ps[ks[j]]['C'])), rng_b=float(np.linalg.norm(X[i] - ps[ks[k]]['C']))))
json.dump([{k:(float(v) if not isinstance(v,(str,int)) else v) for k,v in r.items()} for r in rows], open('/home/claude/rstudy/pairs.json', 'w'))
print(len(rows), 'pairs')
