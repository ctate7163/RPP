"""Model refinement: the NASA model subdivided where the station triangulations say it is off, then displaced along
its normals to the pooled points (robust kernel mean; >= 2 stations).  usage: refine.py <out.npz> [held-out|-] [radius_mm]"""
import json, sys, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
OUT = sys.argv[1]; HOLD = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
RAD = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.015
PARTS = ['body', 'arm_base', 'antenna']
V0, F0, meta = rm.load(PARTS)
used = np.unique(F0); remap = -np.ones(len(V0), int); remap[used] = np.arange(len(used)); V, F = V0[used].copy(), remap[F0]
def signed(Yp, Vx, Fx):
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(Vx.astype(np.float32), Fx.astype(np.uint32))
    r = s.compute_closest_points(o3d.core.Tensor(Yp.astype(np.float32)))
    q, t = r['points'].numpy(), r['primitive_ids'].numpy()
    aa, bb, cc = Vx[Fx[t, 0]], Vx[Fx[t, 1]], Vx[Fx[t, 2]]; nn = np.cross(bb - aa, cc - aa); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-15
    return ((Yp - q) * nn).sum(1), np.linalg.norm(Yp - q, axis=1), t, nn
P = np.load('pool.npz', allow_pickle=True)
use = ~np.isin(P['part'], ['wheels', 'suspension', 'arm'])
Y, st = P['Y'][use], P['st'][use]
vf = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
Yv = [(np.array(v['rnav_mm']) - MECH_TO_NAV_MM) / 1000 for k, v in vf.items() if v.get('class') != 'stowed_arm']
Yv += [np.array(v) / 1000 for k, v in SURVEY_MECH_MM.items() if k != 'AFT2']
Y = np.vstack([Y, Yv]); src = np.r_[st, np.full(len(Yv), 'VF')]; w = np.r_[np.ones(len(st)), np.full(len(Yv), 4.0)]
sd, ud, tid, nn = signed(Y, V, F); ok = ud < 0.06; tr = ok & (src != HOLD)
off = tr & (np.abs(sd) > 0.002)
treeo = cKDTree(Y[off])
for it in range(6):                                     # adaptive midpoint subdivision near the off points
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e = np.max(np.c_[np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    cen = (a + b + c) / 3
    dmin, _ = treeo.query(cen)
    split = (e > 0.010) & (dmin < 0.03 + e / 2)
    if not split.any(): break
    mid = {}
    newV = [V]; nv = len(V)
    def m(i, j):
        global nv
        k = (min(i, j), max(i, j))
        if k not in mid:
            mid[k] = nv; newV.append(((V[i] + V[j]) / 2)[None]); nv += 1
        return mid[k]
    Fs = F[split]; out = [F[~split]]
    for f in Fs:
        i, j, k = f; ij, jk, ki = m(i, j), m(j, k), m(k, i)
        out.append(np.array([[i, ij, ki], [ij, j, jk], [ki, jk, k], [ij, jk, ki]]))
    V = np.vstack(newV); F = np.vstack(out)
    print('subdivision %d: %d faces split, %d faces, %d vertices' % (it + 1, split.sum(), len(F), len(V)))
# welded vertex normals
key = np.round(V * 1e5).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).ravel()
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; fn = np.cross(b - a, c - a)
vn = np.zeros((len(uk), 3))
for j in range(3): np.add.at(vn, inv[F[:, j]], fn)
vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-15
Vu = np.zeros((len(uk), 3)); Vu[inv] = V
sd, ud, tid, nn = signed(Y, V, F)
tree = cKDTree(Y[tr]); Ytr, sdt, nnt, wt, srct = Y[tr], sd[tr], nn[tr], w[tr], src[tr]
disp = np.zeros(len(uk))
near_any = tree.query(Vu, distance_upper_bound=RAD * 2)[0]
for vi in np.flatnonzero(np.isfinite(near_any)):
    idx = np.array(tree.query_ball_point(Vu[vi], RAD * 2))
    idx = idx[(nnt[idx] @ vn[vi]) > 0.6]
    if len(idx) < 3: continue
    d2 = np.sum((Ytr[idx] - Vu[vi]) ** 2, 1); k = np.exp(-0.5 * d2 / RAD ** 2) * wt[idx]
    s = sdt[idx]; med = np.median(s); k = k * (np.abs(s - med) < 0.006)
    if len(set(srct[idx][k > 0.1])) < 2 or k.sum() < 1.5: continue
    disp[vi] = (k * s).sum() / (k.sum() + 1.0)
disp = np.clip(disp, -0.05, 0.05)
V1 = V + disp[inv][:, None] * vn[inv]
np.savez(OUT, V=V1, F=F, V_sub=V, parts=np.array(PARTS))
print('vertices moved > 2 mm: %d, > 10 mm: %d' % ((np.abs(disp) > 0.002).sum(), (np.abs(disp) > 0.010).sum()))
for lab, mm in (('training points', tr), ('held-out ' + str(HOLD), ok & (src == HOLD))):
    if mm.sum() == 0: continue
    s0, _, _, _ = signed(Y[mm], V0[used], remap[F0]); s1, _, _, _ = signed(Y[mm], V1, F)
    print('  %-22s n=%5d  |d| median %.2f -> %.2f  p75 %.2f -> %.2f  p90 %.2f -> %.2f mm' % (lab, mm.sum(), 1000 * np.median(abs(s0)), 1000 * np.median(abs(s1)),
          1000 * np.percentile(abs(s0), 75), 1000 * np.percentile(abs(s1), 75), 1000 * np.percentile(abs(s0), 90), 1000 * np.percentile(abs(s1), 90)))
