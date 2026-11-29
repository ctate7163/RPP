"""A smooth displacement of the NASA model along its normals, fitted to the pooled station triangulations (and the
VFs / survey targets), checked on a held-out station.  usage: displace.py <out.npz> [held-out] [radius_mm] [w0]"""
import json, sys, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
OUT = sys.argv[1]; HOLD = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
RAD = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.025
W0 = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
PARTS = ['body', 'arm_base', 'antenna']
V0, F0, meta = rm.load(PARTS)
used = np.unique(F0)
key = np.round(V0 * 1e4).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).ravel()
a, b, c = V0[F0[:, 0]], V0[F0[:, 1]], V0[F0[:, 2]]; fn = np.cross(b - a, c - a)
vn = np.zeros((len(uk), 3)); 
for j in range(3): np.add.at(vn, inv[F0[:, j]], fn)
vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-15
fnu = fn / (np.linalg.norm(fn, axis=1)[:, None] + 1e-15)
Vu = np.zeros((len(uk), 3)); Vu[inv] = V0
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(V0.astype(np.float32), F0.astype(np.uint32))
P = np.load('pool.npz', allow_pickle=True)
use = ~np.isin(P['part'], ['wheels', 'suspension', 'arm'])
Y, st = P['Y'][use], P['st'][use]
vf = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
Yv = [(np.array(v['rnav_mm']) - MECH_TO_NAV_MM) / 1000 for k, v in vf.items() if v.get('class') != 'stowed_arm']
Yv += [np.array(v) / 1000 for k, v in SURVEY_MECH_MM.items() if k != 'AFT2']
Y = np.vstack([Y, Yv]); src = np.r_[st, np.full(len(Yv), 'VF')]; w = np.r_[np.ones(len(st)), np.full(len(Yv), 4.0)]
def signed(Yp, Vx):
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(Vx.astype(np.float32), F0.astype(np.uint32))
    r = s.compute_closest_points(o3d.core.Tensor(Yp.astype(np.float32)))
    q, t = r['points'].numpy(), r['primitive_ids'].numpy()
    aa, bb, cc = Vx[F0[t, 0]], Vx[F0[t, 1]], Vx[F0[t, 2]]; nn = np.cross(bb - aa, cc - aa); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-15
    return ((Yp - q) * nn).sum(1), np.linalg.norm(Yp - q, axis=1), t, nn
sd, ud, tid, nn = signed(Y, V0)
ok = ud < 0.06
tr = ok & (src != HOLD)
# per welded vertex: kernel-weighted mean of the signed offsets of the points near it whose normal agrees
tree = cKDTree(Y[tr]); Ytr, sdt, nnt, wt, srct = Y[tr], sd[tr], nn[tr], w[tr], src[tr]
disp = np.zeros(len(uk)); supp = np.zeros(len(uk)); nst = np.zeros(len(uk), int)
cand = np.unique(inv[used])
for vi in cand:
    idx = tree.query_ball_point(Vu[vi], RAD * 1.6)
    if not idx: continue
    idx = np.array(idx)
    agree = (nnt[idx] @ vn[vi]) > 0.7
    idx = idx[agree]
    if len(idx) < 3: continue
    d2 = np.sum((Ytr[idx] - Vu[vi]) ** 2, 1); k = np.exp(-0.5 * d2 / RAD ** 2) * wt[idx]
    s = sdt[idx]; med = np.median(s); k = k * (np.abs(s - med) < 0.008)       # robust: drop points 8 mm off the local median
    ns = len(set(srct[idx][k > 0.05]))
    if ns < 2: continue
    disp[vi] = (k * s).sum() / (k.sum() + W0); supp[vi] = k.sum(); nst[vi] = ns
disp = np.clip(disp, -0.05, 0.05)
V1 = V0 + (disp * 1.0)[inv][:, None] * vn[inv]
np.savez(OUT, V=V1, F=F0, disp=disp[inv], parts=np.array(PARTS))
print('vertices moved > 1 mm: %d of %d (> 5 mm: %d, > 15 mm: %d)' % ((np.abs(disp) > 0.001).sum(), len(cand), (np.abs(disp) > 0.005).sum(), (np.abs(disp) > 0.015).sum()))
for lab, m in (('training points', tr), ('held-out ' + str(HOLD), ok & (src == HOLD))):
    if m.sum() == 0: continue
    s0, _, _, _ = signed(Y[m], V0); s1, _, _, _ = signed(Y[m], V1)
    print('  %-22s n=%5d  |d| median %.2f -> %.2f  p75 %.2f -> %.2f  p90 %.2f -> %.2f mm' % (lab, m.sum(), 1000 * np.median(abs(s0)), 1000 * np.median(abs(s1)),
          1000 * np.percentile(abs(s0), 75), 1000 * np.percentile(abs(s1), 75), 1000 * np.percentile(abs(s0), 90), 1000 * np.percentile(abs(s1), 90)))
