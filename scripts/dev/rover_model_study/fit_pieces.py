"""Per-piece rigid refinements of the NASA model (connected pieces of body / arm_base / antenna), fitted to the
pooled, placement-corrected station triangulations plus the chain-triangulated VFs and the survey targets.
usage: fit_pieces.py <out.json> [held-out station]"""
import json, sys, numpy as np, open3d as o3d, collections
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
OUT = sys.argv[1]; HOLD = sys.argv[2] if len(sys.argv) > 2 else None
FIT_PARTS = ['body', 'arm_base', 'antenna']
V0, F0, meta = rm.load(FIT_PARTS)
key = np.round(V0 * 1e4).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).ravel()
Fw = inv[F0]; n = int(inv.max()) + 1
_, lab = connected_components(coo_matrix((np.ones(3 * len(Fw)), (np.r_[Fw[:, 0], Fw[:, 1], Fw[:, 2]], np.r_[Fw[:, 1], Fw[:, 2], Fw[:, 0]])), shape=(n, n)), directed=False)
piece = lab[Fw[:, 0]]
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(V0.astype(np.float32), F0.astype(np.uint32))
a, b, c = V0[F0[:, 0]], V0[F0[:, 1]], V0[F0[:, 2]]; tn = np.cross(b - a, c - a); tn /= np.linalg.norm(tn, axis=1)[:, None] + 1e-15
P = np.load('pool.npz', allow_pickle=True)
use = ~np.isin(P['part'], ['wheels', 'suspension', 'arm'])
Y, st = P['Y'][use], P['st'][use]
w = np.ones(len(Y)); src = list(st)
vf = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
Yv = [(np.array(v['rnav_mm']) - MECH_TO_NAV_MM) / 1000 for k, v in vf.items() if v.get('class') != 'stowed_arm']
Yv += [np.array(v) / 1000 for k, v in SURVEY_MECH_MM.items() if k != 'AFT2']
Y = np.vstack([Y, Yv]); w = np.r_[w, np.full(len(Yv), 4.0)]; src += ['VF'] * len(Yv)
src = np.array(src)
train = src != HOLD
cl = sc.compute_closest_points(o3d.core.Tensor(Y.astype(np.float32)))
cp, tid = cl['points'].numpy(), cl['primitive_ids'].numpy()
d0 = np.linalg.norm(Y - cp, axis=1)
near = d0 < 0.045
pc = piece[tid]
def p2plane(Yp, Vp, Fp):
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(Vp.astype(np.float32), Fp.astype(np.uint32))
    r = s.compute_closest_points(o3d.core.Tensor(Yp.astype(np.float32)))
    q, t = r['points'].numpy(), r['primitive_ids'].numpy()
    aa, bb, cc = Vp[Fp[t, 0]], Vp[Fp[t, 1]], Vp[Fp[t, 2]]; nn = np.cross(bb - aa, cc - aa); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-15
    return q, nn, ((Yp - q) * nn).sum(1), np.linalg.norm(Yp - q, axis=1)
def fit_piece(fs, Yp, wp):
    Vp = V0.copy(); ctr = V0[np.unique(F0[fs])].mean(0)
    Rt, tt = np.eye(3), np.zeros(3)
    for it in range(12):
        Vc = (V0 - ctr) @ Rt.T + ctr + tt
        q, nn, r, ud = p2plane(Yp, Vc, F0[fs])
        hub = np.where(np.abs(r) < 0.004, 1.0, 0.004 / np.maximum(np.abs(r), 1e-9)) * wp
        hub[ud > 0.03] = 0
        # linearized point-to-plane: r - n.(w x (q-ctr) + dt) -> 0 ; solve for the small motion of the surface toward the points
        A = np.c_[np.cross(q - ctr - tt, nn), nn]; Wt = np.sqrt(hub) / 0.002          # residual sigma 2 mm
        # priors on the total motion: rotation 1 deg, translation 10 mm (keeps planar pieces from sliding or spinning)
        rv = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / 2
        Ap = np.diag(np.r_[np.full(3, 1 / np.radians(1.0)), np.full(3, 1 / 0.010)])
        bp = -Ap @ np.r_[rv, tt]
        x, *_ = np.linalg.lstsq(np.vstack([A * Wt[:, None], Ap]), np.r_[r * Wt, bp], rcond=None)
        wv, dt = x[:3], x[3:]
        th = np.linalg.norm(wv); K = np.array([[0, -wv[2], wv[1]], [wv[2], 0, -wv[0]], [-wv[1], wv[0], 0]])
        dR = np.eye(3) + K if th < 1e-12 else np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
        Rt = dR @ Rt; tt = dR @ tt + dt
        if np.linalg.norm(dt) < 1e-5 and th < 1e-5: break
    return ctr, Rt, tt
res = []
for pid in np.unique(pc[near]):
    m = near & (pc == pid)
    stations = set(src[m & train]) - {'VF'}
    if (m & train).sum() < 12 or len(stations | ({'VF'} if (m & train & (src == 'VF')).any() else set())) < 3: continue
    fs = np.flatnonzero(piece == pid)
    ext = V0[np.unique(F0[fs])]; size = float(np.linalg.norm(ext.max(0) - ext.min(0)))
    mt = m & train
    _, _, r0, _ = p2plane(Y[mt], V0, F0[fs])
    ctr, Rt, tt = fit_piece(fs, Y[mt], w[mt])
    Vc = (V0 - ctr) @ Rt.T + ctr + tt
    _, _, r1, _ = p2plane(Y[mt], Vc, F0[fs])
    out = dict(piece=int(pid), faces=int(len(fs)), size_m=round(size, 3), n=int(mt.sum()), stations=sorted(stations), vf=int((mt & (src == 'VF')).sum()),
               center=ctr.tolist(), R=Rt.tolist(), t=tt.tolist(), rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1)))),
               shift_mm=float(1000 * np.linalg.norm(tt)), med_before=float(1000 * np.median(np.abs(r0))), med_after=float(1000 * np.median(np.abs(r1))),
               bbox=[ext.min(0).round(3).tolist(), ext.max(0).round(3).tolist()])
    if HOLD:
        mh = m & (src == HOLD)
        if mh.sum() >= 3:
            _, _, h0, _ = p2plane(Y[mh], V0, F0[fs]); _, _, h1, _ = p2plane(Y[mh], Vc, F0[fs])
            out.update(hold_n=int(mh.sum()), hold_before=float(1000 * np.median(np.abs(h0))), hold_after=float(1000 * np.median(np.abs(h1))))
    res.append(out)
json.dump(res, open(OUT, 'w'), indent=0)
res.sort(key=lambda r: -(r['med_before'] - r['med_after']) * r['n'])
print('pieces fitted', len(res))
for r in res[:30]:
    h = (' | held-out %s n=%d %.1f -> %.1f' % (HOLD, r['hold_n'], r['hold_before'], r['hold_after'])) if 'hold_n' in r else ''
    print('piece %5d %5d faces %.2f m  n=%3d st=%d vf=%2d  rot %.2f deg shift %5.1f mm  |r| %.1f -> %.1f mm  box %s%s' % (
        r['piece'], r['faces'], r['size_m'], r['n'], len(r['stations']), r['vf'], r['rot_deg'], r['shift_mm'], r['med_before'], r['med_after'],
        [[round(1000 * x) for x in r['bbox'][0]], [round(1000 * x) for x in r['bbox'][1]]], h))
