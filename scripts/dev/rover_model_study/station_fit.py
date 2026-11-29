"""Per station: rigid correction of the rover placement from the VF/survey triangulations (traceable to the survey
through the deck-joint chain); then the random surface points against the model before/after it."""
import json, sys, numpy as np, open3d as o3d
sys.path.insert(0, '/home/claude/rpp/src')
from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
from rpp.ibr import rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
vf = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
def kabsch(A, B, w=None):
    w = np.ones(len(A)) if w is None else w
    ca, cb = (A * w[:, None]).sum(0) / w.sum(), (B * w[:, None]).sum(0) / w.sum()
    H = ((A - ca) * w[:, None]).T @ (B - cb); U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca
def fit(vfjson):
    D = json.load(open(vfjson)); A, B, nm = [], [], []
    for p in D['pts']:
        if max(p['res_px'].values()) > 2.5: continue
        k = p['name']; ref = np.array(vf[k]['rnav_mm']) if k in vf else np.array(SURVEY_MECH_MM[k]) + MECH_TO_NAV_MM
        A.append(np.array(p['Y_rnav']) * 1000); B.append(ref); nm.append(k)
    A, B = np.array(A), np.array(B); keep = np.ones(len(A), bool)
    for it in range(4):
        R, t = kabsch(A[keep], B[keep]); r = np.linalg.norm(A @ R.T + t - B, axis=1)
        thr = max(3 * np.median(r[keep]), 3.0); keep = r < thr
    r0 = np.linalg.norm(A - B, axis=1)
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return dict(R=R, t=t, n=int(keep.sum()), of=len(A), before_med=float(np.median(r0[keep])), after_med=float(np.median(r[keep])),
                rot_deg=float(ang), shift_mm=float(np.linalg.norm(t + (R - np.eye(3)) @ B[keep].mean(0))))
if __name__ == '__main__':
    vfj, ptsj = sys.argv[1], sys.argv[2]
    f = fit(vfj)
    print('placement correction from %d of %d VF/survey points: rot %.3f deg, shift at the deck %.2f mm; |d| median %.2f -> %.2f mm'
          % (f['n'], f['of'], f['rot_deg'], f['shift_mm'], f['before_med'], f['after_med']))
    V0, F0, meta = rm.load(['body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna'])
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(V0.astype(np.float32), F0.astype(np.uint32))
    P = json.load(open(ptsj))['pts']
    P = [p for p in P if max(p['res_px'].values()) < 1.5]
    Ym = np.array([p['Y_mech'] for p in P]); Yn = (Ym + MECH_IN_RNAV_M) * 1000
    Yc = (Yn @ f['R'].T + f['t']) / 1000 - MECH_IN_RNAV_M
    out = {}
    for lab, Y in (('as placed', Ym), ('placement corrected', Yc)):
        d = sc.compute_distance(o3d.core.Tensor(Y.astype(np.float32))).numpy() * 1000
        out[lab] = d
        parts = np.array([p['part'] for p in P])
        rig = np.isin(parts, ['body', 'arm_base', 'antenna'])
        print('  %-20s all |d| median %.2f p90 %.2f | body median %.2f p90 %.2f | arm %.2f | wheels %.2f | suspension %.2f mm' % (
            lab, np.median(d), np.percentile(d, 90), np.median(d[rig]), np.percentile(d[rig], 90),
            np.median(d[parts == 'arm']) if (parts == 'arm').any() else np.nan,
            np.median(d[parts == 'wheels']) if (parts == 'wheels').any() else np.nan,
            np.median(d[parts == 'suspension']) if (parts == 'suspension').any() else np.nan))
    np.save(ptsj.replace('.json', '_corr.npy'), np.c_[Yc, out['placement corrected']])
    json.dump(dict(R=f['R'].tolist(), t=f['t'].tolist(), **{k: v for k, v in f.items() if k not in ('R', 't')}), open(ptsj.replace('.json', '_placement.json'), 'w'), indent=1)
