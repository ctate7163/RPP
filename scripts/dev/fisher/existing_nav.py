import numpy as np, pandas as pd, pickle
from scipy.optimize import least_squares
from fisher import Problem, NAV, rotv, T0
from geom import FID, DECK_CENTER, mounts, cam_pose
from camproj import project
RIGID = ['AFT1', 'RPFA1', 'RPFA2', 'TDF1', 'TDF2', 'TDF3', 'TDF4']
MO = mounts()
det = pd.read_csv('/mnt/user-data/uploads/camera_analysis/pf3/tests/T6_lsq/deck_detections.csv')
pairs = pd.read_csv('/mnt/user-data/uploads/camera_analysis/pf3/tests/T6_lsq/deck_pairs.csv')
det = det[det.target.isin(RIGID)]
g = {k: v for k, v in det.groupby('image')}

def look_at(C, Xt):
    z = Xt - C; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.array([x, y, z])

def resect(dL, dR):
    XL = np.array([FID[t] for t in dL.target]); XR = np.array([FID[t] for t in dR.target])
    uvL = dL[['x_full', 'y_full']].values; uvR = dR[['x_full', 'y_full']].values
    Rn, tn = MO['NR']
    C0 = np.array([0.75, 0.55, -1.78]); R0 = look_at(C0, np.vstack([XL, XR]).mean(0))
    def res(q):
        R = rotv(q[None, :3])[0] @ R0; C = C0 + q[3:]
        out = [project(NAV['NL'][0], NAV['NL'][1], (XL - C) @ R.T) - uvL]
        RR = Rn @ R; CR = C + R.T @ tn
        out.append(project(NAV['NR'][0], NAV['NR'][1], (XR - CR) @ RR.T) - uvR)
        return np.concatenate(out).ravel()
    best = None
    for rz in (0, 0.3, -0.3, np.pi):
        r = least_squares(res, np.r_[0, 0, rz, 0, 0, 0], loss='soft_l1', f_scale=2)
        if best is None or r.cost < best.cost: best = r
    q = best.x; R = rotv(q[None, :3])[0] @ R0; C = C0 + q[3:]
    rms = np.sqrt(np.mean(best.fun ** 2))
    return R, C, rms

def build(min_targets=3, max_rms=1.0, limit=None):
    P = Problem(); P.fid = FID; P.Rrig0 = MO['NR'][0]
    P.setup(DECK_CENTER, MO['NR'][1], MO, {})
    kept = []
    for _, r in pairs.iterrows():
        if r.stem_L not in g or r.stem_R not in g: continue
        dL, dR = g[r.stem_L], g[r.stem_R]
        if len(dL) < min_targets or len(dR) < min_targets: continue
        R, C, rms = resect(dL, dR)
        if rms > max_rms: continue
        T = 0.5 * (r.T_L + r.T_R)
        f = P.add_frame(R, C, T, r.sol)
        for t in dL.target: P.add_obs('NL', f, target=t, sigma=0.3)
        for t in dR.target: P.add_obs('NR', f, target=t, sigma=0.3)
        kept.append((r.pair, r.sol, T, rms, len(dL), len(dR), (dL.x_full.mean(), dL.y_full.mean())))
        if limit and len(kept) >= limit: break
    P.declare()
    return P, kept

if __name__ == '__main__':
    import time; t = time.time()
    P, kept = build()
    print(len(kept), 'pairs', len(P.obs), 'obs', P.ng, 'globals', time.time() - t)
    pickle.dump((P, kept), open('existing_nav.pkl', 'wb'))
    k = pd.DataFrame(kept, columns=['pair', 'sol', 'T', 'rms', 'nL', 'nR', 'uvL'])
    print(k[['T', 'rms', 'nL', 'nR']].describe())
