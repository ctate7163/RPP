import numpy as np
from geom import head_pose, FID
from fisher import NAV, ZC
from camproj import project
RIG = ['AFT1', 'RPFA1', 'RPFA2', 'TDF1', 'TDF2', 'TDF3', 'TDF4']
ALLT = RIG + ['LDIFF', 'RDIFF']
def zparams():
    return [ZC['f'], ZC['f'], ZC['cx'], ZC['cy'], ZC['k1'], ZC['k2']]
def in_frame(eye, R, C, X, margin=30):
    Xc = (X - C) @ R.T; ok = Xc[:, 2] > 0.1
    uv = np.full((len(X), 2), np.nan)
    if eye in ('NL', 'NR'):
        W, H = 5120, 3840; uv[ok] = project(NAV[eye][0], NAV[eye][1], Xc[ok])
    elif eye in ('ZL', 'ZR'):
        W, H = ZC['W'], ZC['H']; uv[ok] = project('FULL_OPENCV', zparams(), Xc[ok])
    ins = ok & (uv[:, 0] > margin) & (uv[:, 0] < W - margin) & (uv[:, 1] > margin) & (uv[:, 1] < H - margin)
    return ins, uv
def z_pointings(k=6, min_sep_deg=4):
    X = np.array([FID[t] for t in RIG]); cand = []
    for hd in np.arange(120, 360, 1.0):
        for dp in np.arange(5, 85, 1.0):
            n = 0
            for e in ('ZL', 'ZR'):
                R, C = head_pose(e, np.radians(hd), np.radians(dp)); ins, _ = in_frame(e, R, C, X); n += ins.sum()
            if n: cand.append((n, hd, dp))
    cand.sort(reverse=True); out = []
    for n, hd, dp in cand:
        if all(np.hypot(hd - h2, dp - d2) >= min_sep_deg for _, h2, d2 in out):
            out.append((n, hd, dp))
        if len(out) >= k: break
    return out
if __name__ == '__main__':
    zp = z_pointings(8)
    X = np.array([FID[t] for t in RIG])
    for n, hd, dp in zp:
        s = []
        for e in ('ZL', 'ZR'):
            R, C = head_pose(e, np.radians(hd), np.radians(dp)); ins, _ = in_frame(e, R, C, X); s.append(','.join(np.array(RIG)[ins]))
        print(n, hd, dp, ' | '.join(s))
