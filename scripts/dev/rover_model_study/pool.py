"""Pool the placement-corrected triangulated rover points of the stations (RMECH) and look for errors of the model
that repeat at every station: signed distance to the model per 6 cm cell, station by station."""
import json, sys, numpy as np, open3d as o3d, collections
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
from rpp.ibr.rover_deck import MECH_IN_RNAV_M
ST = ['Sol0052', 'Sol0474', 'Sol0960', 'Sol1308', 'Sol1411']
PARTS = ['body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna']
V0, F0, meta = rm.load(PARTS)
raw = rm._cache['raw']; Pf = raw[2][np.isin(raw[2], [raw[3]['parts'].index(p) for p in PARTS])]; pn = raw[3]['parts']
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(V0.astype(np.float32), F0.astype(np.uint32))
a, b, c = V0[F0[:, 0]], V0[F0[:, 1]], V0[F0[:, 2]]; tn = np.cross(b - a, c - a); tn /= np.linalg.norm(tn, axis=1)[:, None] + 1e-15
rows = []
for s in ST:
    pl = json.load(open(f'f3_{s}_placement.json')); R, t = np.array(pl['R']), np.array(pl['t'])
    for p in json.load(open(f'f3big_{s}.json'))['pts']:
        if max(p['res_px'].values()) > 1.5: continue
        Yn = (np.array(p['Y_mech']) + MECH_IN_RNAV_M) * 1000
        Y = (R @ Yn + t) / 1000 - MECH_IN_RNAV_M
        rows.append((s, Y, np.array(p['n_mech']), np.mean(p['ranges']), len(p['frames'])))
Y = np.array([r[1] for r in rows]); st = np.array([r[0] for r in rows])
cl = sc.compute_closest_points(o3d.core.Tensor(Y.astype(np.float32)))
cp = cl['points'].numpy(); tid = cl['primitive_ids'].numpy()
sd = ((Y - cp) * tn[tid]).sum(1) * 1000          # signed, + = outside along the model normal
ud = np.linalg.norm(Y - cp, axis=1) * 1000
part = np.array([pn[Pf[t]] for t in tid])
np.savez('pool.npz', Y=Y, st=st, sd=sd, ud=ud, part=part, tid=tid, cp=cp)
print('points', len(Y))
cell = np.floor(Y / 0.06).astype(int); key = [tuple(k) for k in cell]
G = collections.defaultdict(lambda: collections.defaultdict(list))
for k, s, d, pa in zip(key, st, sd, part):
    if pa in ('wheels', 'suspension', 'arm'): continue
    G[k][s].append(d)
# cells seen at >= 3 stations: per-station median
rep = []
for k, v in G.items():
    if len(v) >= 3:
        meds = {s: float(np.median(x)) for s, x in v.items()}
        rep.append((k, meds))
print('body cells seen at >=3 stations:', len(rep))
A = np.array([[m.get(s, np.nan) for s in ST] for _, m in rep])
cm = np.nanmedian(A, 1)
# consistency: fraction of a cell's spread explained by the common value
spread = np.nanmedian(np.abs(A - cm[:, None]), 1)
print('cells with |common offset| > 4 mm:', int((np.abs(cm) > 4).sum()), ' median station spread about it %.2f mm' % np.median(spread))
big = np.argsort(-np.abs(cm))[:25]
for i in big:
    k, m = rep[i]
    print('  cell RMECH ~(%5.0f %5.0f %5.0f) mm  common %+6.1f mm  per station %s' % (60 * (k[0] + .5) * 1, 60 * (k[1] + .5), 60 * (k[2] + .5), cm[i],
          ' '.join('%s:%+.1f' % (s[3:], m[s]) for s in ST if s in m)))
# correlation between stations of the per-cell values
from itertools import combinations
cc = []
for i, j in combinations(range(len(ST)), 2):
    ok = np.isfinite(A[:, i]) & np.isfinite(A[:, j])
    if ok.sum() > 10: cc.append(np.corrcoef(A[ok, i], A[ok, j])[0, 1])
print('station-to-station correlation of the per-cell offsets: median %.2f (range %.2f..%.2f)' % (np.median(cc), min(cc), max(cc)))
