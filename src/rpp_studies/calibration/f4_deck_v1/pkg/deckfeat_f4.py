"""Deck features: tie points that recur at >= MIN_ST stations within R_MM in RNAV (mutual nearest neighbours),
one per station, compact; then thinned to one per CELL_M cell (the most stations, the tightest)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import pickle, sys, json, os, numpy as np
SUF = os.environ.get('A1_SUFFIX', '')
from scipy.spatial import cKDTree
R_MM = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
MIN_ST = int(sys.argv[2]) if len(sys.argv) > 2 else 4
CELL_M = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
D = pickle.load(open(_EC.W(f'deckpts{SUF}.pkl'), 'rb'))
# f4 (19 Dec 2026): a station with no usable deck point (S052D2824 on the pf3 seed) is left out; cKDTree needs (n, 3)
pts = {t: [p for p in D[t] if p['n'] >= 2 and p['err'] < 1.0] for t in sorted(D)}
tags = [t for t in sorted(D) if pts[t]]
print('deckfeat: stations without usable deck points, left out:', [t for t in sorted(D) if not pts[t]], flush=True)
X = {t: np.array([p['X'] for p in pts[t]], float).reshape(-1, 3) for t in tags}
T = {t: cKDTree(X[t]) for t in tags}
r = R_MM * 1e-3
# mutual nearest-neighbour links between every pair of stations
import collections
adj = collections.defaultdict(set)
for i, a in enumerate(tags):
    for b in tags[i + 1:]:
        d, j = T[b].query(X[a], distance_upper_bound=r)
        d2, k = T[a].query(X[b], distance_upper_bound=r)
        for ia in np.where(np.isfinite(d))[0]:
            jb = j[ia]
            if k[jb] == ia:
                adj[(a, ia)].add((b, jb)); adj[(b, jb)].add((a, ia))
# connected components
seen, comps = set(), []
for n in adj:
    if n in seen: continue
    stack, comp = [n], []
    seen.add(n)
    while stack:
        u = stack.pop(); comp.append(u)
        for v in adj[u]:
            if v not in seen: seen.add(v); stack.append(v)
    comps.append(comp)
feats = []
for comp in comps:
    sts = [u[0] for u in comp]
    if len(set(sts)) != len(sts) or len(sts) < MIN_ST:      # one point per station, enough stations
        continue
    P = np.array([X[t][i] for t, i in comp])
    m = P.mean(0); spread = float(np.sqrt(((P - m) ** 2).sum(1).mean()) * 1e3)
    if spread > R_MM:
        continue
    feats.append(dict(X=m, spread_mm=spread, members=[(t, pts[t][i]['pid']) for t, i in comp], n_st=len(sts),
                      n_obs=sum(pts[t][i]['n'] for t, i in comp)))
if CELL_M > 0:
    best = {}
    for f in feats:
        c = tuple(np.floor(f['X'] / CELL_M).astype(int))
        k = (f['n_st'], -f['spread_mm'])
        if c not in best or k > best[c][0]: best[c] = (k, f)
    feats = [v[1] for v in best.values()]
print(f"r {R_MM} mm, >= {MIN_ST} stations, cell {CELL_M}: {len(feats)} features; by stations:",
      dict(sorted(collections.Counter(f['n_st'] for f in feats).items())),
      'median spread %.2f mm' % np.median([f['spread_mm'] for f in feats]) if feats else '')
if feats:
    A = np.array([f['X'] for f in feats]) * 1e3
    print('extent x %.0f..%.0f  y %.0f..%.0f  z %.0f..%.0f mm' % (A[:, 0].min(), A[:, 0].max(), A[:, 1].min(), A[:, 1].max(), A[:, 2].min(), A[:, 2].max()))
pickle.dump(feats, open(_EC.W(f'deckfeat{SUF}.pkl'), 'wb'))
