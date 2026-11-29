import json, sys, numpy as np
D = json.load(open(sys.argv[1])); P = D['pts']
r = np.array([max(p['res_px'].values()) for p in P]); nf = np.array([len(p['frames']) for p in P])
an = np.array([p['along_n_mm'] for p in P]); off = np.array([p['off_mm'] for p in P])
print(D['station'], 'points', len(P), 'frames per point median', np.median(nf))
allr = np.concatenate([list(p['res_px'].values()) for p in P if len(p['frames']) >= 3])
print('reprojection residual (native px) for >=3-frame points: median %.2f p90 %.2f' % (np.median(allr), np.percentile(allr, 90)))
g = r < 1.5
print('kept (max resid < 1.5 px):', g.sum())
print('triangulated point minus model, along the normal (mm): median %.2f  |.| median %.2f p75 %.2f p90 %.2f' % (np.median(an[g]), np.median(abs(an[g])), np.percentile(abs(an[g]), 75), np.percentile(abs(an[g]), 90)))
Y = np.array([p['Y_mech'] for p in P])[g]; X = np.array([p['X_mech'] for p in P])[g]
d = (Y - X) * 1000
print('mean offset (mm) x %.2f y %.2f z %.2f' % tuple(d.mean(0)), ' median', np.round(np.median(d, 0), 2))
import collections
by = collections.defaultdict(list)
for p, gg in zip(P, g):
    if gg: by[p['part']].append(p['along_n_mm'])
for k, v in by.items(): print('  ', k, len(v), 'median %.2f |.| median %.2f' % (np.median(v), np.median(np.abs(v))))
