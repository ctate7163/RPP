"""How far apart the frames that fused each point stood (fused.ply.vis): a point fused only from frames taken from one
place (the same camera at the same rover pose on two sols) is not triangulated - its depth is whatever the stereo of
those identical views made up (sky, arm).  python baseline.py <station dir> <dense dir>"""
import sys, os, json, numpy as np, pycolmap
sd, dd = sys.argv[1], sys.argv[2]
st = json.load(open(sd + '/station.json'))
P = np.array(st['pivot_block_m']); u, n, e = (np.array(st[k]) for k in ('up_block', 'north_block', 'east_block'))
rec = pycolmap.Reconstruction(dd + '/sparse'); ids = sorted(rec.images)
Cc = np.array([rec.images[i].projection_center() for i in ids])
z = np.load('/tmp/f3d/cloud_' + os.path.basename(dd.rstrip('/')) + '.npz'); X, cnt, start = z['X'], z['cnt'], z['start']
raw = np.fromfile(dd + '/fused.ply.vis', np.uint32)[2:]
v = X - P; hor = np.linalg.norm(v - np.outer(v @ u, u), axis=1); sel = np.flatnonzero(hor < 20.0)
c, s = cnt[sel].astype(np.int64), start[sel]
flat = np.repeat(s, c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))
img = raw[flat].astype(np.int64)
off = np.r_[0, np.cumsum(c)[:-1]]
lo = np.stack([np.minimum.reduceat(Cc[img, k], off) for k in range(3)], 1)
hi = np.stack([np.maximum.reduceat(Cc[img, k], off) for k in range(3)], 1)
base = np.linalg.norm(hi - lo, axis=1)
rng = np.linalg.norm(X[sel] - Cc[img[off]], axis=1)
ang = np.degrees(base / np.maximum(rng, 1e-6))
np.savez('/tmp/f3d/base_' + os.path.basename(sd) + '.npz', sel=sel, base=base, ang=ang)
xe, xn, xh = v[sel] @ e, v[sel] @ n, v[sel] @ u
print('points within 20 m', len(sel))
for t in (0.01, 0.05, 0.1):
    print(f'  fused from frames all within {t} m of each other: {(base < t).sum()} ({100 * (base < t).mean():.2f} %)')
post = np.hypot(xe + 3.64, xn - 2.17) < 0.4
print('  the post: baselines', np.round(np.sort(base[post]), 3))
np.save('/tmp/f3d/base_sel_xyz.npy', np.c_[xe, xn, xh])
