"""The fused cloud's points at a place of a station: their height over the local ground, how many frames fused each
(fused.ply.vis), which frames.  python cloud_at.py <station dir> <dense dir> east north [radius]"""
import sys, json, numpy as np, open3d as o3d, os, collections
sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean')
d, dd = sys.argv[1], sys.argv[2]; E0, N0 = float(sys.argv[3]), float(sys.argv[4]); rad = float(sys.argv[5]) if len(sys.argv) > 5 else 0.4
st = json.load(open(d + '/station.json'))
P = np.array(st['pivot_block_m']); u, n, e = (np.array(st[k]) for k in ('up_block', 'north_block', 'east_block'))
cache = '/tmp/f3d/cloud_' + os.path.basename(dd.rstrip('/')) + '.npz'
if not os.path.exists(cache):
    pc = o3d.io.read_point_cloud(dd + '/fused.ply'); X = np.asarray(pc.points)
    raw = np.fromfile(dd + '/fused.ply.vis', np.uint32)
    npts = int(raw[0]) | (int(raw[1]) << 32); a = raw[2:]
    cnt = np.empty(npts, np.int32); start = np.empty(npts, np.int64); p = 0
    for i in range(npts):
        c = a[p]; cnt[i] = c; start[i] = p + 1; p += 1 + c
    np.savez(cache, X=X, cnt=cnt, start=start); del raw
z = np.load(cache); X, cnt, start = z['X'], z['cnt'], z['start']
v = X - P; xe, xn, xh = v @ e, v @ n, v @ u
r = np.hypot(xe - E0, xn - N0)
gr = np.percentile(xh[r < 2.0], 20)
m = r < rad; hi = xh[m] - gr
print(f'points within {rad} m: {m.sum()}; ground {gr:.2f}; over 0.25 m up: {(hi > 0.25).sum()}, over 1 m: {(hi > 1).sum()}')
for lo_, hi_ in ((-9, 0.25), (0.25, 1.0), (1.0, 9)):
    s = (hi >= lo_) & (hi < hi_)
    if s.any(): print(f'  height {lo_}..{hi_} m: {s.sum()} points, frames fused per point median {np.median(cnt[m][s]):.0f}, p10 {np.percentile(cnt[m][s],10):.0f}')
raw = np.fromfile(dd + '/fused.ply.vis', np.uint32)[2:] if (hi > 0.25).any() else None
if raw is not None:
    ids = collections.Counter()
    for i in np.flatnonzero(m)[hi > 0.25]:
        ids.update(raw[start[i]:start[i] + cnt[i]].tolist())
    print('  frames (image ids) behind the raised points:', ids.most_common(8))
