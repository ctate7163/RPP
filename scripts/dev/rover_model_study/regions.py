"""Regions where the NASA model is off at every station: 3 cm cells, per-station medians, common value; connected
cells with |common| > 6 mm seen at >= 3 stations, grouped."""
import json, numpy as np, collections, sys
from scipy import ndimage
P = np.load('pool.npz', allow_pickle=True)
Y, st, sd, part, tid = P['Y'], P['st'], P['sd'] / 1000, P['part'], P['tid']
use = ~np.isin(part, ['wheels', 'suspension'])
CS = 0.03
cell = np.floor(Y / CS).astype(int)
G = collections.defaultdict(lambda: collections.defaultdict(list))
for k, s, d, u, pa in zip(map(tuple, cell), st, sd, use, part):
    if u: G[k][s].append((d, pa))
lo = cell.min(0); shape = cell.max(0) - lo + 1
grid = np.zeros(shape); cnt = np.zeros(shape, int); spr = np.zeros(shape)
parts_of = {}
for k, v in G.items():
    meds = [np.median([x[0] for x in xs]) for xs in v.values() if len(xs) >= 1]
    if len(v) >= 3:
        i = tuple(np.array(k) - lo); grid[i] = np.median(meds); cnt[i] = len(v); spr[i] = np.median(np.abs(np.array(meds) - np.median(meds)))
        parts_of[i] = collections.Counter(x[1] for xs in v.values() for x in xs).most_common(1)[0][0]
mask = (cnt >= 3) & (np.abs(grid) > 0.006) & (spr < 0.5 * np.abs(grid))
lab, nl = ndimage.label(mask, structure=np.ones((3, 3, 3)))
regs = []
for r in range(1, nl + 1):
    ii = np.argwhere(lab == r)
    if len(ii) < 2: continue
    vals = grid[tuple(ii.T)]
    bb0 = (ii.min(0) + lo) * CS; bb1 = (ii.max(0) + lo + 1) * CS
    regs.append(dict(cells=len(ii), mean_mm=float(1000 * vals.mean()), max_mm=float(1000 * vals[np.argmax(np.abs(vals))]),
                     stations=float(cnt[tuple(ii.T)].mean()), box_mm=[(1000 * bb0).round().tolist(), (1000 * bb1).round().tolist()],
                     part=collections.Counter(parts_of[tuple(i)] for i in ii).most_common(1)[0][0]))
regs.sort(key=lambda r: -r['cells'] * abs(r['mean_mm']))
json.dump(regs, open('regions.json', 'w'), indent=1)
print('cells seen at >=3 stations: %d; off by > 6 mm consistently: %d (%.0f%%)' % ((cnt >= 3).sum(), mask.sum(), 100 * mask.sum() / max((cnt >= 3).sum(), 1)))
for r in regs[:20]:
    print('%3d cells  %-9s mean %+5.1f mm (max %+5.1f)  st %.1f  RMECH box x %5d..%5d  y %5d..%5d  z %5d..%5d' % (r['cells'], r['part'], r['mean_mm'], r['max_mm'], r['stations'],
          r['box_mm'][0][0], r['box_mm'][1][0], r['box_mm'][0][1], r['box_mm'][1][1], r['box_mm'][0][2], r['box_mm'][1][2]))
np.savez('grid.npz', grid=grid, cnt=cnt, spr=spr, lo=lo, CS=CS, mask=mask)
