"""The one-sheet terrain of a station rebuilt from its mesh.ply with the code in the tree (no frames, no texture):
python sheet.py <station dir> <out.npz>  - writes V (page frame), F and the record."""
import sys, json, time, numpy as np
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean')
import sheetio
from rpp.ibr import station_mesh as sm
d, out = sys.argv[1], sys.argv[2]
V, F, P, u, n, e, fill, st, rep = sheetio.load(d)
dd = V - P; hor = np.linalg.norm(dd - np.outer(dd @ u, u), axis=1)
kw = (hor <= sm.RADIUS_M + 0.5)[F].any(axis=1)
t0 = time.time()
Vt, Ft, rec = sm.top_sheet(V, F[kw], P, u, sm.RADIUS_M, sm.TARGET_TRIANGLES, fill=None if fill is None else fill[kw], ceiling=None)
rec['seconds'] = round(time.time() - t0, 1)
np.savez_compressed(out, V=sm.page_frame(Vt, P, e, u, n), F=Ft.astype(np.uint32), rec=json.dumps(rec))
print(json.dumps({k: v for k, v in rec.items() if k in ('deep_pits', 'floaters', 'pits_raised', 'triangles', 'seconds')}, default=str))
print('carve', {k: v for k, v in rec.get('seen_concave', {}).items() if k != 'rounds'})
