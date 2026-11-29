"""Trusted rover points (surveyed targets, VFs; RNAV, from the deck-joint chain) against the NASA model (RMECH)."""
import sys, json, numpy as np, open3d as o3d
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM
V, F, meta = rm.load()
d = np.load(rm.FILE); P0 = d['part']
# part per face after load (load() drops removed faces; recompute via cache)
V0, F0, Pf, meta0 = rm._cache['raw']
parts = meta0['parts']
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(V0.astype(np.float32), F0.astype(np.uint32))
vf = json.load(open('/mnt/user-data/uploads/camera_analysis/vf_z965_20261124/vf_points_20261124.json'))['points']
rows = []
for k, v in vf.items():
    X = (np.array(v['rnav_mm']) - MECH_TO_NAV_MM) / 1000
    rows.append(dict(name=k, X=X, cls=v.get('class', 'old'), n=v.get('normal_rnav'), sd=v.get('station_jackknife_sd_mm')))
for k, v in SURVEY_MECH_MM.items():
    rows.append(dict(name=k, X=np.array(v) / 1000, cls='survey', n=None, sd=None))
Q = np.array([r['X'] for r in rows], np.float32)
res = sc.compute_closest_points(o3d.core.Tensor(Q))
cp = res['points'].numpy(); tid = res['primitive_ids'].numpy()
a, b, c = V0[F0[tid, 0]], V0[F0[tid, 1]], V0[F0[tid, 2]]
tn = np.cross(b - a, c - a); tn /= np.linalg.norm(tn, axis=1)[:, None]
out = []
for r, p, t, nn in zip(rows, cp, tid, tn):
    dv = r['X'] - p; dist = float(np.linalg.norm(dv)) * 1000
    s = float(np.sign(dv @ nn)) if dist > 1e-6 else 0
    agree = None
    if r['n'] is not None:  # VF normal (RNAV axes = RMECH axes)
        agree = float(abs(np.dot(np.array(r['n']) / np.linalg.norm(r['n']), nn)))
    out.append(dict(name=r['name'], cls=r['cls'], part=parts[Pf[t]], d_mm=round(dist, 2), side=s,
                    normal_cos=agree, X_mech_mm=[round(1000 * x, 1) for x in r['X']],
                    offset_mm=[round(1000 * x, 2) for x in dv]))
json.dump(out, open('/home/claude/rstudy/model/pts_vs_model.json', 'w'), indent=0)
import collections
for cls in ['survey', 'old', 'rigid', 'stowed_arm']:
    ds = np.array([o['d_mm'] for o in out if o['cls'] == cls])
    print(f"{cls:10s} n={len(ds):3d}  median {np.median(ds):5.2f}  p75 {np.percentile(ds,75):5.2f}  p90 {np.percentile(ds,90):5.2f}  max {ds.max():6.2f} mm")
by = collections.defaultdict(list)
for o in out: by[o['part']].append(o['d_mm'])
for p, ds in by.items(): print(p, len(ds), 'median %.2f p90 %.2f' % (np.median(ds), np.percentile(ds, 90)))
for o in out:
    if o['cls'] == 'survey': print(o['name'], o['part'], o['d_mm'], o['offset_mm'])
