"""The shell's geometry built again with the code in the tree (and overrides), and the model's holes and curtains
from the viewer's eyes and drive spots.  python shell_test.py <station dir> <prefix> [NAME=value ...] (shell constants)"""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean')
from pathlib import Path
from rpp.ibr import shell as sh, model_check as mc
import cover
d, name = Path(sys.argv[1]), sys.argv[2]
kw = {}
for kv in sys.argv[3:]:
    k, v = kv.split('=')
    if k.islower(): kw[k] = eval(v)
    else: setattr(sh, k, type(getattr(sh, k))(eval(v)))
p = name + '_'
az0 = float(json.loads((d / 'ods.json').read_text()).get('azimuth_of_column_0_deg') or 0.0)
with np.load(d / f'{p}ods_centre_depth.npz') as z: rng = z['range']
from rpp.ibr.sky import clean_range, off_terrain, terrain_depth
rng, clean = clean_range(d, name, rng)
zt = np.load(d / f'{p}station_scape_terrain.npz')
td = terrain_depth(zt['V'], zt['F'], rng.shape, az0); rng, _, off = off_terrain(rng, td); covered = np.isfinite(td)
s = sh.build_shell(rng, az0, covered=covered, fine_to_deg=None, far_m=sh.far_field_m(d) if sh.FAR_AS_PANORAMA else None, **kw)
tF, _ = sh.terrain_faces(d, p, zt['V'], zt['F'])
dummy = np.full((4, 4, 3), 128, np.uint8)
parts = [{"name": "terrain", "V": zt['V'].astype(np.float32), "F": tF.astype(np.uint32), "uv": np.zeros((len(zt['V']), 2), np.float32), "tex": dummy},
         {"name": "horizon", "V": s['V'], "F": s['F'], "uv": np.zeros((len(s['V']), 2), np.float32), "tex": dummy}]
mc.load_parts = lambda *a, **k: parts
r = cover.run(str(d), name, width=1024)
worst = {k: max(v[k] for v in r.values()) for k in ('holes_pct', 'shell_curtain_pct', 'terrain_curtain_pct')}
view = {k: max(v[k] for e, v in r.items() if abs(float(e.split(',')[0])) <= 2.01 and abs(float(e.split(',')[2])) <= 2.01) for k in ('holes_pct', 'shell_curtain_pct')}
print(name, sys.argv[3:], 'triangles', s['record']['triangles'], 'back quads', s['record']['back_quads'], '| viewer eyes worst', view, '| all eyes worst', worst)
