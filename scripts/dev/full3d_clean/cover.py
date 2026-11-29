"""Coverage of the fifth mode's model (terrain + shell): from eyes in the viewer's volume and on the drive, over the
whole sphere - holes (nothing drawn), curtains (a triangle seen within 2 deg of its plane with a depth ratio over 1.5
within 150 m) by part, and where."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/rpp/src')
import open3d as o3d
from rpp.ibr import model_check as mc
VIEW_EYES = [(2, 0.1, 0), (-2, 0.1, 0), (0, 0.1, 2), (0, 0.1, -2), (1.41, 0.1, 1.41), (-1.41, 0.1, -1.41), (0, -1, 0), (2, -1, 0), (0, 0.1, 0)]
def ground_y(cs, x, z):
    c = [c for c in cs if c.part['name'] == 'terrain'][0]
    r = c.cast(np.array([[x, 50, z]], np.float32), np.array([[0, -1, 0]], np.float32))
    return 50 - float(r['t'][0]) if r['hit'][0] else None
def run(d, name, width=1024, drive=True):
    parts = mc.load_parts(d, name); cs = [mc.Caster(p) for p in parts]
    g0 = ground_y(cs, 0.3, 0.3)
    eyes = [tuple(map(float, e)) for e in VIEW_EYES]
    if drive and g0 is not None:
        for (x, z) in [(6, 0), (0, 6), (-6, 0), (0, -6), (12, 0), (0, -12), (-8.5, 8.5)]:
            g = ground_y(cs, x, z)
            if g is not None: eyes.append((x, g - g0, z))          # the mast's height over the ground there, as at the pivot
    out = {}
    for e in eyes:
        pic = mc.draw(cs, e, width=width, el_range=(-89.5, 89.5))
        d_, h, el = mc.directions(width, (-89.5, 89.5))
        o = np.asarray(e, np.float32)[None]
        hole = pic['hit'] == 0
        # terrain curtains too
        tc = [c for c in cs if c.part['name'] == 'terrain'][0]
        r = tc.cast(o, d_)
        tcur = (r['hit'] & (r['cos'] < mc.CURTAIN_COS) & (r['ratio'] > 1.5) & (r['t'] < 150)).reshape(h, width) & (pic['hit'] == 1)
        rows = lambda m: [round(float(x), 1) for x in np.percentile(np.repeat(el[:, None], width, 1)[m], [5, 50, 95])] if m.any() else None
        out["%+.1f,%+.1f,%+.1f" % e] = {"holes_pct": round(100 * float(hole.mean()), 3), "hole_el": rows(hole),
                                        "shell_curtain_pct": round(100 * float(pic['curtain'].mean()), 3), "terrain_curtain_pct": round(100 * float(tcur.mean()), 3)}
    return out
if __name__ == '__main__':
    name = sys.argv[1]; d = sys.argv[2] if len(sys.argv) > 2 else '/mnt/user-data/uploads/rover_blocks_f3--single_sites/' + name
    r = run(d, name)
    print(name, json.dumps(r, indent=0))
    json.dump(r, open(f'/tmp/f3d/cover_{name}.json', 'w'))
