"""write_shell in a scratch copy of a staged station (links to its files): python mkshell.py <station dir> <prefix> <work dir> [NAME=value ...]"""
import sys, os, glob, shutil
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import shell as sh
src, name, w = sys.argv[1], sys.argv[2], sys.argv[3]
for kv in sys.argv[4:]:
    k, v = kv.split('='); setattr(sh, k, type(getattr(sh, k))(eval(v)))
os.makedirs(w, exist_ok=True)
for f in glob.glob(src + '/*'):
    b = os.path.basename(f)
    if os.path.isdir(f) or 'station_scape_shell' in b or 'station_scape_disc' in b or 'model_check' in b: continue
    t = os.path.join(w, b)
    if not os.path.exists(t): os.symlink(f, t)
rec = sh.write_shell(w, name, force=True)
print({k: rec.get(k) for k in ('triangles', 'back_quads', 'step_quads', 'back_floors_dropped', 'texture_kind')})
