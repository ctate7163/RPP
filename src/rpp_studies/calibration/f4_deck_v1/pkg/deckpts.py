"""Tie points on the rover deck in each station block, in RNAV (through the station's deck pose T)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import glob, json, os, pickle, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import pycolmap
BOX = dict(x=(-1.7, 1.3), y=(-1.1, 1.1), z=(-1.75, -0.95))   # RNAV, m: the deck and what stands on it
SET = json.load(open(os.environ['A1_SET'])) if os.environ.get('A1_SET') else None
SUF = os.environ.get('A1_SUFFIX', '')
out = {}
for fn in sorted(glob.glob(_EC.W('st_*.json'))):
    tag = os.path.basename(fn)[3:-5]
    if tag == 'ZTFN' or (SET is not None and tag not in SET): continue
    d = json.load(open(fn)); root = os.path.join(d['work'], 'colmap')
    rep = json.load(open(os.path.join(root, 'deck', 'deck_cahv_ba_deck.json')))
    if len(rep['intervals']) != 1:               # 17 Nov: a block split by sol (a Mastcam-Z deck-pan station) - no deck features from it
        print(tag, 'left out:', len(rep['intervals']), 'rest intervals'); continue
    (j, v), = rep['intervals'].items()
    R, t = Rot.from_rotvec(v['T_block_from_rnav']['rotvec_rad']).as_matrix(), np.array(v['T_block_from_rnav']['t_m'])
    rec = pycolmap.Reconstruction(os.path.join(root, 'sparse', 'cahv_ba_deck'))
    P = []
    for pid, p in rec.points3D.items():
        X = R.T @ (np.asarray(p.xyz) - t)
        if all(BOX[a][0] <= X[i] <= BOX[a][1] for i, a in enumerate('xyz')):
            P.append(dict(pid=int(pid), X=X, err=float(p.error), n=p.track.length(),
                          obs=[(rec.images[e.image_id].name, int(e.point2D_idx), np.array(rec.images[e.image_id].points2D[e.point2D_idx].xy)) for e in p.track.elements]))
    out[tag] = P
    X = np.array([p['X'] for p in P]) if P else np.zeros((0, 3))
    print(tag, len(P), 'deck-box points; track>=3:', sum(p['n'] >= 3 for p in P), 'images:', len({o[0] for p in P for o in p['obs']}))
pickle.dump(out, open(_EC.W(f'deckpts{SUF}.pkl'), 'wb'))
