"""Vicarious fiducials (vf_selected5.json) measured in one station's Navcam frames, while its products are staged.
Each frame's pose is the station block's (st_<ST>.json: C, R in RNAV); the camera is the 3 Nov law at the frame's
temperature.  Each VF is predicted, found as the strongest corner within SEARCH_FULL px of the prediction and centred to
sub-pixel; kept when within KEEP_FULL px of the prediction with enough contrast.
usage: vf_station.py st_<ST>.json <PDS dir>  -> appends one line per frame to vfst.jsonl, chips to vfst_chips/<stem>.npz"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(_EC.MPPP_HOME, 'src'))
from mppp.calib import fiducials as F
from mppp.calib.constrain import camera_at
from mppp.labels import read_pds, label_get
A1 = _EC.WORK + os.sep
J = _EC.NAVJOINT + os.sep
cams = {e: json.load(open(J + f'M2020_N{e}_fisheye_tangential.json')) for e in 'LR'}
SEL = json.load(open(os.environ.get('VF_SEL') or _EC.K('vf_selected5.json')))      # 18 Dec 2026: VF_SEL
OUTF = os.environ.get('VF_OUT') or (A1 + 'vfst.jsonl')                              # 18 Dec 2026: VF_OUT
CHIPS = os.path.splitext(OUTF)[0] + '_chips' + os.sep
STOW = np.array([1.5729, -0.2861, -2.8194, 3.1108, 4.8605])
SEARCH_FULL, KEEP_FULL, MIN_CONTRAST, CHIP = 10.0, 4.0, 12.0, 24


def find_mark(g, uvn, rn):
    H, Wd = g.shape
    x0, y0 = int(round(uvn[0])), int(round(uvn[1])); m = int(np.ceil(rn)) + 6
    if x0 - m < 2 or y0 - m < 2 or x0 + m >= Wd - 2 or y0 + m >= H - 2: return None
    patch = g[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1].astype(np.float32)
    lam = cv2.cornerMinEigenVal(patch, 5, 3)
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]; lam[np.hypot(xx, yy) > rn] = 0
    k = np.unravel_index(np.argmax(lam), lam.shape)
    if lam[k] <= 0: return None
    pt = np.array([[[float(k[1]), float(k[0])]]], np.float32)
    try: cv2.cornerSubPix(patch, pt, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    except cv2.error: return None
    w = g[max(y0 - 7, 0):y0 + 8, max(x0 - 7, 0):x0 + 8].astype(np.float32); p5, p95 = np.percentile(w, [5, 95])
    return dict(uv_native=[float(pt[0, 0, 0]) - m + x0, float(pt[0, 0, 1]) - m + y0], strength=float(lam[k]), contrast=float(p95 - p5))


st = json.load(open(sys.argv[1])); pds = sys.argv[2]
tag = os.path.basename(sys.argv[1])[3:-5]
files = {os.path.basename(f)[:-4]: f for f in glob.glob(pds + '/**/N[LR]F_*.IMG', recursive=True)}
os.makedirs(CHIPS, exist_ok=True)
nk = 0
for fr in st['frames']:
    stem = fr['name'].rsplit('.', 1)[0]
    if stem not in files: print(stem, 'not staged'); continue
    L, img = read_pds(files[stem])
    arm = label_get(L, 'ARM_ARTICULATION_STATE') or {}
    ang = arm.get('ARTICULATION_DEVICE_ANGLE') if isinstance(arm, dict) else None
    j = np.array(ang[:5], float) if ang else None
    stowed = bool(j is not None and np.max(np.abs(np.angle(np.exp(1j * (j - STOW))))) < 0.05)
    g = img.astype(np.float32); g = g.mean(2) if g.ndim == 3 else g
    g = np.clip(g / max(np.percentile(g, 99.7), 1e-6), 0, 1) ** (1 / 2.2) * 255
    s = img.shape[1] / 5120.0
    R = np.array(fr['R']); C = np.array(fr['C'])
    pr = F.Projector(*camera_at(cams[fr['eye']], fr['T'], fr['sol'])[:2])
    rec = dict(stem=stem, tag=tag, eye=fr['eye'], sol=fr['sol'], T=fr['T'], scale=s, stowed=stowed, marks={})
    chips = {}
    for v in SEL:
        Xc = R @ (np.array(v['X']) - C)
        if Xc[2] <= 0.2: continue
        uvf = pr(Xc[None])[0]
        if not np.all(np.isfinite(uvf)): continue
        uvn = np.array(F.full_to_native(uvf, s))
        fm = find_mark(g, uvn, SEARCH_FULL * s)
        if fm is None: continue
        uvF = np.array(F.native_to_full(fm['uv_native'], s)); d = float(np.hypot(*(uvF - uvf)))
        fm.update(uv_full=uvF.tolist(), pred_full=[float(uvf[0]), float(uvf[1])], d_full=d,
                  ok=bool(d < KEEP_FULL and fm['contrast'] > MIN_CONTRAST))
        rec['marks'][v['name']] = fm
        x0, y0 = int(round(uvn[0])), int(round(uvn[1]))
        cp = g[y0 - CHIP:y0 + CHIP + 1, x0 - CHIP:x0 + CHIP + 1]
        if cp.shape == (2 * CHIP + 1, 2 * CHIP + 1): chips[v['name']] = np.clip(cp, 0, 255).astype(np.uint8)
    np.savez_compressed(CHIPS + f'{stem}.npz', **chips)
    with open(OUTF, 'a') as fo:
        fo.write(json.dumps(rec) + '\n')
    ok = [k for k, m in rec['marks'].items() if m['ok']]; nk += len(ok)
    print(tag, stem[:28], 'stowed' if stowed else 'ARM OUT', f"{len(ok)}/{len(rec['marks'])} kept",
          'median d %.1f px' % np.median([m['d_full'] for m in rec['marks'].values()]) if rec['marks'] else '', flush=True)
print(tag, 'VF observations kept:', nk)
