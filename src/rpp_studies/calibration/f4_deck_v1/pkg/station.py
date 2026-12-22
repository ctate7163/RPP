"""A1, one station: the deck-adjusted block (sparse/cahv_ba_deck + colmap/deck/deck_cahv_ba_deck.json) ->
1. the Navcam baseline at the survey's scale;
2. NL in the mast head frame through the encoder chain, NR through the block's rig;
3. NL and NR head-frame rotations, for the "only NR moves" test across stations;
4. the azimuth axis in the rover frame from the camera centres around the 360 (against the labels' own axis).

Chain (rotations): R_cam<-rover(i) = Q_e . Ry(se*el_i)^T . Rz(sa*az_i)^T . W      (W: rover side, Q_e: camera in head)
Chain (centres):   C_rover(i)      = P + Rz(sa*az_i) . (h + Ry(se*el_i) . c_e)       (P: axis point; h, c_e: levers)
The same model is fitted to the label CAHVORE centres and rotations, so the label kinematics give the reference.
Usage: python station.py WORK PDS_ROOT OUT_JSON"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import sys, json, glob, os
sys.path.insert(0, os.path.join(_EC.MPPP_HOME, 'src')); sys.path.insert(0, os.path.join(_EC.MPPP_HOME, 'studies', 'rover_frame'))
import numpy as np, pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from mppp.labels import read_pds
from mppp.calib import fiducials as F
try:
    from rover_frame.labels import rover_state
except ImportError:                                  # 17 Nov: the module's later homes (MPPP 0.96+, RPP 0.99)
    try:
        from rpp_studies.calibration.rover_frame.labels import rover_state
    except ImportError:
        from mppp_studies.calibration.rover_frame.labels import rover_state
try:
    from mppp.sfm.deck import interval_of
except ImportError:
    def interval_of(row, split='station'):
        st = str(row.get('station') or f"S{int(row.get('site', 0)):03d}D{int(row.get('drive', 0)):04d}")
        return st if split == 'station' else f"{st}_sol{int(row.get('sol', 0)):04d}"

WORK, PDS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
root = os.path.join(WORK, 'colmap')
rep = json.load(open(os.path.join(root, 'deck', 'deck_cahv_ba_deck.json')))
rec = pycolmap.Reconstruction(os.path.join(root, 'sparse', 'cahv_ba_deck'))
proj = json.load(open(os.path.join(root, 'project.json')))
rows = {r['name']: r for r in proj['images']}
key_of = {int(v): k for k, v in proj['settings'].get('database', {}).get('cameras', {}).items()}
paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(PDS, '**', '*.IMG'), recursive=True)}
man = {x['filename']['stem']: x for x in json.load(open(glob.glob(os.path.join(WORK, 'processed', 'mppp_manifest_*.json'))[0]))['images']}

def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

# ---- rover pose per interval (block <- RNAV)
T = {j: v['T_block_from_rnav'] for j, v in rep['intervals'].items()}
SPLIT = rep.get('split', 'station')


def interval_T(r):
    """The rover pose of the image's rest interval: its own (17 Nov: a block split by sol, e.g. a Mastcam-Z deck-pan
    station of the zdeck step), else the station's, else the block's only one."""
    st = r.get('station')
    return T.get(interval_of(r, SPLIT)) or T.get(st) or (T[next(iter(T))] if len(T) == 1 else None)


frames = []
zframes = []                                     # 17 Nov: the Mastcam-Z frames (the zdeck step's deck pans), for the joint's Z link
for im in rec.images.values():
    r = rows.get(im.name) or {}
    if str(r.get('instrument', ''))[:1] == 'Z' and im.has_pose:
        t = interval_T(r)
        p = paths.get(r.get('stem', '')) or next((v for k, v in paths.items() if r.get('stem') and k.startswith(r['stem'][:-2])), None)
        if t is None or p is None:
            continue
        RT = Rot.from_rotvec(t['rotvec_rad']).as_matrix(); tT = np.asarray(t['t_m']); sT = t.get('scale', 1.0)
        cw = im.cam_from_world(); Rc = np.asarray(cw.rotation.matrix()); Cw = -Rc.T @ np.asarray(cw.translation)
        L, _ = read_pds(p, load_image=False)
        s = rover_state(L)
        az, el = s['rsm'].get('az_resolver'), s['rsm'].get('el_resolver')
        if az is None or el is None:
            continue
        c_ = rec.cameras[im.camera_id]
        mf = man.get(r['stem']) or {}
        zframes.append(dict(name=im.name, eye=str(r['instrument'])[1], key=key_of.get(int(im.camera_id), str(r['instrument'])),
                            zoom=int(str(r['instrument'])[2:5]) if str(r['instrument'])[2:5].isdigit() else None,
                            sol=r['sol'], az=float(az), el=float(el), rmc=s['rmc'], rsm=s['rsm'],
                            T=mf.get('zcam_optics_temperature_degC', mf.get('camera_temperature_degC')),
                            C=((RT.T @ (Cw - tT)) / sT).tolist(), R=(Rc @ RT).tolist(),
                            cam=dict(model=c_.model.name, params=[float(x) for x in c_.params], width=int(c_.width), height=int(c_.height))))
        continue
    if not str(r.get('instrument', ''))[:1] == 'N' or not im.has_pose:
        continue
    t = interval_T(r)
    if t is None:
        continue
    RT = Rot.from_rotvec(t['rotvec_rad']).as_matrix(); tT = np.asarray(t['t_m']); sT = t.get('scale', 1.0)
    cw = im.cam_from_world(); Rc = np.asarray(cw.rotation.matrix()); Cw = -Rc.T @ np.asarray(cw.translation)
    p = paths.get(r['stem']) or next((v for k, v in paths.items() if k.startswith(r['stem'][:-2])), None)
    if p is None:
        continue
    L, _ = read_pds(p, load_image=False)
    s = rover_state(L)
    az, el = s['rsm'].get('az_resolver'), s['rsm'].get('el_resolver')     # the labels' pointing follows the resolvers (0.4 mdeg), not the encoders (70 mdeg)
    if az is None or el is None:
        continue
    cm = (man.get(r['stem']) or {}).get('camera_model_label')
    Rl, tl = F.label_pose(cm) if cm else (None, None)
    frames.append(dict(name=im.name, eye=r['instrument'][1], sol=r['sol'], az=float(az), el=float(el),
                       T=(man.get(r['stem']) or {}).get('camera_temperature_degC'), rmc=s['rmc'], rsm=s['rsm'],
                       C=(RT.T @ (Cw - tT)) / sT, R=Rc @ RT, Cl=(-Rl.T @ tl) if cm else None, Rl=Rl))
L_ = [f for f in frames if f['eye'] == 'L']
print(os.path.basename(WORK), len(frames), 'Navcam frames,', len(L_), 'NL; az coverage',
      len({int(np.degrees(f['az']) % 360 // 30) for f in L_}), '/ 12 bins; el rows', sorted({round(np.degrees(f['el'])) for f in L_}))

def rotfit(sel, key='R', signs=None):
    best = None
    for sa, se in ([signs] if signs else [(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        if True:
            def fun(p):
                Q, W = Rot.from_rotvec(p[:3]).as_matrix(), Rot.from_rotvec(p[3:6]).as_matrix()
                return np.concatenate([Rot.from_matrix(f[key].T @ Q @ Ry(se * f['el']).T @ Rz(sa * f['az']).T @ W).as_rotvec() for f in sel])
            for seed in range(6):
                p0 = np.random.default_rng(seed).normal(0, 1.5, 6)
                r = least_squares(fun, p0)
                c = np.sqrt(np.mean(r.fun ** 2))
                if best is None or c < best[0]:
                    best = (c, sa, se, r.x, r)
    c, sa, se, x, r = best
    J = r.jac; s2 = r.fun @ r.fun / max(len(r.fun) - 6, 1)
    se_ = np.sqrt(np.diag(np.linalg.pinv(J.T @ J) * s2))
    return dict(rms_mdeg=float(np.degrees(c) * 1e3), sa=sa, se=se, Q=x[:3].tolist(), W=x[3:6].tolist(), se_rad=se_.tolist())

def posfit(sel, sa, se, key='C', p0=None):
    def fun(p):
        P = np.array([p[0], p[1], 0.0]); h = p[2:5]; c = p[5:8]
        return np.concatenate([P + Rz(sa * f['az']) @ (h + Ry(se * f['el']) @ c) - f[key] for f in sel])
    r = least_squares(fun, np.r_[0.8, 0.55, 0, 0, -1.9, 0, 0, 0] if p0 is None else p0)
    s2 = r.fun @ r.fun / max(len(r.fun) - 8, 1)
    se_ = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac) * s2))
    return dict(P_mm=(r.x[:2] * 1e3).tolist(), h_mm=(r.x[2:5] * 1e3).tolist(), c_mm=(r.x[5:8] * 1e3).tolist(),
                se_mm=(se_ * 1e3).tolist(), rms_mm=float(np.sqrt(np.mean(r.fun ** 2)) * 1e3))

out = dict(work=WORK, station=sorted(T), deck=dict(rms_px=rep['deck_rms_px'], observations=rep['observations'], images=rep['images'],
           baselines_mm=rep['baselines_mm'], baseline_change_ppm=rep['baseline_change_ppm'], dropped=rep.get('dropped')),
           sols=sorted({f['sol'] for f in frames}), T_degC=float(np.median([f['T'] for f in frames if f['T'] is not None])) if frames else None,
           n_frames=len(frames))
# which deck observations each Navcam rig (temperature bin) has: a rig without deck views gets its scale only
# through the terrain from the rigs that have them
img_by_stem = {im.name[:-4]: im for im in rec.images.values()}
rig_deck = {}
for r_ in rep['residuals']:
    im = img_by_stem.get(r_['image']) or next((v for k, v in img_by_stem.items() if k.startswith(r_['image'])), None)
    if im is None:
        continue
    k = key_of.get(int(im.camera_id), '')
    if not k.startswith('N'):                         # 17 Nov: the Navcam rigs only (a deck pan's Z targets are not theirs)
        continue
    suffix = k.split('_', 1)[1] if '_' in k else ''
    rk = 'NR' + ('_' + suffix if suffix else '')
    e = rig_deck.setdefault(rk, {'targets': 0, 'images': set(), 'names': set(), 'T': []})
    e['targets'] += 1; e['images'].add(r_['image']); e['names'].add(r_['target'])
    e['T'].append((man.get(r_['image']) or {}).get('camera_temperature_degC'))
for k, e in rig_deck.items():
    e['images'] = len(e['images']); e['front'] = sorted(e['names'] & {'TDF1', 'TDF2', 'TDF3', 'TDF4'})
    e['rear'] = sorted(e['names'] & {'AFT1', 'RPFA1', 'RPFA2'}); e['names'] = sorted(e['names'])
    e['T'] = float(np.median([t for t in e['T'] if t is not None])) if any(t is not None for t in e['T']) else None
    e['baseline_mm'] = rep['baselines_mm'].get(k); e['ppm_vs_424_01'] = 1e6 * (e['baseline_mm'] / 424.01 - 1) if e['baseline_mm'] else None
out['rig_deck'] = rig_deck
print('rigs with deck views:', {k: (v['targets'], v['images'], round(v['T'] or 0, 1), round(v['ppm_vs_424_01'] or 0)) for k, v in rig_deck.items()})
nav_b = [v for k, v in rep['baselines_mm'].items() if k.startswith('NR')]
out['navcam_baseline_mm'] = nav_b[0] if nav_b else None
# the rig in the block (NR in NL), from any stereo frame
for rid, rig in rec.rigs.items():
    for sid in rig.non_ref_sensors:
        if key_of.get(int(sid.id), '').startswith('NR'):
            Tr = rig.sensor_from_rig(sid)
            out['rig'] = dict(R_NR_from_NL_rotvec_mdeg=(np.degrees(Rot.from_matrix(np.asarray(Tr.rotation.matrix())).as_rotvec()) * 1e3).tolist(),
                              t_mm=(np.asarray(Tr.translation) * 1e3).tolist())
fit = {}
for eye in ('L', 'R'):
    sel = [f for f in frames if f['eye'] == eye]
    if len(sel) < 6:
        continue
    rl = rotfit([f for f in sel if f['Rl'] is not None], 'Rl')
    rb = rotfit(sel, 'R', (rl['sa'], rl['se']))
    # centres: the signs and start from the labels (several starts)
    selL = [f for f in sel if f['Cl'] is not None]
    pl = None
    for sa_, se_ in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
        for k in range(6):
            g = np.random.default_rng(k)
            q = posfit(selL, sa_, se_, 'Cl', np.r_[0.8, 0.55, g.normal(0, 0.1, 3) + [0, 0, -1.9], g.normal(0, 0.1, 3)])
            if pl is None or q['rms_mm'] < pl['rms_mm']:
                pl, ps = q, (sa_, se_)
    x0 = np.r_[np.array(pl['P_mm']) / 1e3, np.array(pl['h_mm']) / 1e3, np.array(pl['c_mm']) / 1e3]
    keep = list(sel)
    for _ in range(3):                                   # frames the block cannot place (horizon views): dropped
        pb = posfit(keep, ps[0], ps[1], 'C', x0)
        P = np.array([pb['P_mm'][0], pb['P_mm'][1], 0.0]) / 1e3
        res = [np.linalg.norm(P + Rz(ps[0] * f['az']) @ (np.array(pb['h_mm']) / 1e3 + Ry(ps[1] * f['el']) @ (np.array(pb['c_mm']) / 1e3)) - f['C']) for f in sel]
        lim = max(2e-3, 3 * float(np.median(res)))
        new = [f for f, e in zip(sel, res) if e < lim]
        if len(new) == len(keep): break
        keep = new
    pb['dropped'] = [f['name'] for f in sel if f not in keep]
    pl['signs'] = ps
    fit[eye] = dict(rot_block=rb, rot_label=rl, pos_block=pb, pos_label=pl,
                    axis_offset_mm=(np.array(pb['P_mm']) - np.array(pl['P_mm'])).tolist(),
                    Q_minus_label_mdeg=(np.degrees((Rot.from_rotvec(rl['Q']).inv() * Rot.from_rotvec(rb['Q'])).as_rotvec()) * 1e3).tolist(),
                    W_minus_label_mdeg=(np.degrees((Rot.from_rotvec(rl['W']).inv() * Rot.from_rotvec(rb['W'])).as_rotvec()) * 1e3).tolist())
    print(f"N{eye}: rot rms {rb['rms_mdeg']:.1f} mdeg (label {rl['rms_mdeg']:.1f}); centres rms {pb['rms_mm']:.2f} mm (label {pl['rms_mm']:.3f}); "
          f"axis P {np.round(pb['P_mm'],2)} (label {np.round(pl['P_mm'],2)}) -> offset {np.round(fit[eye]['axis_offset_mm'],2)} +- {np.round(pb['se_mm'][:2],2)} mm; "
          f"Q - label {np.round(fit[eye]['Q_minus_label_mdeg'],1)} mdeg; W - label {np.round(fit[eye]['W_minus_label_mdeg'],1)}")
out['fit'] = fit
out['frames'] = [dict(name=f['name'], eye=f['eye'], sol=f['sol'], az=f['az'], el=f['el'], T=f['T'], rmc=f['rmc'], rsm=f['rsm'], C=f['C'].tolist(),
                      R=f['R'].tolist(), Cl=f['Cl'].tolist() if f['Cl'] is not None else None,
                      Rl=f['Rl'].tolist() if f['Rl'] is not None else None) for f in frames]
if zframes:
    out['zframes'] = zframes
    print(f"Mastcam-Z frames: {len(zframes)} ({sum(f['eye'] == 'L' for f in zframes)} ZL), zooms {sorted({f['zoom'] for f in zframes if f['zoom']})}")
print('Navcam baseline', out['navcam_baseline_mm'], 'mm; deck', round(rep['deck_rms_px'], 2), 'px over', rep['observations'])
json.dump(out, open(OUT, 'w'), indent=1, default=float)
