"""Joint A1: load the solved one-station blocks (sparse/cahv_ba_deck) into one rover frame (RNAV).

Each station's block is mapped into RNAV through its deck pose T (block <- RNAV), so every station's frames,
terrain points and deck observations live in one frame in which the deck is fixed.  The deck pixels are
recovered from the stored residuals (uv = prediction - residual, the prediction through the final block and T).
-> joint_data.pkl
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import glob, json, os, pickle, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import pycolmap
sys.path.insert(0, os.path.join(_EC.MPPP_HOME, 'src'))
from mppp.calib import fiducials as F
from mppp.sfm.deck import interval_of

CAP_POINTS = int(os.environ.get('JOINT_CAP_POINTS', 30000))
EXCLUDE = {'ZTFN'}
SPLIT_DEG_C = 15.0
SUF = os.environ.get('A1_SUFFIX', '')
SET = json.load(open(os.environ['A1_SET'])) if os.environ.get('A1_SET') else None
# Navcam images outside this camera-temperature window (deg C) are left out (A1_TWIN='-25,-15'); Hazcams kept
TWIN = tuple(map(float, os.environ['A1_TWIN'].split(','))) if os.environ.get('A1_TWIN') else None
_DF = _EC.W(f'deckfeat{SUF}.pkl')
DECKFEAT = pickle.load(open(_DF, 'rb')) if os.path.exists(_DF) else []


def load_station(st_json):
    d = json.load(open(st_json))
    tag = os.path.basename(st_json)[3:-5]
    root = os.path.join(d['work'], 'colmap')
    rep = json.load(open(os.path.join(root, 'deck', 'deck_cahv_ba_deck.json')))
    proj = json.load(open(os.path.join(root, 'project.json')))
    rows = {r['name']: r for r in proj['images']}
    key_of = {int(v): k for k, v in proj['settings'].get('database', {}).get('cameras', {}).items()}
    rec = pycolmap.Reconstruction(os.path.join(root, 'sparse', 'cahv_ba_deck'))
    split = rep.get('split', 'station')
    T = {j: (Rot.from_rotvec(v['T_block_from_rnav']['rotvec_rad']).as_matrix(), np.asarray(v['T_block_from_rnav']['t_m'], float))
         for j, v in rep['intervals'].items()}
    # a frame's interval: its images' project rows (all images of one frame share the sol)
    def interval_of_image(im):
        j = interval_of(rows.get(im.name) or {}, split)
        if j not in T:                       # e.g. a sol without deck views in a split='sol' block: the station's first
            j = sorted(T)[0]
        return j
    meta = {f['name']: f for f in d['frames'] + d.get('zframes', [])}      # 17 Nov: the Mastcam-Z frames' angles too
    cams = {}
    for cid, c in rec.cameras.items():
        cams[cid] = dict(model=c.model, width=c.width, height=c.height, params=np.array(c.params, float), key=key_of.get(int(cid), str(cid)))
    rigs = {}
    for rid, rig in rec.rigs.items():
        rigs[rid] = dict(ref=int(rig.ref_sensor_id.id),
                         sensors={int(s.id): np.array(rig.sensor_from_rig(s).params, float) for s in rig.non_ref_sensors})
    frames, images = {}, {}
    for fid, fr in rec.frames.items():
        ims = [rec.images[x.id] for x in fr.data_ids if x.id in rec.images]
        if not ims or not fr.has_pose:
            continue
        j = interval_of_image(ims[0])
        R_T, t_T = T[j]
        q = np.array(fr.rig_from_world.params, float)
        Rf, tf = Rot.from_quat(q[:4]).as_matrix(), q[4:7]
        Rn, tn = Rf @ R_T, Rf @ t_T + tf          # rig <- RNAV
        frames[fid] = dict(rig=fr.rig_id, pose=np.r_[Rot.from_matrix(Rn).as_quat(), tn], interval=j)
        for im in ims:
            r = rows.get(im.name) or {}
            m = meta.get(im.name) or {}
            images[im.image_id] = dict(name=im.name, frame=fid, camera=int(im.camera_id),
                                       scale=float(r.get('downsample_scale') or 1.0),
                                       T=r.get('camera_temperature_degC'), sol=r.get('sol'), group=r.get('camera_group'),
                                       az=m.get('az'), el=m.get('el'), eye=m.get('eye'))
    # terrain points into RNAV, capped (tracks >= 3 first)
    pts = []
    for pid, p in rec.points3D.items():
        el = [(e.image_id, e.point2D_idx) for e in p.track.elements if e.image_id in images]
        if len(el) >= 2:
            pts.append((len(el), pid, el))
    rng = np.random.default_rng(0)
    long = [p for p in pts if p[0] >= 3]; short = [p for p in pts if p[0] < 3]
    rng.shuffle(long); rng.shuffle(short)
    keep = (long + short)[:CAP_POINTS]
    # the deck features' member points are always kept (deckfeat.pkl, when there is one)
    must = {pid for f in DECKFEAT for t, pid in f['members'] if t == tag}
    have = {p[1] for p in keep}
    keep += [p for p in pts if p[1] in must and p[1] not in have]
    points = []
    for _, pid, el in keep:
        X = np.asarray(rec.points3D[pid].xyz, float)
        # any image of the track gives the interval (one station: all intervals agree to the settling)
        j = frames[images[el[0][0]]['frame']]['interval']
        R_T, t_T = T[j]
        Xn = R_T.T @ (X - t_T)
        obs = [(iid, np.array(rec.images[iid].points2D[k].xy, float)) for iid, k in el]
        points.append(dict(X=Xn, obs=obs, pid=int(pid)))
    # deck observations: uv = prediction - residual
    by_stem = {im.name[:-4]: iid for iid, im in rec.images.items()}
    from mppp.sfm.deck import TARGETS
    P = F.survey_nav_m(list(TARGETS))
    pj = {cid: F.Projector.from_pycolmap(c) for cid, c in rec.cameras.items()}
    deck = []
    for r_ in rep['residuals']:
        iid = by_stem.get(r_['image']) or next((v for k, v in by_stem.items() if k.startswith(r_['image'])), None)
        if iid is None or iid not in images:
            continue
        R_T, t_T = T[r_['interval']]
        Xb = R_T @ P[r_['target']] + t_T
        cw = rec.images[iid].cam_from_world()
        Xc = np.asarray(cw.rotation.matrix()) @ Xb + np.asarray(cw.translation)
        uv = pj[rec.images[iid].camera_id](Xc)[0] - np.array([r_['dx'], r_['dy']])
        deck.append(dict(image=iid, target=r_['target'], uv=uv, res0=np.hypot(r_['dx'], r_['dy'])))
    # a Navcam rig whose frames span more than SPLIT_DEG_C (e.g. an afternoon and the next morning in one wide bin)
    # is split by temperature: each cluster gets a rig of its own (same intrinsics)
    for rid in list(rigs):
        fr_r = [fid for fid, f in frames.items() if f['rig'] == rid]
        ref = rigs[rid]['ref']
        if not str(cams[ref]['key']).startswith('N'):
            continue
        Tf = {fid: next((im['T'] for im in images.values() if im['frame'] == fid and im['T'] is not None), None) for fid in fr_r}
        vals = sorted(v for v in Tf.values() if v is not None)
        if len(vals) < 2 or vals[-1] - vals[0] < SPLIT_DEG_C:
            continue
        gaps = np.diff(vals); cut = vals[int(np.argmax(gaps))] if gaps.max() > SPLIT_DEG_C / 2 else None
        if cut is None:
            continue
        new = max(rigs) + 1000
        rigs[new] = dict(ref=ref, sensors={k: v.copy() for k, v in rigs[rid]['sensors'].items()}, split_from=rid)
        moved = [fid for fid, t in Tf.items() if t is not None and t <= cut]
        for fid in moved:
            frames[fid]['rig'] = new
        print(f"{tag}: rig {rid} split at {cut:.1f} C: {len(moved)} cold frames -> rig {new}")
    print(f"{tag}: {len(frames)} frames, {len(images)} images, {len(points)} of {len(pts)} points, {len(deck)} deck obs, "
          f"{len(T)} interval(s)", flush=True)
    # 17 Nov: the Navcam thermal terms the block applied (joint_ba --nav-pp-T off takes exactly these out)
    nav_th = {}
    for e_, v_ in ((proj.get('settings') or {}).get('navcam_cameras') or {}).items():
        th_ = (v_ or {}).get('thermal') if isinstance(v_, dict) else None
        if th_ and str(e_) in ('NL', 'NR'):
            nav_th[str(e_)] = {k_: th_.get(k_) for k_ in ('cx_px_per_degC', 'cy_px_per_degC', 'T0_degC', 'T_median_degC')}
    return dict(tag=tag, sols=d['sols'], T_degC=d['T_degC'], cams=cams, rigs=rigs, frames=frames, images=images,
                points=points, deck=deck, baselines_a1=rep['baselines_mm'], nav_thermal=nav_th or None)


def window(s, lo, hi):
    """Drop Navcam images whose camera temperature is outside [lo, hi] (as tfilter.py does for the new stations),
    then frames left without images, their observations, and rigs left without frames."""
    gone = {iid for iid, im in s['images'].items()
            if str(s['cams'][im['camera']]['key']).startswith('N') and not (im['T'] is not None and lo <= im['T'] <= hi)}
    for iid in gone:
        del s['images'][iid]
    used = {im['frame'] for im in s['images'].values()}
    nf = len(s['frames'])
    s['frames'] = {f: v for f, v in s['frames'].items() if f in used}
    pts = []
    for p in s['points']:
        p['obs'] = [o for o in p['obs'] if o[0] not in gone]
        if len(p['obs']) >= 2:
            pts.append(p)
    np_ = len(s['points']); s['points'] = pts
    nd = len(s['deck']); s['deck'] = [d for d in s['deck'] if d['image'] not in gone]
    ur = {f['rig'] for f in s['frames'].values()}
    s['rigs'] = {r: v for r, v in s['rigs'].items() if r in ur}
    Ts = [im['T'] for im in s['images'].values() if im['T'] is not None and str(s['cams'][im['camera']]['key']).startswith('N')]
    print(f"{s['tag']}: window {lo}..{hi} C: -{len(gone)} images, frames {nf}->{len(s['frames'])}, points {np_}->{len(pts)}, "
          f"deck obs {nd}->{len(s['deck'])}, rigs {len(s['rigs'])}, Navcam T {min(Ts):.1f}..{max(Ts):.1f}", flush=True)
    return s


if __name__ == '__main__':
    out = []
    for fn in sorted(glob.glob(_EC.W('st_*.json'))):
        tag = os.path.basename(fn)[3:-5]
        if tag in EXCLUDE or (SET is not None and tag not in SET):
            continue
        s = load_station(fn)
        if TWIN:
            s = window(s, *TWIN)
        out.append(s)
    pickle.dump(out, open(_EC.W(f'joint_data{SUF}.pkl'), 'wb'))
