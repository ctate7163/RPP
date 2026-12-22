"""T6vf2 (21 Dec 2026): T6vf with the sigmas set from the data (--sig-t-native, --vf-sigma-scale) and Christian's relaxed
frame rule of 21 Dec 09:27 (--min-targets 1 --min-vfs 4 --min-points 8 --min-span 0.33: a frame counts with one target
and four VFs spanning a third of the frame each way).  Everything else as T6vf below.

T6vf, the pointing split with the vicarious fiducials (20 Dec 2026; Christian, 12:06: "vfs are more dense, so could
they help measure pointing error. The preferred way to do this is to let the cameras rotate and offset a little to bring
the camera into sub pixel alignment. This is six degrees of freedom against how many fiducials and vfs are in the frame.
The movements consistent with a rig rotation is essentially the rsm pointing error. The rest of the uncertainty
constrains the quality of the rest of the camera parameters"; 12:09: "We will want to do it again after the f4 models
are solved ... on the pf3, f4, and label camera parameters").

It is pf3 test 6's pointing split (scripts/dev/pf3/pointing_split.py; z99, z100 6 Dec, z116) on the f4 deck data, with
the 52 selected VFs added to the surveyed targets.  Per Navcam deck image (the D1 station frames, joint_data.pkl, and
the archive frames, vic.jsonl), per camera option and per point set (T: the targets alone; TV: targets and VFs):

  raw    the residual through the option's camera at its own pose (the RPP options: the law at the frame's T and sol
         with the option's mast chain at the frame's resolver angles; label: the PDS label CAHVOR(E) and its pose)
  rot    3 parameters: the camera turned (camera axes, mdeg): the pointing error
  six    6 parameters: turned and moved (camera axes, mm): what is left is the camera's intrinsics (and detection, the
         deck points); 2 N - 6 degrees of freedom
Weighted (targets 0.35 native px, each VF its own sigma, vf_sigma_f4.json), robust (soft L1 at 3 sigma), with the
formal sd of each parameter.  The deck points are D1vf's (survey + its offsets, TDF4 and the VFs solved).

The L/R pairs (one exposure on the head): the rotation shared by both eyes is the RSM pointing error, the rest the
eyes' own (fit noise, each camera's mount and model); and a one-body 6-parameter fit of the pair (both eyes moved
together) against the two eyes free.  The pointing models of pointing_split (eye, head, joints, frame, ...) are
cross-validated over sols on the TV rotations.

    python pointing_split_vf.py --out DIR --data joint_data.pkl --jr jr_D1vf.json --vf vf_selected_f4.json
        --vf-sigma vf_sigma_f4.json --vf-station vfst_cand.jsonl --rpp D:\\code\\RPP_f4
        --option pf3=D:\\rover_blocks\\cmods_f4_seed_pf3 --option pf3_D1vf=<cmods>,<deck_joint_mast_model_D1vf.json>
        --label --datadrive D:\\data\\m2020\\datadrive [--axes-chain <mast model json>]
An --option is NAME=CMODS[,CHAIN]: the Navcam law folder and the chain (a deck_joint_mast_model json or an
M2020_mast.json; default the folder's M2020_mast.json).  Writes per_image.csv, pairs.csv, obs_residuals.csv,
pointing_split_vf.json and .md in --out.  Nothing is promoted.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MDEG = np.radians(1e-3)
SIG_T_NATIVE = 0.35
VF_SIGMA_SCALE = 1.0
MIN_TARGETS_ARCHIVE = 4


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rv(w):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def robust_sd(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float('nan')


# ------------------------------------------------------------------------------------------------ projectors
def chain_of(path):
    d = json.load(open(path, encoding='utf-8'))
    if 'params' in d:
        return d
    if 'chain' in d and 'params' in d['chain']:
        return d['chain']
    raise ValueError(f'{path}: no mast chain (params)')


def model_proj(opt, eye, az, el, T, sol):
    """f(X, w_mdeg, shift_mm) -> full-res px through the option's law camera at the chain pose turned by w (camera axes)
    and moved by shift (camera axes); and the chain pose (R cam <- RNAV, C)."""
    from rpp.calib.constrain import camera_at
    from rpp.calib.models import load_camera
    from rpp.mast import chain_pose
    from rpp_studies.calibration.fiducials import Projector
    key = (eye, None if T is None else round(float(T), 2), sol)
    if key not in opt['cams']:
        name, par, _ = camera_at(load_camera('N', eye, opt['cmods']), T, sol)
        opt['cams'][key] = Projector(name, par)
    proj = opt['cams'][key]
    R, C = chain_pose(opt['chain'], eye, az, el, T)

    def f(X, w, s=None):
        Rn = rv(np.asarray(w, float) * MDEG) @ R
        Cn = C if s is None else C + R.T @ (np.asarray(s, float) * 1e-3)
        return np.asarray(proj((np.asarray(X, float) - Cn) @ Rn.T), float)
    return f, R, C


def label_proj(fr):
    """The same through the PDS label CAHVOR(E) and its pose (pointing_split.label_projector, with the shift)."""
    from rpp.cmod import CameraModel
    from rpp_studies.calibration.fiducials import label_pose
    cm, scale = fr['cm'], fr['scale']
    m = CameraModel.from_label(cm, width=cm.get('width'), height=cm.get('height'))
    R0, t0 = label_pose(cm)
    C = -R0.T @ t0

    def f(X, w, s=None):
        R = rv(np.asarray(w, float) * MDEG) @ R0
        Cn = C if s is None else C + R0.T @ (np.asarray(s, float) * 1e-3)
        Xp = C + ((np.asarray(X, float) - Cn) @ R.T) @ R0
        return (np.asarray(m.project(Xp), float).reshape(-1, 2) + 0.5) / float(scale)
    return f, R0, C


# ------------------------------------------------------------------------------------------------ fits
def wfit(f, X, uv, sg, npar):
    """Weighted robust fit of 0 (raw), 3 (rotation) or 6 (rotation + shift) parameters: dict(q, sd, rms, rms_w, chi2r, res)."""
    from scipy.optimize import least_squares
    X, uv, sg = np.asarray(X, float), np.asarray(uv, float), np.asarray(sg, float)

    def r_(q):
        p = f(X, q[:3], q[3:6] if npar == 6 else None) - uv
        p = np.where(np.isfinite(p), p, 50.0)
        return (p / sg[:, None]).ravel()
    q = np.zeros(npar)
    if npar:
        sol = least_squares(r_, q, x_scale=[30.0] * 3 + [1.0] * (npar - 3), loss='soft_l1', f_scale=3.0, max_nfev=200)
        q = sol.x
        J = sol.jac
    res = f(X, q[:3] if npar else np.zeros(3), q[3:6] if npar == 6 else None) - uv
    w = (res / sg[:, None]).ravel()
    m = len(w)
    dof = m - npar
    chi2r = float((w ** 2).sum() / dof) if dof > 0 else float('nan')
    sd = np.full(npar, np.nan)
    if npar and dof > 0:
        try:
            sd = np.sqrt(np.clip(np.diag(np.linalg.inv(J.T @ J)) * max(chi2r, 1e-9), 0, None))
        except np.linalg.LinAlgError:
            pass
    return dict(q=q, sd=sd, rms=float(np.sqrt(np.nanmean((res ** 2).sum(1)))), chi2r=chi2r, dof=dof, res=res)


def body_fit(fL, fR, RL, RR, XL, uvL, sgL, XR, uvR, sgR):
    """One 6-parameter motion of the pair: w in NL's camera axes (NR's = R_R R_L^T w), the shift in RNAV."""
    from scipy.optimize import least_squares
    A = RR @ RL.T

    def r_(q):
        w, sR = q[:3], q[3:]
        sL_c = RL @ (sR * 1e-3) * 1e3; sR_c = RR @ (sR * 1e-3) * 1e3
        pL = fL(XL, w, sL_c) - uvL; pR = fR(XR, A @ w, sR_c) - uvR
        p = np.r_[(pL / sgL[:, None]).ravel(), (pR / sgR[:, None]).ravel()]
        return np.where(np.isfinite(p), p, 50.0)
    sol = least_squares(r_, np.zeros(6), x_scale=[30.0] * 3 + [1.0] * 3, loss='soft_l1', f_scale=3.0, max_nfev=200)
    w = sol.fun
    return dict(q=sol.x, chi2=float((w ** 2).sum()), m=len(w))


# ------------------------------------------------------------------------------------------------ inputs
def deck_points(jr, P):
    pts = {k: P[k] + np.asarray(d, float) * 1e-3 for k, d in jr['deck_points_minus_survey_mm'].items() if k in P}
    vf = jr.get('vf') or {}
    if vf.get('TDF4_mm'):
        pts['TDF4'] = np.asarray(vf['TDF4_mm'], float) * 1e-3
    for n, X in (vf.get('points_mm') or {}).items():
        pts[n] = np.asarray(X, float) * 1e-3
    return pts


def vf_obs_archive(sel, marks):
    out = {}
    for v in sel:
        src = v if 'obs' in v else marks.get(str(v['id']), {})
        for o in src.get('obs', []):
            if o['res'] < 3.0:
                out.setdefault(o['stem'], []).append((v['name'], np.asarray(o['uv'], float)))
    return out


def collect(a, pts, vfsig):
    """Images: stem -> dict(eye, sol, T, az, el, scale, src, tag, obs [(name, X, uv_full, sigma_full, kind)])."""
    sel = json.load(open(a.vf)); names = {v['name'] for v in sel}
    marks = json.load(open(a.marks)) if a.marks else {}
    imgs = {}
    S = pickle.load(open(a.data, 'rb'))
    S = [s for s in S if not s['tag'].startswith('Z')]
    for s in S:
        for o in s['deck']:
            im = s['images'][o['image']]; c = s['cams'][im['camera']]
            key = str(c['key'])
            if key[:2] not in ('NL', 'NR') or o['target'] not in pts or im.get('az') is None:
                continue
            stem = im['name'].rsplit('.', 1)[0]
            d = imgs.setdefault(stem, dict(eye=key[1], sol=im.get('sol'), T=im.get('T'), az=float(im['az']), el=float(im['el']),
                                           scale=float(im['scale']), src='station', tag=s['tag'], obs=[]))
            d['obs'].append((o['target'], pts[o['target']], np.asarray(o['uv'], float), SIG_T_NATIVE / im['scale'], 'target'))
    st_stems = set(imgs)
    nst = 0
    if a.vf_station:
        for l in open(a.vf_station):
            q = json.loads(l)
            d = imgs.get(q['stem'])
            if d is None:
                continue
            D = {k: np.subtract(m['uv_full'], m['pred_full']) for k, m in q['marks'].items()}
            mu = np.median(np.array(list(D.values())), 0) if len(D) >= 4 else np.zeros(2)
            have = {o[0] for o in d['obs']}
            for n, m in q['marks'].items():
                good = np.hypot(*(D[n] - mu)) < 2.0 and np.hypot(*D[n]) < 5.0 and m['contrast'] > 12.0
                if good and n in names and n in pts and n not in have:
                    d['obs'].append((n, pts[n], np.asarray(m['uv_full'], float), VF_SIGMA_SCALE * float(vfsig.get(n, 0.5 / d['scale'])), 'vf'))
                    have.add(n); nst += 1
    va = vf_obs_archive(sel, marks)
    narch = 0
    for l in open(a.vic):
        r = json.loads(l)
        if 'R' not in r or r['stem'] in st_stems or r.get('az') is None:
            continue
        tr = list(r['target_res_px'].values())
        if not (len(tr) >= MIN_TARGETS_ARCHIVE and np.sqrt(np.mean(np.square(tr))) < 2.5):
            continue
        d = dict(eye=r['eye'], sol=r['sol'], T=r.get('T'), az=float(r['az']), el=float(r['el']), scale=float(r['scale']),
                 src='archive', tag='ARCH', obs=[])
        for k, uv in r['targets'].items():
            if k in pts:
                d['obs'].append((k, pts[k], np.asarray(uv, float), SIG_T_NATIVE / r['scale'], 'target'))
        for n, uv in va.get(r['stem'], []):
            if n in pts and n not in {o[0] for o in d['obs']}:
                d['obs'].append((n, pts[n], uv, VF_SIGMA_SCALE * float(vfsig.get(n, 0.5 / r['scale'])), 'vf'))
        imgs[r['stem']] = d; narch += 1
    log(f"images: {len(st_stems)} station, {narch} archive; VF marks in station frames {nst}")
    return imgs


def find_img(datadrive, stem, sol):
    p = os.path.join(datadrive, f'{int(sol):05d}', 'ids', 'rdr', 'ncam', stem + '.IMG')
    if os.path.isfile(p):
        return p
    g = glob.glob(os.path.join(datadrive, f'{int(sol):05d}', '**', stem + '.IMG'), recursive=True)
    return g[0] if g else None


# ------------------------------------------------------------------------------------------------ the test
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True); ap.add_argument('--data', required=True); ap.add_argument('--jr', required=True)
    ap.add_argument('--vf', required=True); ap.add_argument('--vf-sigma', required=True); ap.add_argument('--vf-station', default='')
    ap.add_argument('--vic', required=True); ap.add_argument('--marks', default='')
    ap.add_argument('--rpp', required=True, help='the RPP checkout (its scripts/dev/pf3/pointing_split.py)')
    ap.add_argument('--option', action='append', default=[], help='NAME=CMODS[,CHAIN]')
    ap.add_argument('--label', action='store_true'); ap.add_argument('--datadrive', default=r'D:\data\m2020\datadrive')
    ap.add_argument('--axes-chain', default='', help="the chain whose axes the pointing models use (default the first option's)")
    ap.add_argument('--min-points', type=int, default=4)
    ap.add_argument('--min-targets', type=int, default=0, help='T6vf2: a frame needs this many targets (archive frames: default 4)')
    ap.add_argument('--min-vfs', type=int, default=0, help='T6vf2: and this many VFs')
    ap.add_argument('--min-span', type=float, default=0.0, help='T6vf2: the VFs span this share of the frame width and height')
    ap.add_argument('--sig-t-native', type=float, default=0.35, help='T6vf2: the target sigma (native px, per axis)')
    ap.add_argument('--vf-sigma-scale', type=float, default=1.0, help='T6vf2: every VF sigma times this')
    ap.add_argument('--limit', type=int, default=0, help='test: at most this many images')
    a = ap.parse_args(argv)
    global SIG_T_NATIVE, VF_SIGMA_SCALE, MIN_TARGETS_ARCHIVE
    SIG_T_NATIVE, VF_SIGMA_SCALE = float(a.sig_t_native), float(a.vf_sigma_scale)
    if a.min_targets:
        MIN_TARGETS_ARCHIVE = int(a.min_targets)
    sys.path.insert(0, os.path.join(a.rpp, 'scripts', 'dev', 'pf3'))
    import pointing_split as PS
    from rpp_studies.calibration.fiducials import survey_nav_m, pds_frame
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jr = json.load(open(a.jr))
    P = survey_nav_m(['TDF1', 'TDF2', 'TDF3', 'AFT1', 'RPFA1', 'RPFA2', 'TDF4'])
    pts = deck_points(jr, P)
    vfsig = {str(k): float(v) for k, v in json.load(open(a.vf_sigma)).items()}
    opts = {}
    for o in a.option:
        nm, rest = o.split('=', 1)
        cm_, *ch = rest.split(',')
        chf = ch[0] if ch else os.path.join(cm_, 'M2020_mast.json')
        opts[nm] = dict(cmods=cm_, chain=chain_of(chf), chain_file=chf, cams={})
    axes_chain = chain_of(a.axes_chain) if a.axes_chain else (next(iter(opts.values()))['chain'] if opts else None)
    log(f"T6vf: {len(pts)} deck points ({sum(1 for k in pts if k in P)} targets); options {list(opts)}{' + label' if a.label else ''}")
    imgs = collect(a, pts, vfsig)
    stems = sorted(imgs)
    if a.limit:
        stems = stems[:a.limit]
    rows, obsrows = [], []
    skipped = {}
    lab_cache_f = out / 'label_frames.json'
    lab_cache = json.load(open(lab_cache_f)) if lab_cache_f.is_file() else {}
    t0 = time.time()
    for i, stem in enumerate(stems):
        d = imgs[stem]
        ob = d['obs']
        sets = {'T': [o for o in ob if o[4] == 'target'], 'TV': ob}
        if len(sets['T']) < 3 and len(ob) < a.min_points:
            skipped['too few points'] = skipped.get('too few points', 0) + 1
            continue
        if a.min_targets or a.min_vfs or a.min_span:
            vv = [o for o in ob if o[4] == 'vf']
            span_ok = True
            if a.min_span and vv:
                uv_ = np.array([o[2] for o in vv])
                span_ok = (np.ptp(uv_[:, 0]) >= a.min_span * 5120) and (np.ptp(uv_[:, 1]) >= a.min_span * 3840)
            if len(sets['T']) < a.min_targets or len(vv) < a.min_vfs or len(ob) < a.min_points or not span_ok:
                skipped['frame rule'] = skipped.get('frame rule', 0) + 1
                continue
        row = dict(stem=stem, eye=d['eye'], sol=d['sol'], T=d['T'], az_deg=float(np.degrees(d['az'])), el_deg=float(np.degrees(d['el'])),
                   src=d['src'], tag=d['tag'], n_t=len(sets['T']), n_v=len(ob) - len(sets['T']), az=d['az'], el=d['el'])
        fns = {}
        for nm, opt in opts.items():
            try:
                f, R, C = model_proj(opt, d['eye'], d['az'], d['el'], d['T'], d['sol'])
                fns[nm] = (f, R)
            except Exception as e:                       # noqa: BLE001
                skipped[f'{nm}: {type(e).__name__}'] = skipped.get(f'{nm}: {type(e).__name__}', 0) + 1
        if a.label:
            fr = lab_cache.get(stem)
            if fr is None:
                p = find_img(a.datadrive, stem, d['sol'])
                fr = pds_frame(p) if p else None
                fr = {k: fr[k] for k in ('cm', 'scale')} if fr else {}
                lab_cache[stem] = fr
            if fr:
                f, R, C = label_proj(fr); fns['label'] = (f, R)
            else:
                skipped['label: no product'] = skipped.get('label: no product', 0) + 1
        for nm, (f, R) in fns.items():
            for sn, oo in sets.items():
                if len(oo) < (3 if sn == 'T' else a.min_points):
                    continue
                X = np.array([o[1] for o in oo]); uv = np.array([o[2] for o in oo]); sg = np.array([o[3] for o in oo])
                isT = np.array([o[4] == 'target' for o in oo])
                for npar, tag in ((0, 'raw'), (3, 'rot'), (6, 'six')):
                    if npar == 6 and 2 * len(oo) - 6 < 2:
                        continue
                    r = wfit(f, X, uv, sg, npar)
                    k = f'{nm}_{sn}_{tag}'
                    row[k + '_px'] = r['rms']; row[k + '_chi2r'] = r['chi2r']
                    row[k + '_px_targets'] = float(np.sqrt(np.nanmean((r['res'][isT] ** 2).sum(1)))) if isT.any() else np.nan
                    if npar:
                        for j, c in enumerate('xyz'):
                            row[f'{k}_w{c}'] = float(r['q'][j]); row[f'{k}_w{c}_sd'] = float(r['sd'][j])
                        if npar == 6:
                            for j, c in enumerate('xyz'):
                                row[f'{k}_s{c}_mm'] = float(r['q'][3 + j]); row[f'{k}_s{c}_sd'] = float(r['sd'][3 + j])
                    if sn == 'TV' and tag == 'six':
                        row[f'{nm}_dof'] = r['dof']
                        for o, rr in zip(oo, r['res']):
                            obsrows.append(dict(stem=stem, eye=d['eye'], option=nm, name=o[0], kind=o[4], u=float(o[2][0]), v=float(o[2][1]),
                                                du=float(rr[0]), dv=float(rr[1]), sigma=float(o[3])))
        row['_fns'] = {nm: f for nm, (f, R) in fns.items()}; row['_R'] = {nm: R for nm, (f, R) in fns.items()}
        row['_X'] = {sn: (np.array([o[1] for o in oo]), np.array([o[2] for o in oo]), np.array([o[3] for o in oo])) for sn, oo in sets.items()}
        if axes_chain is not None and fns:
            Rax = next(iter(fns.values()))[1]
            row['ax'] = PS.axes_in_camera(axes_chain, d['eye'], d['az'], d['el'], Rax)
        rows.append(row)
        if (i + 1) % 200 == 0:
            log(f"{i + 1} / {len(stems)} images, {time.time() - t0:.0f} s")
    json.dump(lab_cache, open(lab_cache_f, 'w'))
    log(f"{len(rows)} images fitted; skipped {skipped}")
    allopt = list(opts) + (['label'] if a.label else [])
    # ---- pairs: one exposure, both eyes
    def pkey(s):
        return s[0] + 'X' + s[2:]
    byk = {}
    for r in rows:
        byk.setdefault(pkey(r['stem']), {})[r['eye']] = r
    pairs = [(v['L'], v['R']) for v in byk.values() if 'L' in v and 'R' in v]
    prow = []
    for L, R in pairs:
        pr = dict(stem_L=L['stem'], stem_R=R['stem'], sol=L['sol'], T=L['T'], src=L['src'], az_deg=L['az_deg'], el_deg=L['el_deg'])
        for nm in allopt:
            if nm not in L['_fns'] or nm not in R['_fns']:
                continue
            XL, uL, sL = L['_X']['TV']; XR, uR, sR = R['_X']['TV']
            if len(XL) + len(XR) < 6:
                continue
            b = body_fit(L['_fns'][nm], R['_fns'][nm], L['_R'][nm], R['_R'][nm], XL, uL, sL, XR, uR, sR)
            chi_free = sum(((x[f'{nm}_TV_six_chi2r'] * x[f'{nm}_dof']) if np.isfinite(x.get(f'{nm}_TV_six_chi2r', np.nan)) else np.nan) for x in (L, R))
            pr[f'{nm}_body_chi2'] = b['chi2']; pr[f'{nm}_free_chi2'] = chi_free; pr[f'{nm}_body_m'] = b['m']
            pr.update({f'{nm}_body_w{c}': float(b['q'][j]) for j, c in enumerate('xyz')})
        prow.append(pr)
    # ---- summary
    res = dict(test='T6vf', jr=a.jr, options={nm: o['chain_file'] for nm, o in opts.items()}, label=a.label, images=len(rows),
               station=sum(r['src'] == 'station' for r in rows), archive=sum(r['src'] == 'archive' for r in rows),
               pairs=len(pairs), skipped=skipped, points_median=dict(targets=float(np.median([r['n_t'] for r in rows])),
                                                                     vfs=float(np.median([r['n_v'] for r in rows]))), by_option={})
    for nm in allopt:
        o = {}
        for sn in ('T', 'TV'):
            u = [r for r in rows if f'{nm}_{sn}_rot_px' in r]
            if not u:
                continue
            g = lambda k: np.array([r.get(k, np.nan) for r in u], float)          # noqa: E731
            s = dict(images=len(u), px_median={t: float(np.nanmedian(g(f'{nm}_{sn}_{t}_px'))) for t in ('raw', 'rot', 'six')},
                     px_median_targets={t: float(np.nanmedian(g(f'{nm}_{sn}_{t}_px_targets'))) for t in ('raw', 'rot', 'six')},
                     chi2r_median={t: float(np.nanmedian(g(f'{nm}_{sn}_{t}_chi2r'))) for t in ('raw', 'rot', 'six')})
            for t in ('rot', 'six'):
                s[f'{t}_w_median_mdeg'] = [float(np.nanmedian(g(f'{nm}_{sn}_{t}_w{c}'))) for c in 'xyz']
                s[f'{t}_w_robust_sd_mdeg'] = [robust_sd(g(f'{nm}_{sn}_{t}_w{c}')) for c in 'xyz']
                s[f'{t}_w_formal_sd_median_mdeg'] = [float(np.nanmedian(g(f'{nm}_{sn}_{t}_w{c}_sd'))) for c in 'xyz']
            s['six_shift_median_mm'] = [float(np.nanmedian(g(f'{nm}_{sn}_six_s{c}_mm'))) for c in 'xyz']
            s['six_shift_robust_sd_mm'] = [robust_sd(g(f'{nm}_{sn}_six_s{c}_mm')) for c in 'xyz']
            s['six_shift_formal_sd_median_mm'] = [float(np.nanmedian(g(f'{nm}_{sn}_six_s{c}_sd'))) for c in 'xyz']
            # shared (RSM) and per-eye parts of the rotation, from the pairs (T and sol trends removed per eye)
            sh = {}
            pp = [(L, R) for L, R in pairs if f'{nm}_{sn}_rot_wx' in L and f'{nm}_{sn}_rot_wx' in R]
            if len(pp) >= 20:
                for j, c in enumerate('xyz'):
                    k = f'{nm}_{sn}_rot_w{c}'
                    def detr(vals, Ts, sols):
                        A = np.c_[np.ones(len(vals)), np.nan_to_num(Ts, nan=-20.0) + 20.0, np.asarray(sols, float) / 1000.0]
                        cf_, *_ = np.linalg.lstsq(A, vals, rcond=None); return vals - A @ cf_
                    yL = np.array([L[k] for L, _ in pp]); yR = np.array([R[k] for _, R in pp])
                    Ts = np.array([np.nan if L['T'] is None else L['T'] for L, _ in pp], float); so = [L['sol'] for L, _ in pp]
                    yL, yR = detr(yL, Ts, so), detr(yR, Ts, so)
                    ok = (np.abs(yL - np.median(yL)) < 4 * max(robust_sd(yL), 1)) & (np.abs(yR - np.median(yR)) < 4 * max(robust_sd(yR), 1))
                    yL, yR = yL[ok], yR[ok]
                    cv = float(np.cov(yL, yR)[0, 1])
                    sh[c] = dict(n=int(ok.sum()), sd_L=float(np.std(yL)), sd_R=float(np.std(yR)), corr=float(np.corrcoef(yL, yR)[0, 1]),
                                 shared_mdeg=float(np.sqrt(max(cv, 0.0))),
                                 own_L_mdeg=float(np.sqrt(max(np.var(yL) - cv, 0.0))), own_R_mdeg=float(np.sqrt(max(np.var(yR) - cv, 0.0))))
            s['rsm_shared'] = sh
            bp = [p for p in prow if f'{nm}_body_chi2' in p and np.isfinite(p.get(f'{nm}_free_chi2', np.nan))]
            if bp and sn == 'TV':
                s['pair_body_vs_free'] = dict(pairs=len(bp), body_chi2_per_obs_median=float(np.median([p[f'{nm}_body_chi2'] / p[f'{nm}_body_m'] for p in bp])),
                                              free_chi2_per_obs_median=float(np.median([p[f'{nm}_free_chi2'] / p[f'{nm}_body_m'] for p in bp])))
            o[sn] = s
        # the pointing models of pointing_split, on the TV rotations, cross-validated over sols
        u = [r for r in rows if f'{nm}_TV_rot_wx' in r and 'ax' in r]
        if len(u) >= 30:
            y = np.concatenate([[r[f'{nm}_TV_rot_w{c}'] for c in 'xyz'] for r in u])
            gr = np.array([r['sol'] for r in u])
            mo = {}
            for mname in PS.MODELS:
                pr_, names_, r_in = PS.fit(u, y, mname)
                r_cv = PS.cross_validate(u, y, mname, gr)
                pred = y - r_cv
                pxs = []
                for ii, r in enumerate(u):
                    w = pred[3 * ii:3 * ii + 3]
                    if np.all(np.isfinite(w)):
                        X, uv, sg = r['_X']['TV']
                        e = r['_fns'][nm](X, w) - uv
                        pxs.append(float(np.sqrt(np.nanmean((e ** 2).sum(1)))))
                mo[mname] = dict(params=dict(zip(names_, np.round(pr_, 2).tolist())), rot_robust_sd_mdeg_cv=robust_sd(r_cv),
                                 px_median_cv=float(np.median(pxs)) if pxs else None)
            o['pointing_models_TV'] = mo
        res['by_option'][nm] = o
    # ---- write
    keys = sorted({k for r in rows for k in r if not k.startswith('_') and k not in ('ax', 'az', 'el')},
                  key=lambda k: (k not in ('stem', 'eye', 'sol', 'src', 'tag'), k))
    with open(out / 'per_image.csv', 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); wr.writeheader(); wr.writerows(rows)
    if prow:
        with open(out / 'pairs.csv', 'w', newline='', encoding='utf-8') as fh:
            ks = sorted({k for p in prow for k in p})
            wr = csv.DictWriter(fh, fieldnames=ks); wr.writeheader(); wr.writerows(prow)
    with open(out / 'obs_residuals.csv', 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(obsrows[0]) if obsrows else ['stem']); wr.writeheader(); wr.writerows(obsrows)
    json.dump(res, open(out / 'pointing_split_vf.json', 'w'), indent=1, default=float)
    L = ['# T6vf: pointing split with the VFs (full-res px; rotations in camera axes, mdeg)', '',
         f"{res['images']} images ({res['station']} station, {res['archive']} archive), {res['pairs']} L/R pairs; "
         f"median {res['points_median']['targets']:.0f} targets and {res['points_median']['vfs']:.0f} VFs per image.", '']
    for nm, o in res['by_option'].items():
        for sn in ('T', 'TV'):
            s = o.get(sn)
            if not s:
                continue
            L.append(f"**{nm}, {sn}** ({s['images']} images): px median raw {s['px_median']['raw']:.2f}, rotation fitted {s['px_median']['rot']:.2f}, "
                     f"pose fitted {s['px_median']['six']:.2f} (targets only: {s['px_median_targets']['six']:.2f}); rotation robust sd "
                     f"{np.round(s['rot_w_robust_sd_mdeg'], 1).tolist()} mdeg, formal sd {np.round(s['rot_w_formal_sd_median_mdeg'], 1).tolist()}; "
                     f"shift median {np.round(s['six_shift_median_mm'], 2).tolist()} mm, robust sd {np.round(s['six_shift_robust_sd_mm'], 2).tolist()}")
            if s.get('rsm_shared'):
                L.append('  RSM shared / own L / own R (mdeg): ' + ', '.join(f"{c} {v['shared_mdeg']:.1f} / {v['own_L_mdeg']:.1f} / {v['own_R_mdeg']:.1f} (n {v['n']})"
                                                                         for c, v in s['rsm_shared'].items()))
        L.append('')
    (out / 'pointing_split_vf.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    log('written', out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
