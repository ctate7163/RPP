"""EOD joint report: what the rover-frame adjustment of the end-of-drive stations sets, with jackknife 1-sigma.

  1. Navcam rig (NR <- NL) per station: baseline, translation (3 axes) and rotation against camera temperature and sol
     (y = a + b (T + 20) + c (sol - 1000) / 1000; and the same with a knee in sol), the -20 C values
  2. the baseline's temperature slope relative to the fiducials (the survey sets the scale), against the archive rig alpha
  3. pointing against temperature: the chain's camera-frame rates (qT) and the rig rotation slope, each turned into the
     principal-point motion that carries it (dcx = fx w_y, dcy = -fy w_x per C); roll cannot go into the pp
  4. the mast: W (rover side), P (axis point), h, the angle scale, G (axis tilt / az zero); NL and NR in the head frame
  5. the front Hazcams: the shared FL mount in RNAV and the FL -> FR rig; 17 Nov: the rear Hazcams the same way (RL
     mount, RL -> RR rig), when the joint ran with --rhaz-shared and the stations have rear Hazcam pairs
  6. (with jr_<RUN>_fxfy.json) per-station fx, fy and aspect against temperature and sol
usage: eod_report.py [WORK] [RUN]   -> eod_report.json, eod_report.txt, eod_report.png"""
import glob, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

WORK = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('EOD_WORK', '/home/claude/a1')
RUN = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('EOD_RUN', 'EOD')
MD = 180e3 / np.pi
FX = 2948.0                                   # Navcam fx (full-res px), for the pp conversion
LABEL_AXIS = np.array([804.97, 559.44])
MIN_DECK = 5                                  # station rigs with fewer deck observations are left out
CLIP = 3.5                                    # robust rejection: |r| > CLIP x 1.4826 MAD of the linear fit


def J(name):
    p = os.path.join(WORK, f'jr_{name}.json')
    return json.load(open(p)) if os.path.exists(p) else None


M = J(RUN)
if M is None:
    sys.exit(f'no jr_{RUN}.json in {WORK}')
JK = [j for j in (J(f'{RUN}_st{k}') for k in range(5)) if j] + [j for j in (J(f'{RUN}_jk{k}') for k in range(5)) if j]
ST_JK = [j for j in (J(f'{RUN}_st{k}') for k in range(5)) if j]


def jsd(get, runs=None):
    runs = JK if runs is None else runs
    vals = []
    for j in runs:
        try:
            vals.append(np.asarray(get(j), float))
        except (KeyError, TypeError, IndexError):
            pass
    if len(vals) < 2:
        return None
    A = np.array(vals); g = len(A)
    return np.sqrt((g - 1) / g * ((A - A.mean(0)) ** 2).sum(0))


def jsd_rot(get, runs=None):
    """jackknife sd (mdeg) of a rotation vector (mdeg) as small rotations from the main run's value (no wrap at pi)"""
    runs = JK if runs is None else runs
    try:
        R0 = Rot.from_rotvec(np.radians(np.asarray(get(M), float) / 1e3))
    except (KeyError, TypeError):
        return None
    vals = []
    for j in runs:
        try:
            vals.append((Rot.from_rotvec(np.radians(np.asarray(get(j), float) / 1e3)) * R0.inv()).as_rotvec() * MD)
        except (KeyError, TypeError):
            pass
    if len(vals) < 2:
        return None
    A = np.array(vals); g = len(A)
    return np.sqrt((g - 1) / g * ((A - A.mean(0)) ** 2).sum(0))


def rigs(m):
    out = []
    for k, v in m['nav_baselines'].items():
        if v.get('T') is None or 't_mm' not in v or v.get('deck_obs', 0) < MIN_DECK:
            continue
        out.append(dict(key=k, tag=k.split('/')[0], T=v['T'], sol=v.get('sol_median', np.median(v['sols'])), b=v['baseline_mm'],
                        t=np.array(v['t_mm']), C=np.array(v['C_R_in_L_mm']), rot=np.array(v['rig_rotvec_mdeg']), deck=v.get('deck_obs', 0)))
    return out


def design(T, sol, knee=None):
    cols = [np.ones_like(T), T + 20.0, (sol - 1000.0) / 1000.0]
    if knee is not None:
        cols.append(np.maximum(sol - knee, 0) / 1000.0)
    return np.c_[tuple(cols)]


def fit(T, sol, y, knee=None, keep=None):
    if keep is None:                              # robust: drop rigs off the linear fit by > CLIP x 1.4826 MAD, iterate
        keep = np.ones(len(y), bool)
        for _ in range(5):
            A0 = design(T[keep], sol[keep]); x0 = np.linalg.lstsq(A0, y[keep], rcond=None)[0]
            r0 = y - design(T, sol) @ x0; s0 = 1.4826 * np.median(np.abs(r0[keep])) + 1e-12
            k2 = np.abs(r0) < CLIP * s0
            if (k2 == keep).all(): break
            keep = k2
    T, sol, y = T[keep], sol[keep], y[keep]
    tags_all = TAGS
    TAGSk = [t for t, k in zip(tags_all, keep) if k]
    A = design(T, sol, knee)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ x; n, p = A.shape
    s2 = (r ** 2).sum() / max(n - p, 1)
    C = np.linalg.inv(A.T @ A) * s2
    # delete-one-station jackknife of the coefficients
    tags = sorted(set(TAGSk))
    xs = []
    for t in tags:
        k = np.array([tt != t for tt in TAGSk])
        if k.sum() > p + 1:
            xs.append(np.linalg.lstsq(A[k], y[k], rcond=None)[0])
    xs = np.array(xs); g = len(xs)
    jk = np.sqrt((g - 1) / g * ((xs - xs.mean(0)) ** 2).sum(0)) if g > 2 else np.full(p, np.nan)
    bic = n * np.log(max((r ** 2).sum() / n, 1e-30)) + p * np.log(n)
    rej = [t for t, k in zip(tags_all, keep) if not k]
    return dict(coef=x.tolist(), se=np.sqrt(np.diag(C)).tolist(), jk_se=jk.tolist(), rms=float(np.sqrt(np.mean(r ** 2))), n=int(n), bic=float(bic),
                rejected=rej), keep


R = rigs(M)
TAGS = [r['tag'] for r in R]
T = np.array([r['T'] for r in R]); SOL = np.array([r['sol'] for r in R], float)
out = dict(run=RUN, n_rigs=len(R), n_stations=len(set(TAGS)), T_range=[float(T.min()), float(T.max())], sol_range=[float(SOL.min()), float(SOL.max())],
           rms_px=M.get('rms_px'), names=['a (at -20 C, sol 1000)', 'b per C', 'c per 1000 sol', 'knee term per 1000 sol'])
Y = {'baseline_ppm': np.array([1e6 * (r['b'] / 423.6 - 1) for r in R]), 'baseline_mm': np.array([r['b'] for r in R])}
for i, ax in enumerate('xyz'):
    Y[f'C_R_{ax}_mm'] = np.array([r['C'][i] for r in R])
for i, ax in enumerate(('rx', 'ry', 'rz')):
    Y[f'rot_{ax}_mdeg'] = np.array([r['rot'][i] for r in R])
fits = {}
for k, y in Y.items():
    f0, k0 = fit(T, SOL, y)
    best = None
    for knee in range(300, 1801, 100):
        f1, _ = fit(T, SOL, y, knee, keep=k0)
        if best is None or f1['bic'] < best[1]['bic']:
            best = (knee, f1)
    f250, _ = fit(T, SOL, y, 250.0, keep=k0)        # the block_joint knee (pitch and yaw use it: Christian, 7 Nov)
    fits[k] = dict(linear=f0, knee=dict(knee_sol=best[0], **best[1]), knee_preferred=bool(best[1]['bic'] < f0['bic'] - 6),
                   knee250=dict(f250, early=f250['coef'][2], after=f250['coef'][2] + f250['coef'][3]))
out['rig_trends'] = fits
out['baseline_minus_20C_mm'] = dict(value=fits['baseline_mm']['linear']['coef'][0], jk_se=fits['baseline_mm']['linear']['jk_se'][0])
out['baseline_T_slope_ppm_per_C'] = dict(value=fits['baseline_ppm']['linear']['coef'][1], se=fits['baseline_ppm']['linear']['se'][1],
                                         jk_se=fits['baseline_ppm']['linear']['jk_se'][1])
arch = (M.get('vf') or {}).get('arch_rig')
if arch:
    out['archive_rig'] = arch
# ---- pointing against temperature -> principal point
ch = M.get('chain') or {}
pp = {}
if 'qT_mdeg_per_C' in ch:
    for e in 'LR':
        w = np.array(ch['qT_mdeg_per_C'][e]) / MD
        sd = jsd(lambda j: j['chain']['qT_mdeg_per_C'][e])
        pp[f'N{e}_chain'] = dict(qT_mdeg_per_C=(w * MD).tolist(), jk_sd=None if sd is None else sd.tolist(),
                                 dcx_px_per_C=float(FX * w[1]), dcy_px_per_C=float(-FX * w[0]), roll_mdeg_per_C=float(w[2] * MD))
wr = np.array([fits[f'rot_{a}_mdeg']['linear']['coef'][1] for a in ('rx', 'ry', 'rz')]) / MD
pp['NR_rel_NL_rig'] = dict(rig_rot_slope_mdeg_per_C=(wr * MD).tolist(),
                           jk_se=[fits[f'rot_{a}_mdeg']['linear']['jk_se'][1] for a in ('rx', 'ry', 'rz')],
                           dcx_px_per_C=float(FX * wr[1]), dcy_px_per_C=float(-FX * wr[0]), roll_mdeg_per_C=float(wr[2] * MD))
out['pointing_T'] = pp
out['nav_form'] = M.get('nav_form') or {'form': 'pp_T'}      # 17 Nov
# ---- the mast
mast = {}
for k in ('W_mdeg', 'P_xy_mm', 'P_minus_label_axis_mm', 'h_mm', 'c_L_mm', 'c_R_mm', 'G_pos_mdeg', 'y_L_mm', 'y_R_mm'):
    if k in ch:
        sd = (jsd_rot if k in ('W_mdeg', 'G_pos_mdeg') else jsd)(lambda j, k=k: j['chain'][k])
        mast[k] = dict(value=ch[k], jk_sd=None if sd is None else np.atleast_1d(sd).tolist())
if 'angle_scale_ppm' in ch:
    sd = jsd(lambda j: [j['chain']['angle_scale_ppm']['az'], j['chain']['angle_scale_ppm']['el']])
    mast['angle_scale_ppm'] = dict(value=ch['angle_scale_ppm'], jk_sd=None if sd is None else sd.tolist())
for e in 'LR':
    q = ch.get(f'Q_{e}_mdeg')
    if q:
        v = next(iter(q.values()))
        sd = jsd_rot(lambda j: next(iter(j['chain'][f'Q_{e}_mdeg'].values())))
        mast[f'Q_{e}_mdeg (N{e} in the head frame)'] = dict(value=v, jk_sd=None if sd is None else sd.tolist())
out['mast'] = mast
# ---- front Hazcams; 17 Nov: the rear Hazcams the same way (the mount, cam <- RNAV, carries them to the fiducial frame)
def haz_mount(m, mk, ref, sens):
    q = np.array(m[mk]['pose']); Rr = Rot.from_quat(q[:4] / np.linalg.norm(q[:4])).as_matrix(); t = q[4:7]
    d = {f'C_{ref}_mm': (-Rr.T @ t * 1e3).tolist(), f'R_{ref}_rotvec_mdeg': (Rot.from_matrix(Rr).as_rotvec() * MD).tolist()}
    if m[mk].get('rig') is not None:
        rg = np.array(m[mk]['rig']); Rg = Rot.from_quat(rg[:4] / np.linalg.norm(rg[:4]))
        d.update(baseline_mm=float(np.linalg.norm(rg[4:7]) * 1e3), rig_rotvec_mdeg=(Rg.as_rotvec() * MD).tolist(),
                 **{f'C_{sens}_in_{ref}_mm': (-Rg.as_matrix().T @ rg[4:7] * 1e3).tolist()})
    return d


for mk, ref, sens, ok in (('fhaz_mount', 'FL', 'FR', 'fhaz'), ('rhaz_mount', 'RL', 'RR', 'rhaz')):
    if M.get(mk):
        v = haz_mount(M, mk, ref, sens)
        out[ok] = {k: dict(value=x, jk_sd=None if jsd(lambda j, k=k, mk=mk, ref=ref, sens=sens: haz_mount(j, mk, ref, sens)[k]) is None
                           else np.atleast_1d(jsd(lambda j, k=k, mk=mk, ref=ref, sens=sens: haz_mount(j, mk, ref, sens)[k])).tolist())
                   for k, x in v.items()}
        out[ok]['n_stations'] = dict(value=len({r['tag'] for r in (M.get(ok + '_rigs') or {}).values()}), jk_sd=None)
# ---- deck, VFs
out['deck_points_minus_survey_mm'] = M.get('deck_points_minus_survey_mm')
out['survey_sigma_mm'] = M.get('survey_sigma_mm')
if M.get('vf'):
    out['vf_arch_res'] = M['vf'].get('arch_res_native_px')
# ---- datum variants
var = {}
for nm in ('frontdatum', 'noAFT1', 'nochainscale', 'fxfy', 'fxfy_haz', 'cxrig', 'ppT', 'pilot'):     # 16 Nov: fxfy, fxfy_haz; 17 Nov: cxrig, ppT (the other Navcam form)
    j = J(f'{RUN}_{nm}')
    if j:
        rr = rigs(j); TT = np.array([r['T'] for r in rr]); SS = np.array([r['sol'] for r in rr], float)
        TAGS_ = TAGS; TAGS = [r['tag'] for r in rr]
        f, _ = fit(TT, SS, np.array([r['b'] for r in rr]))
        TAGS = TAGS_
        var[nm] = dict(baseline_minus_20C_mm=f['coef'][0], baseline_T_slope_ppm_per_C=1e6 * f['coef'][1] / 423.6,
                       P_xy_mm=(j.get('chain') or {}).get('P_xy_mm'), angle_scale_ppm=(j.get('chain') or {}).get('angle_scale_ppm'))
        # 17 Nov: the rig rotation's temperature slopes (pitch, yaw, roll about NL's x, y, z; mdeg/C) and the cost, to
        # compare a variant with the main run (cxrig: the stereo cx(T) left to the rigs - its yaw slope takes it)
        R_ = np.array([r['rot'] for r in rr])
        var[nm]['rig_rot_T_slope_mdeg_per_C'] = [float(fit(TT, SS, R_[:, i])[0]['coef'][1]) for i in range(3)]
        var[nm]['cost'] = j.get('cost'); var[nm]['cost_total'] = float(sum((j.get('cost') or {}).values()))
        var[nm]['cost_total_minus_main'] = var[nm]['cost_total'] - float(sum((M.get('cost') or {}).values()))
out['variants'] = var
# ---- intrinsics diagnostic
# 16 Nov: also the front Hazcams with their fx, fy free per station (ALL_fxfy_haz: is the Hazcam law's aspect of
# +1100 to +1400 ppm real, against the deck-anchored Navcam?)
for var_, eyes_, key_out in (('fxfy', ('NL', 'NR'), 'intrinsics_fxfy'), ('fxfy_haz', ('FL', 'FR', 'RL', 'RR'), 'intrinsics_fxfy_haz')):
    fx = J(f'{RUN}_{var_}')
    if not (fx and fx.get('cam_fxfy')):
        continue
    rows = []
    for k, v in fx['cam_fxfy'].items():
        tag, key = k.split('/', 1)
        nb = [r for r in rigs(fx) if r['tag'] == tag]
        if not nb:
            continue
        rows.append(dict(eye=key[:2], T=nb[0]['T'], sol=nb[0]['sol'], **v))
    dia = {}
    for eye in eyes_:
        rr = [r for r in rows if r['eye'] == eye]
        if len(rr) < 5:
            continue
        TT = np.array([r['T'] for r in rr]); SS = np.array([r['sol'] for r in rr], float)
        TAGS_ = TAGS; TAGS = [str(i) for i in range(len(rr))]
        dia[eye] = {q: fit(TT, SS, np.array([r[q] for r in rr]))[0] for q in ('dfx_ppm', 'dfy_ppm', 'aspect_ppm')}
        TAGS = TAGS_
    out[key_out] = dict(per_camera=rows, trends=dia)
json.dump(out, open(os.path.join(WORK, 'eod_report.json'), 'w'), indent=1, default=float)

# ---- text
L = []
p = L.append
p(f"EOD joint {RUN}: {out['n_stations']} stations, {out['n_rigs']} Navcam rigs, T {out['T_range'][0]:.1f}..{out['T_range'][1]:.1f} C, sols {out['sol_range'][0]:.0f}..{out['sol_range'][1]:.0f}")
p(f"rms px: {json.dumps({k: round(v, 3) for k, v in (out['rms_px'] or {}).items() if isinstance(v, float)})}")
_nf = M.get('nav_form') or {}
if _nf.get('form') == 'rig_T':                    # 17 Nov: the rig_T Navcam form
    p(f"Navcam form rig_T: the law's pp(T) taken out of the cameras ({_nf.get('station_cameras_shifted')} station cameras, largest "
      f"{_nf.get('largest_shift_px', 0):.2f} px; slopes {_nf.get('law_pp_slopes_px_per_C')} px/C) - the rig rotation slopes below "
      f"are the whole stereo temperature change, the chain's qT the common pointing")
else:
    p("Navcam form pp_T: the cameras as the blocks made them (the law's pp(T) in them) - the rig slopes below are on top of it")
b = out['baseline_minus_20C_mm']; s = out['baseline_T_slope_ppm_per_C']
p(f"Navcam baseline at -20 C (sol 1000): {b['value']:.3f} +- {b['jk_se']:.3f} mm; temperature slope {s['value']:+.1f} +- {s['jk_se']:.1f} ppm/C (fit se {s['se']:.1f})")
if arch:
    p(f"  archive rig (VF frames): {arch['baseline_mm_at_m15C']:.3f} mm at -15 C, alpha {arch['alpha_ppm_per_C']:+.1f} ppm/C")
p("rig trends (a at -20 C & sol 1000; b per C; c per 1000 sol) [delete-one-station se]; knee when BIC better by > 6:")
for k, f in fits.items():
    l = f['linear']
    s_ = f"  {k:14s} a {l['coef'][0]:+9.3f} [{l['jk_se'][0]:.3f}]  b {l['coef'][1]:+8.4f} [{l['jk_se'][1]:.4f}]  c {l['coef'][2]:+8.3f} [{l['jk_se'][2]:.3f}]  rms {l['rms']:.3f}"
    if l['rejected']:
        s_ += f"  (left out: {','.join(l['rejected'])})"
    if k in ('rot_rx_mdeg', 'rot_ry_mdeg'):
        kk = f['knee250']; s_ += f"  | knee 250 (model): {kk['after']:+.3f}/1000 sol after, {kk['early']:+.2f} before ({kk['n']} rigs, rms {kk['rms']:.3f})"
    elif f['knee_preferred']:
        kk = f['knee']; s_ += f"  | knee at sol {kk['knee_sol']}: c {kk['coef'][2]:+.3f}, after {kk['coef'][2] + kk['coef'][3]:+.3f}"
    p(s_)
p("pointing against temperature -> principal point (full-res px per C):")
for k, v in pp.items():
    p(f"  {k}: dcx {v['dcx_px_per_C']:+.4f}, dcy {v['dcy_px_per_C']:+.4f} px/C; roll {v['roll_mdeg_per_C']:+.4f} mdeg/C"
      + (f"  (qT {np.round(v['qT_mdeg_per_C'], 4).tolist()} +- {np.round(v['jk_sd'], 4).tolist() if v.get('jk_sd') else None} mdeg/C)" if 'qT_mdeg_per_C' in v else
         f"  (rig slope {np.round(v['rig_rot_slope_mdeg_per_C'], 4).tolist()} +- {np.round(v['jk_se'], 4).tolist()} mdeg/C)"))
p("mast (value +- jackknife sd; rotations: sd as small rotations; h_y and c_y are one quantity, see y_L, y_R):")
for k, v in mast.items():
    p(f"  {k}: {json.dumps(v['value'] if not isinstance(v['value'], list) else np.round(v['value'], 3).tolist())} +- {None if v['jk_sd'] is None else np.round(v['jk_sd'], 3).tolist()}")
for ok, title in (('fhaz', 'front Hazcams'), ('rhaz', 'rear Hazcams')):
    if ok in out:
        p(f"{title} (one body-fixed mount, cam <- RNAV; value +- jackknife sd):")
        for k, v in out[ok].items():
            p(f"  {k}: {np.round(v['value'], 3).tolist()} +- {None if v['jk_sd'] is None else np.round(v['jk_sd'], 3).tolist()}")
p(f"deck points minus survey (mm): {json.dumps(out['deck_points_minus_survey_mm'])}")
for k, v in var.items():
    p(f"variant {k}: baseline {v['baseline_minus_20C_mm']:.3f} mm at -20 C, slope {v['baseline_T_slope_ppm_per_C']:+.1f} ppm/C, P {v['P_xy_mm']}, angle scale {v['angle_scale_ppm']}; "
      f"rig rotation T slopes {np.round(v['rig_rot_T_slope_mdeg_per_C'], 3).tolist()} mdeg/C; cost {v['cost_total']:.1f} ({v['cost_total_minus_main']:+.1f} against {RUN})")
for key_out in ('intrinsics_fxfy', 'intrinsics_fxfy_haz'):       # 16 Nov: the front Hazcams too (ALL_fxfy_haz)
    for eye, d in (out.get(key_out) or {}).get('trends', {}).items():
        p(f"{eye} per-station: " + '; '.join(f"{q} a {f['coef'][0]:+.0f} [{f['jk_se'][0]:.0f}] b {f['coef'][1]:+.1f}/C c {f['coef'][2]:+.0f}/1000 sol (rms {f['rms']:.0f}, {f['n']} cameras)" for q, f in d.items()))
open(os.path.join(WORK, 'eod_report.txt'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))

# ---- figure (2 x 2)
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
sc = ax[0, 0].scatter(T, Y['baseline_mm'], c=SOL, cmap='viridis', s=28)
tt = np.linspace(T.min(), T.max(), 20); l = fits['baseline_mm']['linear']['coef']
ax[0, 0].plot(tt, l[0] + l[1] * (tt + 20), 'k-', lw=1, label=f"{l[0]:.3f} mm at -20 C, {out['baseline_T_slope_ppm_per_C']['value']:+.1f} ppm/C (at sol 1000)")
ax[0, 0].set_xlabel('Navcam temperature (C)'); ax[0, 0].set_ylabel('station rig baseline (mm)'); ax[0, 0].legend(fontsize=8)
plt.colorbar(sc, ax=ax[0, 0], label='sol')
for i, (a_, c_) in enumerate((('rx', 'C0'), ('ry', 'C1'), ('rz', 'C2'))):
    l = fits[f'rot_{a_}_mdeg']['linear']['coef']
    y = Y[f'rot_{a_}_mdeg'] - l[1] * (T + 20)
    ax[0, 1].plot(SOL, y - l[0], 'o', color=c_, ms=4, label=f"{a_}: {l[2]:+.2f} mdeg/1000 sol, {l[1]:+.3f} mdeg/C")
ax[0, 1].set_xlabel('sol'); ax[0, 1].set_ylabel('rig rotation - mean, temperature removed (mdeg)'); ax[0, 1].legend(fontsize=8)
for i, (a_, c_) in enumerate((('x', 'C0'), ('y', 'C1'), ('z', 'C2'))):
    yy = Y[f'C_R_{a_}_mm']
    ax[1, 0].plot(T, yy - yy.mean(), 'o', color=c_, ms=4, label=f"C_R,{a_} - {yy.mean():.2f} mm")
ax[1, 0].set_xlabel('Navcam temperature (C)'); ax[1, 0].set_ylabel('NR centre in the NL frame - mean (mm)'); ax[1, 0].legend(fontsize=8)
d = out['deck_points_minus_survey_mm'] or {}
ks = sorted(d)
for i, a_ in enumerate('xyz'):
    ax[1, 1].bar(np.arange(len(ks)) + (i - 1) * 0.25, [d[k][i] for k in ks], 0.25, label=a_)
ax[1, 1].set_xticks(range(len(ks))); ax[1, 1].set_xticklabels(ks, rotation=30); ax[1, 1].axhline(0, color='k', lw=0.5)
ax[1, 1].set_ylabel('deck point - survey (mm)'); ax[1, 1].legend(fontsize=8)
try:
    sys.path.insert(0, os.path.join(os.environ.get('MPPP_HOME', '/home/claude/MPPP'), 'src'))
    from mppp.calib.constrain import panel_letters
    panel_letters(ax.ravel())
except Exception:
    for a_, c_ in zip(ax.ravel(), 'abcd'):
        a_.set_title(f'({c_})', loc='left')
fig.suptitle(f'EOD joint {RUN}: {out["n_stations"]} stations, Navcam rig against temperature and sol')
fig.tight_layout(); fig.savefig(os.path.join(WORK, 'eod_report.png'), dpi=110)
