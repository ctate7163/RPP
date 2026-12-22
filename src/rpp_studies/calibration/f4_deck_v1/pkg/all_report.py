"""The Navcam station rigs of a deck_joint run over the whole mission: the rig trend law and the baseline (13 Nov 2026).

Christian, 13 Nov 2026: "do a joint of these and the early ones, constrain a new ncam baseline, rig mast transform, and
trend law."  The mast transform is deck_joint_model.py's file; this script gives the other two from the same joint.

Each station rig R_i (NR <- NL) and its translation come from the joint (jr_<RUN>.json, "nav_baselines").  Angles: the
rotation vector of R_i R_ref^T in mdeg about x, y, z of NR = pitch, yaw, roll; R_ref is the block joint's rig file
(NAVJOINT\\M2020_N_rig.json; the first station's rig when that file is not found).  Symbols:
    theta(sol) = a + r_before min(sol, s_k) + r_after max(sol - s_k, 0)      [+ c (T + 20 degC) for yaw; every angle in
                                                                               the rig_T Navcam form (17 Nov)]
      a         angle at sol 0 (mdeg, relative to R_ref)
      s_k       knee sol: 250 (the law in use), and the sol that fits best (scan, both sides with 5 or more stations)
      r_before  rate before the knee, r_after after it (mdeg / 1000 sol)
      c         the angle against the Navcam temperature T (mdeg / degC): yaw only in the pp_T form (the cameras keep the
                law's pp(T)); pitch, yaw and roll in the rig_T form (joint_ba --nav-pp-T off, 17 Nov: the whole stereo
                temperature change is on the rig - Christian: "fit the roll pitch and yaw change with sol and temperature")
    b(sol, T) = b0 + s sol + k (T + 20 degC)      baseline NL-NR (mm); s in micrometres / 100 sol, k in micrometres / degC
Fits: least squares; rigs beyond 3.5 robust sd of the knee-250 fit are left out of every fit of that angle (open
markers).  Errors: delete-one-station jackknife.  A free knee is called preferred when its BIC is lower by more than 6.

usage: all_report.py JR_JSON OUT_PREFIX [MIN_DECK_OBS=5]
   -> OUT_PREFIX.txt, .json (the candidate law and every station row), _angles.png, _baseline.png
"""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KNOT, T0 = 250.0, -20.0
BLOCK = {'pitch': (24.8e-3, 5.5e-3), 'yaw': (-28.5e-3, 3.96e-3), 'roll': (-13.4e-3, -5.15e-3)}   # block joint, mdeg / sol (12 Nov knee fit)
IN_USE_BASELINE_MM = 423.53
IDX = {'pitch': 0, 'yaw': 1, 'roll': 2}


def design(sol, T, knee, with_T):
    cols = [np.ones_like(sol)]
    cols += [sol] if knee is None else [np.minimum(sol, knee), np.maximum(sol - knee, 0.0)]
    if with_T:
        cols.append(T - T0)
    return np.c_[tuple(cols)]


def lsq(A, y):
    x = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ x
    n, p = A.shape
    xs = np.array([np.linalg.lstsq(np.delete(A, i, 0), np.delete(y, i), rcond=None)[0] for i in range(n)]) if n > p + 2 else None
    jk = np.sqrt((n - 1) / n * ((xs - xs.mean(0)) ** 2).sum(0)) if xs is not None else np.full(p, np.nan)
    return dict(x=x, jk=jk, sd=float(np.sqrt(r @ r / max(n - p, 1))), bic=float(n * np.log(max(r @ r / n, 1e-30)) + p * np.log(n)), n=int(n), r=r)


def keep_mask(A, y, clip=3.5):
    keep = np.ones(len(y), bool)
    for _ in range(6):
        x = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        r = y - A @ x
        s0 = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        k2 = np.abs(r) < clip * s0
        if (k2 == keep).all() or k2.sum() <= A.shape[1] + 2:
            break
        keep = k2
    return keep


def knee_fit(sol, T, y, knee, with_T):
    f = lsq(design(sol, T, knee, with_T), y)
    return dict(knee_sol=float(knee), a_mdeg=float(f['x'][0]), rate_before=float(1e3 * f['x'][1]), se_before=float(1e3 * f['jk'][1]),
                rate_after=float(1e3 * f['x'][2]), se_after=float(1e3 * f['jk'][2]),
                knee_z=float((f['x'][1] - f['x'][2]) / max(np.hypot(f['jk'][1], f['jk'][2]), 1e-12)),
                per_degC=float(f['x'][3]) if with_T else None, se_per_degC=float(f['jk'][3]) if with_T else None,
                sd_mdeg=f['sd'], bic=f['bic'], n=f['n']), f


def main(jr_path, out, min_deck=5):
    jr = json.load(open(jr_path))
    rows = []
    for k, v in jr['nav_baselines'].items():
        if v.get('T') is None or 'rig_rotvec_mdeg' not in v or v.get('deck_obs', 0) < min_deck:
            continue
        rows.append(dict(tag=k.split('/')[0], sol=float(v.get('sol_median', np.median(v['sols']))), T=float(v['T']),
                         rot=np.asarray(v['rig_rotvec_mdeg'], float), b=float(v['baseline_mm']), deck=int(v.get('deck_obs', 0))))
    rows.sort(key=lambda r: r['sol'])
    if len(rows) < 12:
        print(f'only {len(rows)} station rigs with {min_deck} or more deck observations: no fit'); return 1
    nav = os.environ.get('NAVJOINT', '')
    ref = 'the first station rig'
    block = dict(BLOCK)
    try:
        rig = json.load(open(os.path.join(nav, 'M2020_N_rig.json')))
        R_ref = np.asarray(rig['R_sensor_from_ref'], float); ref = 'M2020_N_rig.json of NAVJOINT'
        d = rig.get('drift') or {}
        if d.get('pitch_mdeg_per_sol') is not None:
            block['pitch'] = (d.get('pitch_early_mdeg_per_sol', d['pitch_mdeg_per_sol']), d['pitch_mdeg_per_sol'])
    except (OSError, ValueError, KeyError):
        R_ref = Rot.from_rotvec(np.radians(1e-3 * rows[0]['rot'])).as_matrix()
    sol = np.array([r['sol'] for r in rows]); T = np.array([r['T'] for r in rows]); b = np.array([r['b'] for r in rows])
    nf = jr.get('nav_form') or {}
    form = nf.get('form') or ('rig_T' if (jr.get('args') or {}).get('nav_pp_T') == 'off' else 'pp_T')
    ang = np.array([np.degrees(Rot.from_matrix(Rot.from_rotvec(np.radians(1e-3 * r['rot'])).as_matrix() @ R_ref.T).as_rotvec()) * 1e3
                    for r in rows])
    res = {'source': jr_path, 'reference_rotation': ref, 'stations': len(rows), 'sol_range': [float(sol.min()), float(sol.max())],
           'T_range_degC': [float(T.min()), float(T.max())], 'rms_px': jr.get('rms_px'), 'units': 'rates in mdeg / 1000 sol; angles in mdeg',
           'errors': 'delete-one-station jackknife', 'angles': {}, 'law_candidate': {}, 'form': form, 'T0_degC': T0,
           'law_pp_slopes_px_per_C': nf.get('law_pp_slopes_px_per_C'),
           'rows': [dict(tag=r['tag'], sol=r['sol'], T=r['T'], baseline_mm=r['b'], deck_obs=r['deck'], pitch_mdeg=float(a[0]),
                         yaw_mdeg=float(a[1]), roll_mdeg=float(a[2])) for r, a in zip(rows, ang)]}
    L = [f'deck_joint station rigs against sol: {len(rows)} stations, sols {sol.min():.0f}-{sol.max():.0f}, Navcam temperature '
         f'{T.min():.0f} to {T.max():.0f} degC', f'angles relative to {ref}; rates in mdeg / 1000 sol; errors: delete-one-station jackknife']
    if form == 'rig_T':                               # 17 Nov
        sl = nf.get('law_pp_slopes_px_per_C') or {}
        fx = 2948.0
        eq = ''
        if sl.get('L') and sl.get('R'):
            eq = (f"; the law's pp(T) as a stereo rotation: pitch {-(sl['R'][1] - sl['L'][1]) / fx * 180e3 / np.pi:+.3f}, "
                  f"yaw {(sl['R'][0] - sl['L'][0]) / fx * 180e3 / np.pi:+.3f} mdeg/degC (fx {fx:g} px)")
        L.append(f"Navcam form rig_T: the law's pp(T) out of the cameras - every angle is fitted against T{eq}")
    else:
        L.append("Navcam form pp_T: the cameras keep the law's pp(T) - yaw alone is fitted against T (on top of the law)")
    L.append('')
    knees = [k for k in np.arange(40.0, 1801.0, 10.0) if (sol < k).sum() >= 5 and (sol >= k).sum() >= 5]
    fig, axs = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey='row')
    ss = np.linspace(0, sol.max() * 1.02, 400)
    for j, name in enumerate(('pitch', 'yaw', 'roll')):
        y_all = ang[:, IDX[name]]
        wT = name == 'yaw' or form == 'rig_T'           # 17 Nov: every angle against T in the rig_T form
        two = (sol < KNOT).sum() >= 5 and (sol >= KNOT).sum() >= 5
        keep = keep_mask(design(sol, T, KNOT if two else None, wT), y_all)
        s, t, y = sol[keep], T[keep], y_all[keep]
        lin = lsq(design(s, t, None, wT), y)
        e = {'n': int(keep.sum()), 'left_out': [rows[i]['tag'] for i in np.where(~keep)[0]],
             'linear': dict(a_mdeg=float(lin['x'][0]), rate=float(1e3 * lin['x'][1]), se=float(1e3 * lin['jk'][1]), sd_mdeg=lin['sd'], bic=lin['bic'],
                            per_degC=float(lin['x'][2]) if wT else None, se_per_degC=float(lin['jk'][2]) if wT else None)}
        k250 = free = None
        if two:
            k250, f250 = knee_fit(s, t, y, KNOT, wT); e['knee250'] = k250
        if knees:
            best = min(knees, key=lambda k: lsq(design(s, t, k, wT), y)['bic'])
            free, ffree = knee_fit(s, t, y, best, wT)
            free['bic'] += np.log(len(y))                      # the knee sol is one more parameter
            e['knee_free'] = free
            e['knee_free_preferred_over_250'] = bool(k250 is not None and free['bic'] < k250['bic'] - 6)
        bl = block[name]
        e['block_joint'] = dict(rate_before=1e3 * bl[0], rate_after=1e3 * bl[1], knee_sol=KNOT)
        if k250:
            e['z_before_vs_block'] = float((k250['rate_before'] - 1e3 * bl[0]) / max(k250['se_before'], 1e-9))
            e['z_after_vs_block'] = float((k250['rate_after'] - 1e3 * bl[1]) / max(k250['se_after'], 1e-9))
        res['angles'][name] = e
        use = k250 or free
        res['law_candidate'][name] = (dict(form='a + r_before min(sol, knee) + r_after max(sol - knee, 0)', **{k: use[k] for k in
                                      ('knee_sol', 'a_mdeg', 'rate_before', 'se_before', 'rate_after', 'se_after', 'per_degC', 'se_per_degC',
                                       'sd_mdeg', 'n')})
                                      if use else dict(form='a + r sol', **e['linear']))
        cT = (use or {}).get('per_degC') or 0.0
        a0 = use['a_mdeg'] if use else e['linear']['a_mdeg']
        yy = y_all - a0 - cT * (T - T0)
        ax = axs[0][j]
        ax.plot(sol[keep], yy[keep], 'o', color='0.25', ms=4, label=f'station rig ({keep.sum()})')
        if (~keep).any():
            ax.plot(sol[~keep], yy[~keep], 'o', mfc='none', mec='0.25', ms=4, label='left out of the fits')
        model = lambda q, f: 1e-3 * (f['rate_before'] * np.minimum(q, f['knee_sol']) + f['rate_after'] * np.maximum(q - f['knee_sol'], 0))
        if k250:
            ax.plot(ss, model(ss, k250), '-', color='tab:red', lw=2,
                    label=f"knee 250: {k250['rate_before']:+.1f} ± {k250['se_before']:.1f} before, {k250['rate_after']:+.1f} ± {k250['se_after']:.1f} after")
        if free:
            ax.plot(ss, model(ss, free) + free['a_mdeg'] - a0, '--', color='tab:orange', lw=1.6,
                    label=f"knee free, sol {free['knee_sol']:.0f}: {free['rate_before']:+.1f} ± {free['se_before']:.1f}, {free['rate_after']:+.1f} ± {free['se_after']:.1f}")
        ax.plot(ss, bl[1] * np.maximum(ss - KNOT, 0) + bl[0] * np.minimum(ss, KNOT), ':', color='tab:green', lw=2,
                label=f'block joint: {1e3 * bl[0]:+.1f} before, {1e3 * bl[1]:+.1f} after sol 250')
        ax.axvline(KNOT, color='0.5', ls=':', lw=0.8); ax.axhline(0, color='0.7', lw=0.6)
        ax.set_title(f"{name}: sd about the knee-250 fit {use['sd_mdeg'] if use else lin['sd']:.2f} mdeg" + (f"; {cT:+.2f} mdeg/°C removed" if wT else ''), fontsize=10, loc='left')
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax2 = axs[1][j]
        if k250:
            r250 = yy - model(sol, k250)
            ax2.plot(sol[keep], r250[keep], 'o', color='tab:red', ms=4, label=f"minus the knee-250 fit, sd {k250['sd_mdeg']:.2f} mdeg")
        rb = yy - (bl[1] * np.maximum(sol - KNOT, 0) + bl[0] * np.minimum(sol, KNOT)); rb = rb - np.mean(rb[keep])
        ax2.plot(sol[keep], rb[keep], 'x', color='tab:green', ms=5, label=f'minus the block joint law (mean removed), sd {rb[keep].std(ddof=1):.2f} mdeg')
        ax2.axhline(0, color='0.5'); ax2.axvline(KNOT, color='0.5', ls=':', lw=0.8); ax2.grid(alpha=0.3); ax2.legend(fontsize=7); ax2.set_xlabel('sol')
        ax2.set_title(f'{name}: residual', fontsize=10, loc='left')
        L.append(f"{name:5s} (n {keep.sum()}): linear {e['linear']['rate']:+.1f} ± {e['linear']['se']:.1f}, sd {e['linear']['sd_mdeg']:.2f} mdeg"
                 + (f"; knee 250: {k250['rate_before']:+.1f} ± {k250['se_before']:.1f} before, {k250['rate_after']:+.1f} ± {k250['se_after']:.1f} after, "
                    f"knee z {k250['knee_z']:+.1f}, sd {k250['sd_mdeg']:.2f}" if k250 else '')
                 + (f"; knee free at sol {free['knee_sol']:.0f}: {free['rate_before']:+.1f} ± {free['se_before']:.1f}, {free['rate_after']:+.1f} ± {free['se_after']:.1f}, "
                    f"sd {free['sd_mdeg']:.2f}" + (' (preferred over 250)' if e.get('knee_free_preferred_over_250') else ' (not preferred over 250)' if k250 else '') if free else '')
                 + (f"; T {use['per_degC']:+.3f} ± {use['se_per_degC']:.3f} mdeg/degC (knee-250 fit)" if (wT and use and use.get('per_degC') is not None) else '')
                 + (f"; T {e['linear']['per_degC']:+.3f} ± {e['linear']['se_per_degC']:.3f} mdeg/degC (linear fit)" if wT else '')
                 + f"; block joint {1e3 * bl[0]:+.1f} / {1e3 * bl[1]:+.1f}"
                 + (f" (z {e['z_before_vs_block']:+.1f} before, {e['z_after_vs_block']:+.1f} after)" if k250 else ''))
    axs[0][0].set_ylabel('rig angle relative to sol 0 (mdeg)'); axs[1][0].set_ylabel('residual (mdeg)')
    fig.suptitle(f'deck_joint station rigs over the mission: {len(rows)} stations, sols {sol.min():.0f}-{sol.max():.0f} '
                 f'(fiducials + vicarious fiducials + mast chain)', fontsize=11)
    fig.tight_layout(); fig.savefig(out + '_angles.png', dpi=140); plt.close(fig)
    # ---- baseline
    A = np.c_[np.ones_like(sol), sol, T - T0]
    keep = keep_mask(A, b)
    f = lsq(A[keep], b[keep]); f0 = lsq(np.ones((keep.sum(), 1)), b[keep])
    B = dict(b0_mm=float(f['x'][0]), se_b0_um=float(1e3 * f['jk'][0]), um_per_100sol=float(1e5 * f['x'][1]), se_um_per_100sol=float(1e5 * f['jk'][1]),
             um_per_degC=float(1e3 * f['x'][2]), se_um_per_degC=float(1e3 * f['jk'][2]),
             ppm_per_degC=float(1e6 * f['x'][2] / f['x'][0]), se_ppm_per_degC=float(1e6 * f['jk'][2] / f['x'][0]), sd_um=1e3 * f['sd'], n=int(keep.sum()),
             mean_mm=float(f0['x'][0]), se_mean_um=float(1e3 * f0['jk'][0]), left_out=[rows[i]['tag'] for i in np.where(~keep)[0]],
             in_use_mm=IN_USE_BASELINE_MM, mean_minus_in_use_um=float(1e3 * (f0['x'][0] - IN_USE_BASELINE_MM)),
             z_mean_vs_in_use=float((f0['x'][0] - IN_USE_BASELINE_MM) / max(f0['jk'][0], 1e-12)),
             note='b0 is the baseline at sol 0 and -20 degC of the fit with both slopes; mean is the plain mean. The scale comes from the deck survey.')
    res['baseline'] = B; res['law_candidate']['baseline'] = {k: B[k] for k in ('mean_mm', 'se_mean_um', 'b0_mm', 'se_b0_um', 'um_per_100sol',
                                                             'se_um_per_100sol', 'um_per_degC', 'se_um_per_degC', 'n')}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    a1.plot(sol[keep], (b - f['x'][2] * (T - T0))[keep], 'o', color='0.25', ms=4, label=f'station baseline at {T0:.0f} °C ({keep.sum()})')
    a1.plot(ss, f['x'][0] + f['x'][1] * ss, '-', color='tab:red', label=f"fit: {B['b0_mm']:.3f} mm at sol 0, {B['um_per_100sol']:+.1f} ± {B['se_um_per_100sol']:.1f} µm / 100 sol")
    a2.plot(T[keep], (b - f['x'][1] * sol)[keep], 'o', color='0.25', ms=4, label='station baseline at sol 0')
    tt = np.linspace(T.min() - 1, T.max() + 1, 50)
    a2.plot(tt, f['x'][0] + f['x'][2] * (tt - T0), '-', color='tab:red', label=f"fit: {B['um_per_degC']:+.1f} ± {B['se_um_per_degC']:.1f} µm / °C ({B['ppm_per_degC']:+.1f} ± {B['se_ppm_per_degC']:.1f} ppm / °C)")
    for a in (a1, a2):
        a.axhline(IN_USE_BASELINE_MM, color='tab:green', ls='--', label=f'in use: {IN_USE_BASELINE_MM} mm'); a.grid(alpha=0.3); a.legend(fontsize=8)
    if (~keep).any():
        a1.plot(sol[~keep], (b - f['x'][2] * (T - T0))[~keep], 'o', mfc='none', mec='0.25', ms=4)
    lo, hi = b[keep].min(), b[keep].max(); a1.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    a1.set_xlabel('sol'); a2.set_xlabel('Navcam temperature (°C)'); a1.set_ylabel('NL-NR baseline (mm)')
    fig.suptitle(f"Navcam baseline from the deck_joint: mean {B['mean_mm']:.3f} ± {B['se_mean_um'] / 1e3:.3f} mm (n {B['n']}), sd {B['sd_um']:.0f} µm", fontsize=11)
    fig.tight_layout(); fig.savefig(out + '_baseline.png', dpi=140); plt.close(fig)
    L += ['', f"baseline: mean {B['mean_mm']:.3f} ± {B['se_mean_um'] / 1e3:.3f} mm (n {B['n']}); in use {IN_USE_BASELINE_MM} mm, difference "
          f"{B['mean_minus_in_use_um']:+.0f} um (z {B['z_mean_vs_in_use']:+.1f})",
          f"          fit: {B['b0_mm']:.3f} ± {B['se_b0_um'] / 1e3:.3f} mm at sol 0 and {T0:.0f} degC, {B['um_per_100sol']:+.1f} ± {B['se_um_per_100sol']:.1f} um / 100 sol, "
          f"{B['um_per_degC']:+.1f} ± {B['se_um_per_degC']:.1f} um / degC ({B['ppm_per_degC']:+.1f} ± {B['se_ppm_per_degC']:.1f} ppm / degC), sd {B['sd_um']:.0f} um"
          + (f"; left out: {', '.join(B['left_out'])}" if B['left_out'] else '')]
    open(out + '.txt', 'w').write('\n'.join(L) + '\n')
    json.dump(res, open(out + '.json', 'w'), indent=1)
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5))
