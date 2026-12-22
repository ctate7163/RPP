"""Freeze 4, step 2 with the Navcam principal points free (18 Dec 2026; RPP 1.1.5).

Christian, 18 Dec 12:37: "Build the free principal points into the deck joint. We will rerun Van Zyl Huge and Seitah
Huge and delta front huge with the deck joint outputs."

    python f4_deck_v2.py joint_pp        D1pp: the deck joint D1 again with --nav-pp free (pkg\\joint_ba_pp.py: one
                                         principal-point offset per Navcam eye for all stations and archive frames,
                                         fitted with the station rigs' rotation and baseline), its reports, and its
                                         differences from D1
    python f4_deck_v2.py jackknife_pp    D1pp five times with a fifth of the stations left out: the delete-group sd of
                                         the offsets and of the mean baseline, the reports again with errors

It works in f4_deck_v1.py's folder on step 2's joint data (joint_data.pkl, deckfeat.pkl, deckfeat_drop.json,
set_f4.json): step 2 (f4_deck_v1.py joint) must have run.  f4_deck_v1.py is not changed; its helpers are used.
The package's report scripts write eod_report.* without the run's name, so every report of a run is also kept
under its name: eod_report_<run>.txt / .json / .png, all_rig_<run>.*, deck_joint_mast_model_<run>.json.

Exit code: 0 the step ran and its reports were written; 1 it ran and something failed; 2 it could not run.
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f4_deck_v1 as V                                   # noqa: E402

PKG, PY = V.PKG, V.PY
PP = ['--nav-pp', 'free']


def joint_ba(a, name, extra, drop):
    w = a.work
    out = os.path.join(w, f'jr_{name}.json')
    if os.path.exists(out) and not a.redo:
        V.log(a, f"joint {name}: already there ({out})")
        return out
    args = V.DECK_ARGS + ['--data', os.path.join(w, 'joint_data.pkl'), '--deckfeat', os.path.join(w, 'deckfeat.pkl'),
                          '--vf', os.path.join(PKG, 'vf_selected5.json'), '--vf-station', os.path.join(w, 'vfst.jsonl'),
                          '--label-index', a.label_index, '--chain-exclude', V.CHAIN_EXCLUDE, '--iters', str(a.iters),
                          '--nav-law', a.cmods, '--rpp-src', os.path.join(a.rpp, 'src'), '--out', out, '--deckfeat-drop', drop]
    t0 = time.time()
    rc = V.run(a, [PY, os.path.join(PKG, 'joint_ba_pp.py')] + args + list(extra), f'jr_{name}.log', timeout=a.joint_timeout_h * 3600)
    V.log(a, f"joint {name}: exit {rc} after {(time.time() - t0) / 60:.0f} min (logs\\jr_{name}.log)", status=True)
    return out if rc == 0 and os.path.exists(out) else None


def baselines(r):
    """The stations' Navcam baselines (mm) of a joint result with at least 5 deck observations."""
    b = [v['baseline_mm'] for v in (r.get('nav_baselines') or {}).values()
         if isinstance(v, dict) and v.get('baseline_mm') and (v.get('deck_obs') or 0) >= 5]
    return sorted(b)


def summary(r):
    b = baselines(r)
    return {'stations': len(r.get('stations') or []), 'cost': float(sum((r.get('cost') or {}).values())),
            'rms_px': {k: round(v, 4) for k, v in (r.get('rms_px') or {}).items() if not k.endswith('_nan') and isinstance(v, float)},
            'baseline_rigs': len(b), 'baseline_median_mm': b[len(b) // 2] if b else None,
            'baseline_mean_mm': sum(b) / len(b) if b else None,
            'deck_points_minus_survey_mm': r.get('deck_points_minus_survey_mm'), 'nav_pp': r.get('nav_pp')}


def reports(a, name, setf):
    """The package's reports of run ``name``, kept under its name too."""
    w = a.work
    p = os.path.join(w, f'jr_{name}.json')
    ex = {'A1_SET': setf}
    rcs = {}
    rcs['eod_report'] = V.run(a, [PY, os.path.join(PKG, 'eod_report.py'), w, name], f'eod_report_{name}.log', extra=ex, timeout=2 * 3600)
    for e in ('txt', 'json', 'png'):
        f = os.path.join(w, f'eod_report.{e}')
        if rcs['eod_report'] == 0 and os.path.exists(f):
            shutil.copy2(f, os.path.join(w, f'eod_report_{name}.{e}'))
    rcs['all_report'] = V.run(a, [PY, os.path.join(PKG, 'all_report.py'), p, os.path.join(w, f'all_rig_{name}')], f'all_report_{name}.log',
                              extra=ex, timeout=2 * 3600)
    rcs['mast_model'] = V.run(a, [PY, os.path.join(PKG, 'deck_joint_model.py'), 'export', p, os.path.join(w, f'eod_report_{name}.json'),
                                  os.path.join(w, f'deck_joint_mast_model_{name}.json')], f'deck_joint_model_{name}.log', extra=ex, timeout=3600)
    for n in (f'eod_report_{name}.txt', f'all_rig_{name}.txt'):
        f = os.path.join(w, n)
        if os.path.exists(f):
            for line in open(f, encoding='utf-8', errors='replace').read().splitlines():
                if any(k in line for k in ('Navcam baseline', 'baseline: mean', 'deck points minus survey', 'EOD joint')):
                    V.log(a, f"  {n}: {line.strip()[:400]}", status=True)
    return [k for k, v in rcs.items() if v != 0]


def need(a):
    fs = {n: os.path.join(a.work, n) for n in ('set_f4.json', 'joint_data.pkl', 'deckfeat.pkl', 'deckfeat_drop.json', 'vfst.jsonl')}
    missing = [n for n, f in fs.items() if not os.path.exists(f)]
    if missing:
        V.log(a, f"{a.step}: NOT RUN - step 2's files are not there ({', '.join(missing)}): f4_deck_v1.py joint first", status=True)
        return None
    if not os.path.exists(os.path.join(PKG, 'joint_ba_pp.py')):
        V.log(a, f"{a.step}: NOT RUN - no pkg\\joint_ba_pp.py", status=True)
        return None
    return fs


def joint_pp(a):
    fs = need(a)
    if fs is None:
        return 2
    V.log(a, "D1pp: the deck joint with the Navcam principal points free (one offset per eye)", status=True)
    p = joint_ba(a, 'D1pp', PP, fs['deckfeat_drop.json'])
    if not p:
        V.log(a, "joint_pp: FAILED - the joint D1pp", status=True)
        return 1
    s = summary(json.load(open(p)))
    pp = s['nav_pp'] or {}
    V.log(a, f"D1pp: offsets (full-res px) NL {pp.get('offset_px', {}).get('L')}, NR {pp.get('offset_px', {}).get('R')}; formal sd "
             f"{pp.get('formal_sd_px')}; NR - NL {pp.get('R_minus_L_px')}; {pp.get('cameras_tied')} cameras tied, largest tie residual "
             f"{pp.get('largest_tie_residual_px')}", status=True)
    V.log(a, f"D1pp: {s['stations']} stations, cost {s['cost']:.1f}, rms px {json.dumps(s['rms_px'])}, Navcam baseline median "
             f"{s['baseline_median_mm']} mm over {s['baseline_rigs']} rigs", status=True)
    cmp_ = {'D1pp': s}
    p0 = os.path.join(a.work, 'jr_D1.json')
    if os.path.exists(p0):
        s0 = summary(json.load(open(p0)))
        cmp_['D1'] = s0
        if s0['baseline_median_mm'] and s['baseline_median_mm']:
            d = s['baseline_median_mm'] - s0['baseline_median_mm']
            V.log(a, f"D1pp against D1: cost {s['cost'] - s0['cost']:+.1f}, Navcam baseline median {d * 1e3:+.1f} um "
                     f"({1e6 * d / s0['baseline_median_mm']:+.0f} ppm), deck rms {s['rms_px'].get('deck')} against {s0['rms_px'].get('deck')} px", status=True)
    json.dump(cmp_, open(os.path.join(a.work, 'D1pp_against_D1.json'), 'w'), indent=1, default=float)
    bad = reports(a, 'D1pp', fs['set_f4.json'])
    V.log(a, "joint_pp: " + ("OK - D1pp written (" + p + ")" if not bad else f"D1pp written, but the report step(s) {bad} failed (logs\\*_D1pp.log)"), status=True)
    return 0 if not bad else 1


def jackknife_pp(a):
    fs = need(a)
    if fs is None:
        return 2
    p = os.path.join(a.work, 'jr_D1pp.json')
    if not os.path.exists(p):
        V.log(a, "jackknife_pp: NOT RUN - no jr_D1pp.json (joint_pp first)", status=True)
        return 2
    runs = []
    for k in range(5):
        r = joint_ba(a, f'D1pp_st{k}', PP + ['--st-group-out', str(k)], fs['deckfeat_drop.json'])
        if not r:                                    # the others would fail the same way: stop here
            V.log(a, f"jackknife_pp: FAILED - the joint D1pp_st{k} (the later ones not run)", status=True)
            return 1
        runs.append(r)
    full = summary(json.load(open(p)))
    part = [summary(json.load(open(r))) for r in runs]

    def jk(get):
        x = [get(s) for s in part]
        m = sum(x) / len(x)
        return (sum((v - m) ** 2 for v in x) * (len(x) - 1) / len(x)) ** 0.5

    out = {'offset_px': full['nav_pp']['offset_px'], 'formal_sd_px': full['nav_pp'].get('formal_sd_px'),
           'jackknife_sd_px': {e: [jk(lambda s, e=e, i=i: s['nav_pp']['offset_px'][e][i]) for i in (0, 1)] for e in 'LR'},
           'R_minus_L_px': full['nav_pp']['R_minus_L_px'],
           'R_minus_L_jackknife_sd_px': [jk(lambda s, i=i: s['nav_pp']['R_minus_L_px'][i]) for i in (0, 1)],
           'baseline_median_mm': full['baseline_median_mm'], 'baseline_median_jackknife_sd_mm': jk(lambda s: s['baseline_median_mm']),
           'groups': [{'offset_px': s['nav_pp']['offset_px'], 'baseline_median_mm': s['baseline_median_mm'], 'stations': s['stations']} for s in part]}
    json.dump(out, open(os.path.join(a.work, 'D1pp_jackknife.json'), 'w'), indent=1, default=float)
    V.log(a, f"D1pp jackknife (5 groups of stations): offsets NL {out['offset_px']['L']} +- {out['jackknife_sd_px']['L']}, "
             f"NR {out['offset_px']['R']} +- {out['jackknife_sd_px']['R']} px; NR - NL {out['R_minus_L_px']} +- "
             f"{out['R_minus_L_jackknife_sd_px']} px; Navcam baseline median {out['baseline_median_mm']} +- "
             f"{out['baseline_median_jackknife_sd_mm']} mm", status=True)
    bad = reports(a, 'D1pp', fs['set_f4.json'])
    V.log(a, "jackknife_pp: " + ("OK" if not bad else f"the report step(s) {bad} failed (logs\\*_D1pp.log)"), status=True)
    return 0 if not bad else 1


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('joint_pp', 'jackknife_pp'))
    ap.add_argument('--work', default=r'D:\rover_blocks\f4_deck')
    ap.add_argument('--rpp', default=r'D:\code\RPP_f4')
    ap.add_argument('--cmods', default=r'D:\rover_blocks\cmods_f4_seed')
    ap.add_argument('--label-index', default=r'D:\rover_blocks\camera_analysis\rover_frame_labels.json')
    ap.add_argument('--status', default='')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--iters', type=int, default=80, help='the joint stops earlier when it converges (8 stations: 75; the offsets settled by 25)')
    ap.add_argument('--joint-timeout-h', type=float, default=12.0)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.work, 'logs'), exist_ok=True)
    for what, f in (('RPP checkout', os.path.join(a.rpp, 'src', 'rpp', '__init__.py')), ('camera models', os.path.join(a.cmods, 'M2020_NL_fisheye_tangential.json')),
                    ('label index', a.label_index)):
        if not os.path.exists(f):
            V.log(a, f"{a.step}: NOT RUN - no {what}: {f}", status=True)
            return 2
    return {'joint_pp': joint_pp, 'jackknife_pp': jackknife_pp}[a.step](a)


if __name__ == '__main__':
    sys.exit(main())
