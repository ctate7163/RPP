"""f4 deck joint with more VFs: target corners and the deck features Christian marked (21 Dec 2026).

Christian, 21 Dec 2026 09:16: "I would help to have more vfs. Use the four corners of the fiducials marks as vfs as with
some other markers on this figure"; plan "More deck VFs from target corners and marked features" approved 21 Dec.

    python f4_vf_v3.py cand|stations|survey|select|joint|jk K|jk_report  --work D:\\rover_blocks\\f4_deck_pf3 --rpp ... --cmods ...

cand        vf_cand_b.py: the 149 candidates + the new ones (seeded in the sol 31 pair, refined over the archive frames)
            -> <work>\\vf_candidates_f4b.json, vf_cand_b.md
stations    the new candidates measured in the 193 stations' Navcam frames (vf_station_cand.py, one run per station and
            sol, frames read from the datadrive) -> vfst_cand_b_new.jsonl; vfst_cand_b.jsonl = vfst_cand.jsonl + it
survey      D1vfsurvey_b: D1 with every candidate free, --vf-stats (as the 20 Dec survey)
select      vf_select_f4b.py (the 20 Dec rules; a target's corners are not capped by the deck cells) -> <work>\\vf_f4b\\
joint       D1vf2: D1 with the selected VFs at their own sigma; its reports (*_D1vf2); D1vf2_against_D1.json
jk K        D1vf2 with station group K of 5 left out; jk_report: the jackknife (D1vf2_jackknife.json and the reports)
Nothing of 20 Dec is written over.  Each step skips what is already there and stops with exit 2 when an input is missing.
"""
import argparse, glob, json, os, sys, time
try:
    sys.stdout.reconfigure(errors='replace'); sys.stderr.reconfigure(errors='replace')
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f4_deck_v3 as V3                                 # noqa: E402
V = V3.V
import f4_deck_v2 as V2                                 # noqa: E402
_run = V3._run

PKG, PY = V.PKG, V.PY
OLD_CAND = os.path.join(PKG, 'vf_candidates_f4.json')
NAME = 'D1vf2'


def P(a, *n):
    return os.path.join(a.work, *n)


def need(a, names):
    miss = [n for n in names if not os.path.exists(P(a, n))]
    if miss:
        V.log(a, f"{a.step}: NOT RUN - missing {', '.join(miss)}", status=True)
    return not miss


def jba(a, name, vf, vfst, extra, iters):
    out = P(a, f'jr_{name}.json')
    if os.path.exists(out) and not a.redo:
        V.log(a, f"joint {name}: already there ({out})")
        return out
    args = V.DECK_ARGS + ['--data', P(a, 'joint_data.pkl'), '--deckfeat', P(a, 'deckfeat.pkl'),
                          '--vf', vf, '--vf-station', vfst, '--vf-stats',
                          '--label-index', a.label_index, '--chain-exclude', V.CHAIN_EXCLUDE, '--iters', str(iters),
                          '--nav-law', a.cmods, '--rpp-src', os.path.join(a.rpp, 'src'), '--out', out,
                          '--deckfeat-drop', P(a, 'deckfeat_drop.json')] + list(extra)
    t0 = time.time()
    rc = V.run(a, [PY, os.path.join(PKG, 'joint_ba_vf.py')] + args, f'jr_{name}.log', timeout=a.joint_timeout_h * 3600)
    V.log(a, f"joint {name}: exit {rc} after {(time.time() - t0) / 60:.0f} min (logs\\jr_{name}.log)", status=True)
    return out if rc == 0 and os.path.exists(out) else None


def cand(a):
    out = P(a, 'vf_candidates_f4b.json')
    if os.path.exists(out) and not a.redo:
        V.log(a, f"candidates: already there ({out})", status=True)
        return 0
    if not need(a, ['jr_D1vf.json', 'deck_joint_mast_model_D1vf.json']):
        return 2
    rc = V.run(a, [PY, os.path.join(HERE, 'vf_cand_b.py'), '--vic', os.path.join(PKG, 'vic.jsonl'), '--old', OLD_CAND,
                   '--marks', os.path.join(HERE, 'marks_sol0031.json'), '--datadrive', a.datadrive, '--cmods', a.cmods,
                   '--chain', P(a, 'deck_joint_mast_model_D1vf.json'), '--jr', P(a, 'jr_D1vf.json'), '--rpp', a.rpp,
                   '--out', out, '--report', P(a, 'vf_cand_b.md')], 'vf_cand_b.log', timeout=6 * 3600)
    lg = P(a, 'logs', 'vf_cand_b.log')
    last = [l for l in open(lg, encoding='utf-8', errors='replace').read().splitlines() if l.startswith('written')] if os.path.exists(lg) else []
    V.log(a, f"candidates: exit {rc}; {last[-1] if last else 'no summary'} (vf_cand_b.md)", status=True)
    return rc if os.path.exists(out) else (rc or 1)


def stations(a):
    if not need(a, ['vf_candidates_f4b.json', 'vfst_cand.jsonl']):
        return 2
    allc = json.load(open(P(a, 'vf_candidates_f4b.json')))
    old = {c['name'] for c in json.load(open(OLD_CAND))}
    new = [c for c in allc if c['name'] not in old]
    selp = P(a, 'vf_candidates_f4b_new.json')
    json.dump(new, open(selp, 'w'))
    outn = P(a, 'vfst_cand_b_new.jsonl')
    done = set()
    if os.path.exists(outn):
        for l in open(outn):
            try:
                done.add(json.loads(l)['tag'])
            except (ValueError, KeyError):
                pass
    sts = sorted(glob.glob(P(a, 'st_*.json')))
    V.log(a, f"stations: {len(new)} new candidates in {len(sts)} stations ({len(done)} done before)", status=True)
    t0 = time.time(); nbad = 0
    for k, stj in enumerate(sts):
        tag = os.path.basename(stj)[3:-5]
        if tag in done:
            continue
        sols = sorted({int(f['sol']) for f in json.load(open(stj)).get('frames', []) if f.get('sol') is not None})
        for sol in sols:
            pds = os.path.join(a.datadrive, f'{sol:05d}')
            if not os.path.isdir(pds):
                continue
            rc = _run(a, [PY, os.path.join(PKG, 'vf_station_cand.py'), stj, pds], f'vfcandb_{tag}_{sol}.txt',
                      extra={'VF_SEL': selp, 'VF_OUT': outn}, timeout=3600)
            nbad += rc != 0
        if k % 20 == 0:
            V.log(a, f"stations: {k + 1}/{len(sts)} after {(time.time() - t0) / 60:.0f} min", status=True)
    with open(P(a, 'vfst_cand_b.jsonl'), 'w') as fo:
        for f in (P(a, 'vfst_cand.jsonl'), outn):
            if os.path.exists(f):
                fo.write(open(f).read())
    n = sum(1 for _ in open(outn)) if os.path.exists(outn) else 0
    V.log(a, f"stations: {n} frame lines with the new candidates; {nbad} runs failed -> vfst_cand_b.jsonl", status=True)
    return 0 if n else 1


def survey(a):
    if not need(a, ['joint_data.pkl', 'deckfeat.pkl', 'deckfeat_drop.json', 'vfst_cand_b.jsonl', 'vf_candidates_f4b.json']):
        return 2
    n = len(json.load(open(P(a, 'vf_candidates_f4b.json'))))
    V.log(a, f"VF survey b: D1 with all {n} candidate VFs free, per-VF statistics", status=True)
    p = jba(a, 'D1vfsurvey_b', P(a, 'vf_candidates_f4b.json'), P(a, 'vfst_cand_b.jsonl'), [], a.survey_iters)
    if not p:
        return 1
    st = json.load(open(p)).get('vf_stats') or {}
    V.log(a, f"VF survey b: statistics for {len(st)} VFs", status=True)
    return 0 if st else 1


def select(a):
    if not need(a, ['jr_D1vfsurvey_b.json']):
        return 2
    out = P(a, 'vf_f4b')
    rc = V.run(a, [PY, os.path.join(HERE, 'vf_select_f4b.py'), P(a, 'jr_D1vfsurvey_b.json'), P(a, 'vf_candidates_f4b.json'), out],
               'vf_select_f4b.log')
    lg = P(a, 'logs', 'vf_select_f4b.log')
    last = [l for l in open(lg, encoding='utf-8', errors='replace').read().splitlines() if l.startswith('kept')] if os.path.exists(lg) else []
    V.log(a, f"VF selection b: exit {rc}; {last[-1] if last else 'no summary'} -> {out}\\vf_selection_f4.md", status=True)
    return rc


def _sel(a):
    return P(a, 'vf_f4b', 'vf_selected_f4.json'), P(a, 'vf_f4b', 'vf_sigma_f4.json')


def joint(a):
    sel, sig = _sel(a)
    if not need(a, [os.path.join('vf_f4b', 'vf_selected_f4.json'), 'set_f4.json', 'vfst_cand_b.jsonl']):
        return 2
    V.log(a, f"{NAME}: D1 on the selected VFs (vf_f4b) at their own sigma", status=True)
    p = jba(a, NAME, sel, P(a, 'vfst_cand_b.jsonl'), ['--vf-sigma', sig], a.iters)
    if not p:
        return 1
    bad = V2.reports(a, NAME, P(a, 'set_f4.json'))
    cmp_ = {}
    for n in ('D1', 'D1pp', 'D1vf', NAME):
        f = P(a, f'jr_{n}.json')
        if os.path.exists(f):
            cmp_[n] = V2.summary(json.load(open(f)))
    json.dump(cmp_, open(P(a, f'{NAME}_against_D1.json'), 'w'), indent=1, default=float)
    s = cmp_[NAME]
    V.log(a, f"{NAME}: cost {s['cost']:.1f}, rms px {json.dumps(s['rms_px'])}, Navcam baseline median {s['baseline_median_mm']} mm",
          status=True)
    V.log(a, f"{NAME}: " + ("OK" if not bad else f"written, but the report step(s) {bad} failed"), status=True)
    return 0 if not bad else 1


def jk(a):
    sel, sig = _sel(a)
    if not need(a, [f'jr_{NAME}.json', 'set_f4.json']):
        return 2
    k = int(a.group)
    p = jba(a, f'{NAME}_st{k}', sel, P(a, 'vfst_cand_b.jsonl'), ['--vf-sigma', sig, '--st-group-out', str(k)], a.iters)
    return 0 if p else 1


def jk_report(a):
    runs = [P(a, f'jr_{NAME}_st{k}.json') for k in range(5)]
    miss = [os.path.basename(r) for r in runs if not os.path.exists(r)]
    if miss or not os.path.exists(P(a, f'jr_{NAME}.json')):
        V.log(a, f"jackknife {NAME}: NOT RUN - missing {miss or [f'jr_{NAME}.json']}", status=True)
        return 2
    full = V2.summary(json.load(open(P(a, f'jr_{NAME}.json'))))
    part = [V2.summary(json.load(open(r))) for r in runs]
    x = [s['baseline_median_mm'] for s in part]
    m = sum(x) / len(x)
    sd = (sum((v - m) ** 2 for v in x) * 4 / 5) ** 0.5
    json.dump({'baseline_median_mm': full['baseline_median_mm'], 'baseline_median_jackknife_sd_mm': sd,
               'groups': [{'baseline_median_mm': s['baseline_median_mm'], 'stations': s.get('stations')} for s in part]},
              open(P(a, f'{NAME}_jackknife.json'), 'w'), indent=1, default=float)
    V.log(a, f"{NAME} jackknife (5 groups of stations): Navcam baseline median {full['baseline_median_mm']:.3f} +- {sd:.3f} mm", status=True)
    bad = V2.reports(a, NAME, P(a, 'set_f4.json'))
    V.log(a, f"jackknife {NAME}: " + ("OK" if not bad else f"the report step(s) {bad} failed"), status=True)
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('cand', 'stations', 'survey', 'select', 'joint', 'jk', 'jk_report'))
    ap.add_argument('group', nargs='?', default='0')
    ap.add_argument('--work', required=True); ap.add_argument('--rpp', required=True); ap.add_argument('--cmods', required=True)
    ap.add_argument('--status', default='')
    ap.add_argument('--datadrive', default=r'D:\data\m2020\datadrive')
    ap.add_argument('--label-index', default=r'D:\rover_blocks\camera_analysis\rover_frame_labels.json')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--iters', type=int, default=60); ap.add_argument('--survey-iters', type=int, default=40)
    ap.add_argument('--joint-timeout-h', type=float, default=12.0)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(P(a, 'logs'), exist_ok=True)
    return {'cand': cand, 'stations': stations, 'survey': survey, 'select': select, 'joint': joint, 'jk': jk,
            'jk_report': jk_report}[a.step](a)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
