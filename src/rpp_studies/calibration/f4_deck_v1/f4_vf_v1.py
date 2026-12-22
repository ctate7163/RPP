"""f4 step 2 with high-quality VFs (20 Dec 2026; Christian 18 Dec 13:42 and 20 Dec 08:09 "Build this now").

    python f4_vf_v1.py survey|select|joint_vf|joint_ppvf  --work D:\\rover_blocks\\f4_deck_pf3 --rpp ... --cmods ... --status ...

survey      D1vfsurvey: the D1 joint with all 149 candidate VFs as free points (vf_candidates_f4.json, station marks
            vfst_cand.jsonl), --vf-stats; 40 iterations (pkg\\joint_ba_vf.py)
select      vf_select_f4.py on it -> <work>\\vf_f4\\vf_selected_f4.json, vf_sigma_f4.json, vf_selection_f4.md / .png
joint_vf    D1vf: D1 with the selected VFs, each at its own sigma (--vf-sigma), --vf-stats; reports *_D1vf
joint_ppvf  D1ppvf: the same with --nav-pp free; reports *_D1ppvf; D1vf_against_D1.json compares D1, D1pp, D1vf, D1ppvf
Uses step 2's files (joint_data.pkl, deckfeat.pkl, deckfeat_drop.json, set_f4.json); never writes D1's or D1pp's.
"""
import argparse, json, os, sys, time
try:
    sys.stdout.reconfigure(errors='replace'); sys.stderr.reconfigure(errors='replace')   # the cp1252 console: 19 Dec exit 1
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f4_deck_v3 as V3                                 # noqa: E402  (deckfeat_f4 routing, candidate hooks)
V = V3.V
import f4_deck_v2 as V2                                 # noqa: E402

PKG, PY = V.PKG, V.PY
CAND = os.path.join(PKG, 'vf_candidates_f4.json')


def jba(a, name, vf, vfst, extra, iters):
    w = a.work
    out = os.path.join(w, f'jr_{name}.json')
    if os.path.exists(out) and not a.redo:
        V.log(a, f"joint {name}: already there ({out})")
        return out
    args = V.DECK_ARGS + ['--data', os.path.join(w, 'joint_data.pkl'), '--deckfeat', os.path.join(w, 'deckfeat.pkl'),
                          '--vf', vf, '--vf-station', vfst, '--vf-stats',
                          '--label-index', a.label_index, '--chain-exclude', V.CHAIN_EXCLUDE, '--iters', str(iters),
                          '--nav-law', a.cmods, '--rpp-src', os.path.join(a.rpp, 'src'), '--out', out,
                          '--deckfeat-drop', os.path.join(w, 'deckfeat_drop.json')] + list(extra)
    t0 = time.time()
    rc = V.run(a, [PY, os.path.join(PKG, 'joint_ba_vf.py')] + args, f'jr_{name}.log', timeout=a.joint_timeout_h * 3600)
    V.log(a, f"joint {name}: exit {rc} after {(time.time() - t0) / 60:.0f} min (logs\\jr_{name}.log)", status=True)
    return out if rc == 0 and os.path.exists(out) else None


def need(a, names):
    miss = [n for n in names if not os.path.exists(os.path.join(a.work, n))]
    if miss:
        V.log(a, f"{a.step}: NOT RUN - missing {', '.join(miss)}", status=True)
    return not miss


def survey(a):
    if not need(a, ['joint_data.pkl', 'deckfeat.pkl', 'deckfeat_drop.json', 'vfst_cand.jsonl']):
        return 2
    V.log(a, "VF survey: D1 with all 149 candidate VFs free, per-VF statistics", status=True)
    p = jba(a, 'D1vfsurvey', CAND, os.path.join(a.work, 'vfst_cand.jsonl'), [], a.survey_iters)
    if not p:
        return 1
    st = json.load(open(p)).get('vf_stats') or {}
    V.log(a, f"VF survey: statistics for {len(st)} VFs", status=True)
    return 0 if st else 1


def select(a):
    if not need(a, ['jr_D1vfsurvey.json']):
        return 2
    out = os.path.join(a.work, 'vf_f4')
    rc = V.run(a, [PY, os.path.join(PKG, 'vf_select_f4.py'), os.path.join(a.work, 'jr_D1vfsurvey.json'), CAND, out], 'vf_select_f4.log')
    lg = os.path.join(a.work, 'logs', 'vf_select_f4.log')
    last = [l for l in open(lg, encoding='utf-8', errors='replace').read().splitlines() if l.startswith('kept')] if os.path.exists(lg) else []
    V.log(a, f"VF selection: exit {rc}; {last[-1] if last else 'no summary'} -> {out}\\vf_selection_f4.md", status=True)
    return rc


def vf_joint(a, name, pp):
    sel = os.path.join(a.work, 'vf_f4', 'vf_selected_f4.json'); sig = os.path.join(a.work, 'vf_f4', 'vf_sigma_f4.json')
    if not need(a, ['vf_f4\\vf_selected_f4.json' if os.name == 'nt' else 'vf_f4/vf_selected_f4.json', 'set_f4.json']):
        return 2
    V.log(a, f"{name}: D1{' with free principal points' if pp else ''} on the selected VFs at their own sigma", status=True)
    p = jba(a, name, sel, os.path.join(a.work, 'vfst_cand.jsonl'), ['--vf-sigma', sig] + (V2.PP if pp else []), a.iters)
    if not p:
        return 1
    bad = V2.reports(a, name, os.path.join(a.work, 'set_f4.json'))
    cmp_ = {}
    for n in ('D1', 'D1pp', 'D1vf', 'D1ppvf'):
        f = os.path.join(a.work, f'jr_{n}.json')
        if os.path.exists(f):
            cmp_[n] = V2.summary(json.load(open(f)))
    json.dump(cmp_, open(os.path.join(a.work, 'D1vf_against_D1.json'), 'w'), indent=1, default=float)
    s = cmp_[name]
    V.log(a, f"{name}: cost {s['cost']:.1f}, rms px {json.dumps(s['rms_px'])}, Navcam baseline median {s['baseline_median_mm']} mm"
             + (f"; pp offsets {json.dumps((s.get('nav_pp') or {}).get('offset_px'))}" if pp else ''), status=True)
    V.log(a, f"{name}: " + ("OK" if not bad else f"written, but the report step(s) {bad} failed"), status=True)
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('survey', 'select', 'joint_vf', 'joint_ppvf'))
    ap.add_argument('--work', required=True); ap.add_argument('--rpp', required=True); ap.add_argument('--cmods', required=True)
    ap.add_argument('--status', default='')
    ap.add_argument('--label-index', default=r'D:\rover_blocks\camera_analysis\rover_frame_labels.json')   # as D1
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--iters', type=int, default=60); ap.add_argument('--survey-iters', type=int, default=40)
    ap.add_argument('--joint-timeout-h', type=float, default=12.0)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.work, 'logs'), exist_ok=True)
    if a.step == 'joint_ppvf' and '--iters' not in (argv or sys.argv):
        a.iters = 80
    return {'survey': survey, 'select': select, 'joint_vf': lambda a: vf_joint(a, 'D1vf', False),
            'joint_ppvf': lambda a: vf_joint(a, 'D1ppvf', True)}[a.step](a)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
