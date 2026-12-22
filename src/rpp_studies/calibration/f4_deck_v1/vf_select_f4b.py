"""vf_select_f4b (21 Dec 2026): as vf_select_f4 below, except that the round-4 candidates (the target corners and the
features Christian marked on the sol 31 frame, src "round4 ...") are not capped by rule 7's deck cells: they were
chosen by hand, and the point of round 4 is more VFs per frame.  Rule 6 (one per place, 15 mm) still applies to them,
except between corners of the same target.

High-quality, deck-wide VF selection for the f4 deck joints (19-20 Dec 2026).

Christian, 18 Dec 13:42: "update the D1 tests to use high quality VFs. The VFs should be all over the deck, so the
distant VFs might have the most error but are also the most valuable ones. please account for this when filtering".

Input: the survey joint (joint_ba_vf.py --vf vf_candidates_f4.json --vf-station vfst_cand.jsonl --vf-stats): every one
of the 149 candidates as a free point, with its "vf_stats" (residuals in full-resolution px, by eye and mission half;
range; along-view and across-view position sd from its own observations).

Rules (full-resolution px; sigma = a VF's own per-axis scatter, median |residual| / 1.177):
  1 enough data    >= 20 observations, >= 3 stations or >= 30 archive frames, sols spanning >= 500
  2 image quality  sigma <= 1.5 px and <= 2.0 x the median sigma of all candidates
  3 one point      mean residual NL - NR <= max(0.3 px, 4 se)        (no view-dependent or 3-D surface)
  4 steady         mean residual first - second mission half <= max(0.4 px, 4 se)
  5 precision      across-view sd <= 0.2 px at its range (an angle, so far and near VFs are judged alike);
                   along-view sd <= 0.6 mm x (range / 1 m)^2 (depth error grows as range^2 / baseline, so a far VF
                   is allowed more and kept: it is the one that pins the rig rotation and scale)
  6 one per place  candidates within 15 mm of each other: the best one
  7 spread         0.25 m cells over the deck (RNAV x, y): the best 2 in a cell, 3 where range > 1.5 m, 1 within
                   0.5 m of the mast (the crowded part)
A kept VF is weighted by its own sigma (--vf-sigma), not dropped for being far.  Best = smallest
sigma x (1 + across-view sd in px).

    python vf_select_f4.py SURVEY.json CANDIDATES.json OUT_DIR
-> vf_selected_f4.json, vf_sigma_f4.json, vf_selection_f4.json (every candidate with its numbers and verdict),
   vf_selection_f4.md, vf_selection_f4.png
"""
import json, os, sys
import numpy as np

MAST_XY_MM = np.array([801.1, 557.1])           # mast pivot P_xy of the D1 deck joint (RNAV, mm)
LIM = dict(min_obs=20, min_st=3, min_arch=30, min_span=500, sig_abs=1.5, sig_rel=2.0, eye_px=0.3, half_px=0.4, k_se=4.0,
           across_px=0.2, along_mm_1m=0.6, dup_mm=15.0, cell_m=0.25, per_cell=2, per_cell_far=3, far_m=1.5,
           mast_m=0.5, per_cell_mast=1, sig_floor=0.3)


def vnorm(v):
    return float(np.hypot(*v)) if v else None


def judge(st, L=LIM):
    sig_all = np.array([max(v['median_px'] / 1.177, L['sig_floor']) for v in st.values()])
    sig_med = float(np.median(sig_all))
    rows = {}
    for n, v in st.items():
        sig = max(v['median_px'] / 1.177, L['sig_floor'])
        why = []
        span = (v['sols'][1] - v['sols'][0]) if v.get('sols') else 0
        if v['n_obs'] < L['min_obs'] or (v['stations'] < L['min_st'] and v['n_archive_obs'] < L['min_arch']) or span < L['min_span']:
            why.append(f"data: {v['n_obs']} obs, {v['stations']} stations, {v['n_archive_obs']} archive, span {span:.0f} sols")
        if sig > L['sig_abs'] or sig > L['sig_rel'] * sig_med:
            why.append(f"quality: sigma {sig:.2f} px (median {sig_med:.2f})")
        eye = None
        if v['mean_res_L_px'] and v['mean_res_R_px'] and v['n_L'] >= 5 and v['n_R'] >= 5:
            eye = vnorm(np.subtract(v['mean_res_L_px'], v['mean_res_R_px']).tolist())
            se = sig * np.sqrt(1 / v['n_L'] + 1 / v['n_R'])
            if eye > max(L['eye_px'], L['k_se'] * se):
                why.append(f"eyes: NL - NR {eye:.2f} px (se {se:.2f})")
        half = None
        if v['mean_res_first_half_px'] and v['mean_res_second_half_px'] and v['n_first_half'] >= 5 and v['n_second_half'] >= 5:
            half = vnorm(np.subtract(v['mean_res_first_half_px'], v['mean_res_second_half_px']).tolist())
            se = sig * np.sqrt(1 / v['n_first_half'] + 1 / v['n_second_half'])
            if half > max(L['half_px'], L['k_se'] * se):
                why.append(f"steady: first - second half {half:.2f} px (se {se:.2f})")
        rng = v['range_m']
        along_lim = L['along_mm_1m'] * max(1.0, rng ** 2)
        if not np.isfinite(v['sd_across_px_at_range']) or v['sd_across_px_at_range'] > L['across_px']:
            why.append(f"precision: across-view {v['sd_across_px_at_range']:.2f} px")
        if not np.isfinite(v['sd_along_mm']) or v['sd_along_mm'] > along_lim:
            why.append(f"precision: along-view {v['sd_along_mm']:.2f} mm (limit {along_lim:.2f} at {rng:.2f} m)")
        rows[n] = dict(name=n, X_mm=v['X_mm'], range_m=rng, sigma_px=sig, eye_px=eye, half_px=half,
                       sd_across_px=v['sd_across_px_at_range'], sd_along_mm=v['sd_along_mm'], n_obs=v['n_obs'],
                       stations=v['stations'], n_archive_obs=v['n_archive_obs'], sols=v.get('sols'),
                       score=sig * (1 + (v['sd_across_px_at_range'] if np.isfinite(v['sd_across_px_at_range']) else 9)),
                       fails=why)
    return rows, sig_med


def _tgt_of(name):
    import re
    m = re.match(r'^(AFT1|RPFA\d|TDF\d)c\d$', str(name))
    return m.group(1) if m else None


def place(rows, L=LIM):
    ok = sorted([r for r in rows.values() if not r['fails']], key=lambda r: r['score'])
    kept = []
    for r in ok:                                                    # 6: one per place
        X = np.array(r['X_mm'])
        near = [k for k in kept if np.linalg.norm(np.array(k['X_mm']) - X) < L['dup_mm']
                and not (_tgt_of(k['name']) and _tgt_of(k['name']) == _tgt_of(r['name']))]
        if near:
            r['fails'].append(f"duplicate of {near[0]['name']} (within {L['dup_mm']:.0f} mm)")
        else:
            kept.append(r)
    cells = {}
    for r in kept:                                                  # 7: spread over the deck
        X = np.array(r['X_mm'])
        c = tuple(np.floor(X[:2] / 1000 / L['cell_m']).astype(int))
        mast = np.linalg.norm(X[:2] - MAST_XY_MM) / 1000 < L['mast_m']
        cap = L['per_cell_mast'] if mast else (L['per_cell_far'] if r['range_m'] > L['far_m'] else L['per_cell'])
        cells.setdefault(c, [])
        if r.get('round4'):                                         # 21 Dec: chosen by hand, not capped
            r['cell'] = list(map(int, c)); continue
        if len(cells[c]) >= cap:
            r['fails'].append(f"cell {c} full ({cap}{' near the mast' if mast else ''})")
        else:
            cells[c].append(r); r['cell'] = list(map(int, c))
    return [r for r in kept if not r['fails']], cells


def main(survey, cands, out):
    os.makedirs(out, exist_ok=True)
    r = json.load(open(survey))
    st = r.get('vf_stats')
    if not st:
        print("no vf_stats in", survey); return 2
    rows, sig_med = judge(st)
    C = {c['name']: c for c in json.load(open(cands))}
    for n, r_ in rows.items():                                      # 21 Dec: the round-4 candidates
        r_['round4'] = str((C.get(n) or {}).get('src', '')).startswith('round4')
    sel, cells = place(rows)
    chosen = [dict(C[s['name']]) for s in sel if s['name'] in C]
    json.dump(chosen, open(os.path.join(out, 'vf_selected_f4.json'), 'w'), indent=1)
    json.dump({s['name']: round(float(s['sigma_px']), 3) for s in sel}, open(os.path.join(out, 'vf_sigma_f4.json'), 'w'), indent=1)
    json.dump({'limits': LIM, 'median_sigma_px': sig_med, 'survey': survey, 'candidates': list(rows.values())},
              open(os.path.join(out, 'vf_selection_f4.json'), 'w'), indent=1, default=float)
    old = [n for n in rows if n.startswith('VF') and not rows[n].get('round4')]
    kept_old = [s['name'] for s in sel if s['name'] in old]
    new4 = [n for n in rows if rows[n].get('round4')]
    kept4 = [s['name'] for s in sel if s['name'] in new4]
    print(f"round 4 (target corners, marked features): kept {len(kept4)} of {len(new4)}")
    rng = np.array([s['range_m'] for s in sel]) if sel else np.zeros(0)
    fail_kind = {}
    for x in rows.values():
        for f in x['fails']:
            k = f.split(':')[0].split(' ')[0]
            fail_kind[k] = fail_kind.get(k, 0) + 1
    lines = [f"# VF selection f4 ({len(sel)} of {len(rows)} candidates)", "",
             f"Survey: `{survey}`; median sigma of all candidates {sig_med:.2f} full-res px.", "",
             f"- kept {len(sel)}; of the 24 VFs used so far, kept {len(kept_old)}: {', '.join(sorted(kept_old))}",
             f"- range of the kept VFs: {rng.min():.2f}-{rng.max():.2f} m, {int((rng > LIM['far_m']).sum())} beyond {LIM['far_m']} m"
             if len(rng) else "- none kept",
             f"- deck cells covered: {sum(1 for v in cells.values() if v)}",
             "- reasons (a candidate can have several): " + ", ".join(f"{k} {v}" for k, v in sorted(fail_kind.items())), "",
             "| VF | range m | sigma px | NL-NR px | halves px | across px | along mm | obs | stations | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    f2 = lambda x: '' if x is None else f"{x:.2f}"
    for x in sorted(rows.values(), key=lambda x: (bool(x['fails']), x['score'])):
        lines.append(f"| {x['name']} | {x['range_m']:.2f} | {x['sigma_px']:.2f} | {f2(x['eye_px'])} | {f2(x['half_px'])} | "
                     f"{x['sd_across_px']:.2f} | {x['sd_along_mm']:.2f} | {x['n_obs']} | {x['stations']} | "
                     f"{'kept' if not x['fails'] else '; '.join(x['fails'])} |")
    open(os.path.join(out, 'vf_selection_f4.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for x in rows.values():
            X = x['X_mm']
            if x['fails']:
                ax.plot(X[1] / 1000, X[0] / 1000, 'x', color='0.6', ms=4)
            else:
                ax.scatter(X[1] / 1000, X[0] / 1000, s=20 + 60 / max(x['sigma_px'], 0.3), color='C0' if x['name'].startswith('C') else 'C3',
                           edgecolor='k', lw=0.4, zorder=3)
        ax.plot(MAST_XY_MM[1] / 1000, MAST_XY_MM[0] / 1000, '^', color='k', ms=8)
        ax.set_xlabel('RNAV y (m)'); ax.set_ylabel('RNAV x (m)'); ax.invert_xaxis(); ax.set_aspect('equal')
        ax.set_title(f"VFs kept ({len(sel)}, larger = smaller sigma): red earlier 24, blue new; x dropped", loc='left', fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'vf_selection_f4.png'), dpi=150); plt.close(fig)
    except Exception as e:                                             # the figure is a convenience
        print('figure not made:', e)
    print(f"kept {len(sel)} of {len(rows)}; earlier VFs kept {len(kept_old)} of {len(old)}; cells {len(cells)}")
    return 0 if len(sel) >= 12 else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
