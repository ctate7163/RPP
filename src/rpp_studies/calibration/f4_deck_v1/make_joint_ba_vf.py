"""Makes joint_ba_vf.py from joint_ba_pp.py (18 Dec 2026, freeze 4: "update the D1 tests to use high quality VFs").
joint_ba_pp.py is unchanged; this adds two options:
  --vf-sigma FILE    {VF name: sigma in full-resolution px}: each VF's own observation sigma (station and archive
                     frames), in place of the fixed 0.5 native px (1 full-res px in a medium-res frame) - a VF whose
                     detections scatter more counts less instead of being dropped
  --vf-stats         after the solve, per VF: its observations' residuals (full-res px; station and archive frames;
                     by eye; by mission half), the stations and sols that see it, its range from the Navcam, and the
                     3 x 3 covariance of its position from its own observations with everything else held (the
                     measurement geometry: the along-view and across-view sd, in mm and in px at its range)
                     -> the result's "vf_stats"
Usage as joint_ba_pp.py:  python make_joint_ba_vf.py joint_ba_pp.py joint_ba_vf.py
"""
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text(encoding="utf-8")

old = '''import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
new = '''
18 Dec 2026 (freeze 4: "update the D1 tests to use high quality VFs ... the distant VFs might have the most error but
are also the most valuable ones"): joint_ba_pp.py with --vf-sigma FILE (each VF's own observation sigma, full-res px)
and --vf-stats (per-VF residuals, coverage and position covariance after the solve: "vf_stats" in the result).
"""
""" + "\\"\\"\\"" if False else None
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
# (the head note goes in as a comment, simplest and safe)
new = '''# 18 Dec 2026 (freeze 4, "update the D1 tests to use high quality VFs ... the distant VFs might have the most error but
# are also the most valuable ones"): joint_ba_pp.py with --vf-sigma FILE (each VF's own observation sigma in full-res
# px, station and archive frames) and --vf-stats (per-VF residuals, coverage and position covariance after the solve:
# "vf_stats" in the result).  Made by make_joint_ba_vf.py.
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

old = '''KEEP = []
'''
new = '''KEEP = []
VFSIG = {}                       # --vf-sigma: VF name -> observation sigma (full-res px)


def vf_cov(name, scale, default_native=0.5):
    """A VF observation's 2 x 2 covariance (full-res px^2): its own sigma, else the fixed 0.5 native px."""
    sg = VFSIG.get(name)
    sg = (default_native / scale) if sg is None else float(sg)
    return np.eye(2) * sg ** 2
'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

old = '''    ap.add_argument('--out', default='joint_out.json')'''
new = '''    ap.add_argument('--vf-sigma', default='', help="18 Dec 2026: {VF name: sigma (full-res px)} - each VF's own observation sigma")
    ap.add_argument('--vf-stats', action='store_true', help='18 Dec 2026: per-VF residuals, coverage and position covariance in the result')
    ap.add_argument('--out', default='joint_out.json')'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

old = '''    NAVPP['L'][:] = 0.0; NAVPP['R'][:] = 0.0
'''
new = '''    NAVPP['L'][:] = 0.0; NAVPP['R'][:] = 0.0
    VFSIG.clear()
    if a.vf_sigma:
        VFSIG.update({str(k): float(v) for k, v in json.load(open(a.vf_sigma)).items()})
        print(f"--vf-sigma: own observation sigma for {len(VFSIG)} VFs "
              f"({min(VFSIG.values()):.2f}-{max(VFSIG.values()):.2f} full-res px)", flush=True)
'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

# station frames listed in vic.jsonl: the station's own VF marks
old = '''            for name, uv in vf_obs.get(stem, []):
                X = VFX[name]; ADDED.add((stem, name))'''
new = '''            for name, uv in vf_obs.get(stem, []):
                X = VFX[name]; ADDED.add((stem, name)); cov = vf_cov(name, im['scale'])'''
assert s.count(old) == 1; s = s.replace(old, new, 1)
# archive frames
old = '''        obs += [(n, VFX[n], uv, 0.5) for n, uv in vf_obs.get(stem, [])]'''
new = '''        obs += [(n, VFX[n], uv, (VFSIG[n] * r['scale'] if n in VFSIG else 0.5)) for n, uv in vf_obs.get(stem, [])]'''
assert s.count(old) == 1; s = s.replace(old, new, 1)
# vfst.jsonl marks
old = '''                X = VFX[name]; uv = np.array(m['uv_full'])'''
new = '''                X = VFX[name]; uv = np.array(m['uv_full']); cov = vf_cov(name, im['scale'])'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

# the statistics after the solve
old = '''    if a.vf:
        rep['vf'] = vf_report(VFX, ARCH, Xd, P)'''
new = '''    if a.vf:
        rep['vf'] = vf_report(VFX, ARCH, Xd, P)
        if a.vf_stats:
            rep['vf_stats'] = vf_stats(S, CTX['pose'], rigblk, CTX['cam'], VFX, ARCH)
            print(f"vf stats: {len(rep['vf_stats'])} VFs", flush=True)'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

old = '''# ---------------------------------------------------------------- 17 Nov 2026: held values and the Mastcam-Z link'''
new = '''def vf_stats(S, pose, rigblk, cam, VFX, ARCH, h=1e-5, fx_full=2950.0):
    """Per VF, at the solution: residuals (full-res px) of its station and archive observations, by eye and by mission
    half; the stations, sols and frames that see it; its median range from the Navcam; the 3 x 3 covariance of its
    position from its own observations alone (J'WJ inverse, each observation at its VF's sigma; poses, rigs and cameras
    held) with the along-view and across-view sd in mm and as px at its range."""
    by = {s_['tag']: s_ for s_ in S}
    rows = {}
    def add(name, res, J, sig, eye, sol, tag, C):
        r_ = rows.setdefault(name, {'res': [], 'J': [], 'sig': [], 'eye': [], 'sol': [], 'tag': [], 'C': []})
        r_['res'].append(res); r_['J'].append(J); r_['sig'].append(sig); r_['eye'].append(eye); r_['sol'].append(sol)
        r_['tag'].append(tag); r_['C'].append(C)
    for (t, iid, X, uv, sc, name) in OBS.get('vf_station', []):
        s_ = by[t]; im = s_['images'][iid]; fr = s_['frames'][im['frame']]; rig = s_['rigs'][fr['rig']]
        p = pose[(t, im['frame'])]; R, tt = qR(p), p[4:7]
        if im['camera'] != rig['ref']:
            rb = rigblk[(t, fr['rig'], im['camera'])]; R, tt = qR(rb) @ R, qR(rb) @ tt + rb[4:7]
        c = s_['cams'][im['camera']]
        pj = F.Projector(c['model'].name, cam[(t, im['camera'])], c['width'], c['height'])
        f_ = lambda Xw: pj((R @ Xw + tt)[None])[0]
        u0 = f_(np.asarray(X, float))
        J = np.stack([(f_(np.asarray(X, float) + h * e_) - u0) / h for e_ in np.eye(3)], 1)
        sg = VFSIG.get(name, 0.5 / im['scale'])
        add(name, u0 - np.asarray(uv, float), J, sg, str(c['key'])[1:2] or im.get('eye', '?'), im['sol'], t, -R.T @ tt)
    for (stem, k, X, uv, sc) in OBS.get('arch', []):
        if k not in VFX or stem not in ARCH:
            continue
        A_ = ARCH[stem]; R = qR(A_['pose']); tt = A_['pose'][4:7]
        pj = A_.setdefault('pj', F.Projector(A_['name'], A_['params']))
        f_ = lambda Xw: pj((R @ Xw + tt)[None])[0]
        u0 = f_(np.asarray(X, float))
        J = np.stack([(f_(np.asarray(X, float) + h * e_) - u0) / h for e_ in np.eye(3)], 1)
        sg = VFSIG.get(k, 0.5 / sc)
        add(k, u0 - np.asarray(uv, float), J, sg, A_['rec'].get('eye', '?'), A_['rec'].get('sol'), 'ARCH', -R.T @ tt)
    out = {}
    sols_all = [x for r_ in rows.values() for x in r_['sol'] if x is not None]
    mid = float(np.median(sols_all)) if sols_all else 1000.0
    for name, r_ in rows.items():
        res = np.array(r_['res']); J = np.array(r_['J']); w = 1.0 / np.square(np.array(r_['sig']))
        e = np.hypot(res[:, 0], res[:, 1])
        N = sum(wi * Ji.T @ Ji for wi, Ji in zip(w, J))
        try:
            cov_m2 = np.linalg.inv(N)
        except np.linalg.LinAlgError:
            cov_m2 = np.full((3, 3), np.nan)
        X = np.asarray(VFX[name], float); Cs = np.array(r_['C'])
        rng = float(np.median(np.linalg.norm(Cs - X, axis=1)))
        v = X - np.median(Cs, 0); v /= np.linalg.norm(v)
        P_ = np.eye(3) - np.outer(v, v)
        sd_along = float(np.sqrt(max(v @ cov_m2 @ v, 0)))
        sd_across = float(np.sqrt(max(np.trace(P_ @ cov_m2 @ P_) / 2.0, 0)))
        eyes = np.array(r_['eye']); sol = np.array([np.nan if x is None else float(x) for x in r_['sol']])
        st = [x for x in r_['tag'] if x != 'ARCH']
        def mean_res(m):
            return [float(np.mean(res[m, 0])), float(np.mean(res[m, 1]))] if m.any() else None
        def se(m):
            return float(np.std(e[m]) / np.sqrt(max(m.sum(), 1))) if m.any() else None
        mL, mR = eyes == 'L', eyes == 'R'
        m1, m2 = sol < mid, sol >= mid
        out[name] = {'X_mm': (X * 1e3).tolist(), 'n_obs': int(len(e)), 'n_station_obs': len(st), 'stations': len(set(st)),
                     'n_archive_obs': int(sum(1 for x in r_['tag'] if x == 'ARCH')),
                     'sols': [float(np.nanmin(sol)), float(np.nanmax(sol))] if np.isfinite(sol).any() else None,
                     'sigma_px': float(np.median(r_['sig'])),
                     'rms_px': float(np.sqrt(np.mean(e ** 2))), 'median_px': float(np.median(e)),
                     'mad_px': float(1.4826 * np.median(np.abs(e - np.median(e)))),
                     'mean_res_L_px': mean_res(mL), 'mean_res_R_px': mean_res(mR), 'n_L': int(mL.sum()), 'n_R': int(mR.sum()),
                     'se_L_px': se(mL), 'se_R_px': se(mR),
                     'mean_res_first_half_px': mean_res(m1), 'mean_res_second_half_px': mean_res(m2), 'mission_mid_sol': mid,
                     'n_first_half': int(m1.sum()), 'n_second_half': int(m2.sum()),
                     'range_m': rng, 'view_dir': v.tolist(),
                     'sd_along_mm': sd_along * 1e3, 'sd_across_mm': sd_across * 1e3,
                     'sd_across_px_at_range': sd_across / rng * fx_full, 'cov_mm2': (cov_m2 * 1e6).tolist()}
    return out


# ---------------------------------------------------------------- 17 Nov 2026: held values and the Mastcam-Z link'''
assert s.count(old) == 1; s = s.replace(old, new, 1)
Path(sys.argv[2]).write_text(s, encoding="utf-8")
