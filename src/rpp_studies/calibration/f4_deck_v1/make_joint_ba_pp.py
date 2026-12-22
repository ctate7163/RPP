"""Makes joint_ba_pp.py from joint_ba.py (the deck package's, 1 Dec 2026): --nav-pp.   18 Dec 2026, freeze 4."""
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text(encoding="utf-8")

# 1 the head
old = '''"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
new = '''
18 Dec 2026 (Christian, freeze 4: "Build the free principal points into the deck joint"; the 8 Dec list: "one adjustment
for rig rotation, principal points and baseline").  This file is joint_ba.py of 1 Dec with one option more; joint_ba.py
is unchanged:
  --nav-pp free|R    the Navcam principal points as parameters of the joint: one offset (dcx, dcy; full-resolution px,
                     5120 x 3840) per eye, the same at every station and in every archive frame, added to the cameras'
                     principal points as the run made them (the law's, with --nav-pp-T off at its T0 value).  free: both
                     eyes; R: NR's alone (NL's is the gauge).  Each Navcam camera's cx, cy are freed and tied to its eye's
                     offset (times the camera's scale, width / 5120) at --nav-pp-tie-px (1e-3 px): the cameras' other
                     parameters stay held.  --nav-pp-sigma-px (5 px; 0: none) is a prior on each offset.  The result's
                     "nav_pp" has the offsets, the count of cameras tied and the largest tie residual; with --nav-pp-cov
                     also their formal sd and correlation (computed after the result is written: it needs much memory on
                     a large joint - the station jackknife is the error to use).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
assert old in s; s = s.replace(old, new, 1)

# 2 the blocks and costs
old = '''KEEP = []
'''
new = '''KEEP = []
NAVPP = {'L': np.zeros(2, dtype=np.float64), 'R': np.zeros(2, dtype=np.float64)}    # the principal-point offsets (full-res px)
NAVPPCTX = {'mode': 'off', 'tie': 1e-3, 'sigma': 5.0, 'ties': [], 'used': set()}


class PPTie(pyceres.CostFunction):
    """(c[2:4] - c0[2:4] - k d) / sigma on [a camera's parameters (n), its eye's offset d (2)]."""
    def __init__(self, c0, k, sigma):
        super().__init__()
        self.c0, self.k, self.sig, self.n = np.array(c0, float), float(k), float(sigma), len(c0)
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([self.n, 2])

    def res(self, c, d):
        return np.array([c[2] - self.c0[2] - self.k * d[0], c[3] - self.c0[3] - self.k * d[1]]) / self.sig

    def Evaluate(self, parameters, residuals, jacobians):
        residuals[:] = self.res(np.asarray(parameters[0], float), np.asarray(parameters[1], float))
        if jacobians is not None:
            if jacobians[0] is not None:
                J = np.zeros((2, self.n)); J[0, 2] = J[1, 3] = 1.0 / self.sig
                jacobians[0][:] = J.ravel()
            if jacobians[1] is not None:
                jacobians[1][:] = (-self.k / self.sig * np.eye(2)).ravel()
        return True


class PPPrior(pyceres.CostFunction):
    """d / sigma on an eye's offset."""
    def __init__(self, sigma):
        super().__init__()
        self.sig = float(sigma)
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([2])

    def Evaluate(self, parameters, residuals, jacobians):
        residuals[:] = np.asarray(parameters[0], float) / self.sig
        if jacobians is not None and jacobians[0] is not None:
            jacobians[0][:] = (np.eye(2) / self.sig).ravel()
        return True


def nav_pp_free(prob, c, eye, k, fxfy=False):
    """Free a Navcam camera's cx, cy (and fx, fy with ``fxfy``) and tie them to its eye's offset."""
    if not prob.has_parameter_block(c):
        return
    try:
        prob.set_parameter_block_variable(c)
    except Exception:                               # noqa: BLE001 - it was variable already
        pass
    free = ([0, 1] if fxfy else []) + [2, 3]
    prob.set_manifold(c, pyceres.SubsetManifold(len(c), [i for i in range(len(c)) if i not in free]))
    t_ = keep(PPTie(c.copy(), k, NAVPPCTX['tie'] * max(k, 1e-6)))
    prob.add_residual_block(t_, None, [c, NAVPP[eye]])
    NAVPPCTX['ties'].append((t_, c, eye))
    NAVPPCTX['used'].add(eye)
'''
assert old in s; s = s.replace(old, new, 1)

# 3 the options
old = '''    ap.add_argument('--out', default='joint_out.json')'''
new = '''    ap.add_argument('--nav-pp', default='off', choices=('off', 'free', 'R'),
                    help='18 Dec 2026: the Navcam principal-point offsets as parameters (one per eye for all stations and '
                         'archive frames; R: the right eye alone) - see the head')
    ap.add_argument('--nav-pp-sigma-px', type=float, default=5.0, help='--nav-pp: the prior on each offset (full-res px; 0: none)')
    ap.add_argument('--nav-pp-tie-px', type=float, default=1e-3, help="--nav-pp: how tightly a camera's cx, cy follow the offset (full-res px)")
    ap.add_argument('--nav-pp-cov', action='store_true', help="--nav-pp: the offsets' formal covariance from Ceres, after the result is "
                    "written (it needs the whole problem's factorization: much memory on a large joint; the station jackknife gives the sd)")
    ap.add_argument('--out', default='joint_out.json')'''
assert old in s; s = s.replace(old, new, 1)

# 4 the start of a run
old = '''    PPT_APPLIED.clear(); PPT_SOURCES.clear()
'''
new = '''    PPT_APPLIED.clear(); PPT_SOURCES.clear()
    NAVPP['L'][:] = 0.0; NAVPP['R'][:] = 0.0
    NAVPPCTX.update(mode=a.nav_pp, tie=float(a.nav_pp_tie_px), sigma=float(a.nav_pp_sigma_px), ties=[], used=set())
'''
assert old in s; s = s.replace(old, new, 1)

# 5 the cameras' manifolds
old = '''            if (getattr(a, 'free_fxfy', False) and key_.startswith('N')) or (getattr(a, 'free_fxfy_haz', False) and key_.startswith(('F', 'R'))):
                CAM0[k_] = (key_, c.copy(), c)
                prob.set_manifold(c, pyceres.SubsetManifold(len(c), list(range(2, len(c)))))
            else:
                prob.set_parameter_block_constant(c)
'''
new = '''            fxfy_ = (getattr(a, 'free_fxfy', False) and key_.startswith('N')) or (getattr(a, 'free_fxfy_haz', False) and key_.startswith(('F', 'R')))
            if fxfy_:
                CAM0[k_] = (key_, c.copy(), c)
            if a.nav_pp != 'off' and key_[:2] in ('NL', 'NR'):               # 18 Dec 2026: a station Navcam camera
                nav_pp_free(prob, c, key_[1], float(S_by_tag[k_[0]]['cams'][k_[1]]['width']) / 5120.0, fxfy_)
            elif a.nav_pp != 'off' and k_[0] == 'ARCH' and k_[1] in ARCH and ARCH[k_[1]]['rec'].get('eye') in ('L', 'R'):
                nav_pp_free(prob, c, ARCH[k_[1]]['rec']['eye'], 1.0)        # an archive frame's camera (full-res px)
            elif fxfy_:
                prob.set_manifold(c, pyceres.SubsetManifold(len(c), list(range(2, len(c)))))
            else:
                prob.set_parameter_block_constant(c)
    if a.nav_pp != 'off':
        for e_ in 'LR':
            if e_ in NAVPPCTX['used']:
                if a.nav_pp == 'R' and e_ == 'L':
                    prob.set_parameter_block_constant(NAVPP[e_])
                elif NAVPPCTX['sigma'] > 0:
                    prob.add_residual_block(keep(PPPrior(NAVPPCTX['sigma'])), None, [NAVPP[e_]])
        print(f"--nav-pp {a.nav_pp}: {len(NAVPPCTX['ties'])} Navcam cameras tied to their eye's offset "
              f"(tie {NAVPPCTX['tie']:g} px, prior {NAVPPCTX['sigma']:g} px)", flush=True)
'''
assert old in s; s = s.replace(old, new, 1)

# 6 the result
old = '''    json.dump(rep, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ('cost', 'rms_px', 'deck_rms_by_station', 'deck_points_minus_survey_mm')}, indent=1, default=float))'''
new = '''    if a.nav_pp != 'off':
        fr_ = [e_ for e_ in 'LR' if e_ in NAVPPCTX['used'] and not (a.nav_pp == 'R' and e_ == 'L')]
        sd_, corr_ = {}, None
        tie_ = [float(np.abs(t_.res(c_, NAVPP[e_]) * t_.sig).max()) for t_, c_, e_ in NAVPPCTX['ties']]
        rep['nav_pp'] = {'mode': a.nav_pp, 'unit': 'full-resolution px (5120 x 3840)',
                         'offset_px': {e_: [float(NAVPP[e_][0]), float(NAVPP[e_][1])] for e_ in 'LR'},
                         'formal_sd_px': None, 'correlation': None,
                         'R_minus_L_px': [float(NAVPP['R'][0] - NAVPP['L'][0]), float(NAVPP['R'][1] - NAVPP['L'][1])],
                         'prior_sigma_px': NAVPPCTX['sigma'], 'tie_px': NAVPPCTX['tie'], 'cameras_tied': len(tie_),
                         'by_eye': {e_: sum(1 for x_ in NAVPPCTX['ties'] if x_[2] == e_) for e_ in 'LR'},
                         'largest_tie_residual_px': max(tie_) if tie_ else None}
        print('nav pp:', json.dumps(rep['nav_pp']), flush=True)
        json.dump(rep, open(a.out, 'w'), indent=1, default=float)      # the result is on disk before the covariance is tried
        try:                                       # the formal sd, where asked for and this Ceres build gives a covariance
            if not a.nav_pp_cov:
                fr_ = []
            cv_ = pyceres.Covariance(pyceres.CovarianceOptions())
            prs_ = [(NAVPP[x_], NAVPP[y_]) for i_, x_ in enumerate(fr_) for y_ in fr_[i_:]]
            if fr_ and cv_.compute(prs_, prob):
                C_ = np.zeros((2 * len(fr_), 2 * len(fr_)))
                for i_, x_ in enumerate(fr_):
                    for j_, y_ in enumerate(fr_):
                        if j_ >= i_:
                            b_ = np.asarray(cv_.get_covariance_block(NAVPP[x_], NAVPP[y_]), float).reshape(2, 2)
                            C_[2 * i_:2 * i_ + 2, 2 * j_:2 * j_ + 2] = b_
                            C_[2 * j_:2 * j_ + 2, 2 * i_:2 * i_ + 2] = b_.T
                d_ = np.sqrt(np.clip(np.diag(C_), 0, None))
                sd_ = {x_: [float(d_[2 * i_]), float(d_[2 * i_ + 1])] for i_, x_ in enumerate(fr_)}
                with np.errstate(divide='ignore', invalid='ignore'):
                    corr_ = {'order': [f'{x_}_{q_}' for x_ in fr_ for q_ in ('cx', 'cy')], 'matrix': (C_ / np.outer(d_, d_)).round(3).tolist()}
        except Exception as e_:                    # noqa: BLE001
            print('nav pp: no covariance (%s: %s)' % (type(e_).__name__, e_), flush=True)
        if sd_:
            rep['nav_pp'].update(formal_sd_px=sd_, correlation=corr_)
            print('nav pp (with the formal sd):', json.dumps(rep['nav_pp']), flush=True)
    json.dump(rep, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ('cost', 'rms_px', 'deck_rms_by_station', 'deck_points_minus_survey_mm')}, indent=1, default=float))'''
assert old in s; s = s.replace(old, new, 1)
Path(sys.argv[2]).write_text(s, encoding="utf-8")
