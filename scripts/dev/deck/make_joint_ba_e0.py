"""Makes joint_ba_e0.py from joint_ba.py (the deck package's, 1 Dec 2026): --nav-e0."""
import re, sys
from pathlib import Path
src = Path(sys.argv[1]).read_text(encoding="utf-8")
s = src

# 1 the head
old = '''"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
new = '''
2 Dec 2026 (Christian: "A free e0 for the Navcam in the deck joint. Targets at 1-2 m give about 0.16 mm sensitivity per
observation"; pf3's final tests).  This file is joint_ba.py of 1 Dec with one option more; joint_ba.py is unchanged:
  --nav-e0 free|MM   the Navcam's entrance pupil moves along the optical axis with the field angle (CAHVORE's e0):
                     the ray at angle theta leaves from s(theta) = (theta / sin theta - 1) e0 ahead of the center
                     (about e0 theta^2 / 6).  One e0 (m) for both eyes, free or held at MM millimeters.  It acts on the
                     Navcam observations within --nav-e0-near-m of their camera at the start (default 3 m: the deck
                     targets, deck features, VF marks and bar ends; further out the shift is under 0.05 px per mm of e0
                     and the free terrain points take it up).  Those observations are costed in Python (numeric
                     Jacobian) - the same residual as pycolmap's at e0 = 0.  The result's "nav_e0" has the value, its sd
                     from the covariance where Ceres gives one, and the count of observations it acts on.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))'''
assert old in s; s = s.replace(old, new, 1)

# 2 the cost
old = '''KEEP = []
'''
new = '''KEEP = []
E0 = np.zeros(1)                 # the Navcam's entrance-pupil term e0 (m), one for both eyes
E0CTX = {'mode': 'off', 'near': 3.0, 'cam': None, 'nav_ids': None, 'n': 0, 'n_far': 0, 'proj': {}}


def pupil_s(theta, e0):
    """s(theta) of the entrance pupil along the axis for CAHVORE's e0 (e1 = e2 = 0)."""
    th = float(theta)
    g = th / np.sin(th) - 1.0 if abs(th) > 1e-4 else th * th / 6.0
    return g * e0


def pupil_point(Xc, e0):
    """The camera-frame point as a central camera sees it from the moved pupil: (x, y, z - s(theta))."""
    if e0 == 0.0:
        return Xc
    lam = float(np.hypot(Xc[0], Xc[1])); s_ = 0.0
    for _ in range(6):
        s_ = pupil_s(np.arctan2(lam, Xc[2] - s_), e0)
    return np.array([Xc[0], Xc[1], Xc[2] - s_])


def _is_nav_cam(arr):
    """Is this camera block a Navcam's (a station's NL / NR camera, or an archive frame's)?  Remembered by block."""
    seen = E0CTX['nav_ids']
    if seen is None:
        seen = E0CTX['nav_ids'] = {}
    if id(arr) not in seen:
        for key, c_ in (E0CTX['cam'] or {}).items():
            if id(c_) in seen:
                continue
            if key[0] == 'ARCH':
                seen[id(c_)] = True
            else:
                k_ = (S_by_tag.get(key[0]) or {}).get('cams', {}).get(key[1]) or {}
                seen[id(c_)] = str(k_.get('key', '')).startswith('N')
        seen.setdefault(id(arr), False)
    return seen[id(arr)]


def _projector(name, cp):
    k = (name, cp.tobytes())
    pj = E0CTX['proj'].get(k)
    if pj is None:
        if len(E0CTX['proj']) > 20000:
            E0CTX['proj'].clear()
        pj = E0CTX['proj'][k] = F.Projector(name, [float(v) for v in cp], 5120, 3840)
    return pj


def _reproj(prob, kind, model, cov, uv, loss, blocks):
    """prob.add_residual_block of a reprojection cost (kind '' or 'Rig'): pycolmap's - or, with --nav-e0, for a Navcam
    observation within --nav-e0-near-m of its camera, the same residual seen from the moved entrance pupil (E0 is one
    more parameter block)."""
    plain = lambda: prob.add_residual_block(keep(getattr(cf, kind + 'ReprojErrorCost')(model, cov, uv)), loss, blocks)
    if E0CTX['mode'] == 'off':
        return plain()
    if not _is_nav_cam(blocks[-1]):
        return plain()
    rigged = kind == 'Rig'

    def cam_point(ps):
        p = ps[2] if rigged else ps[1]
        R, t = qR(p), p[4:7]
        if rigged:
            R, t = qR(ps[1]) @ R, qR(ps[1]) @ t + ps[1][4:7]
        return R @ ps[0] + t
    if float(np.linalg.norm(cam_point([np.asarray(b, float) for b in blocks]))) > E0CTX['near']:
        E0CTX['n_far'] += 1
        return plain()
    name = model.name if hasattr(model, 'name') else str(model)
    sig = float(np.sqrt(np.asarray(cov, float)[0, 0])); uv_ = np.asarray(uv, float).copy()

    def fun(ps):
        Xc = pupil_point(cam_point(ps), float(ps[-1][0]))
        return (_projector(name, ps[-2])(Xc[None])[0] - uv_) / sig
    E0CTX['n'] += 1
    return prob.add_residual_block(keep(PyCost(fun, [len(b) for b in blocks] + [1], 2)), loss, list(blocks) + [E0])
'''
assert old in s; s = s.replace(old, new, 1)

# 3 every reprojection residual through _reproj
pat = re.compile(r"prob\.add_residual_block\(cf\.(Rig)?ReprojErrorCost\(([^()]*)\),")
n = len(pat.findall(s))
s = pat.sub(lambda m: f"_reproj(prob, '{m.group(1) or ''}', {m.group(2)},", s)
assert n >= 8 and "cf.ReprojErrorCost(" not in s.replace("getattr(cf, kind + 'ReprojErrorCost')", ""), n
print("reprojection sites:", n)

# 4 the options
old = '''    ap.add_argument('--out', default='joint_out.json')'''
new = '''    ap.add_argument('--nav-e0', default='off', help="2 Dec 2026: the Navcam's entrance-pupil term e0 - off, free, or a value in mm (held)")
    ap.add_argument('--nav-e0-near-m', type=float, default=3.0, help='--nav-e0: it acts on the Navcam observations within this range of their camera')
    ap.add_argument('--out', default='joint_out.json')'''
assert old in s; s = s.replace(old, new, 1)

old = '''    prob = pyceres.Problem()
    OBS.clear(); OBS.update(tie=[], deck=[], ctx=None)'''
new = '''    prob = pyceres.Problem()
    E0[:] = 0.0
    E0CTX.update(mode='off' if a.nav_e0 == 'off' else 'free' if a.nav_e0 == 'free' else 'held', near=float(a.nav_e0_near_m),
                 cam=None, nav_ids=None, n=0, n_far=0, proj={})
    if E0CTX['mode'] == 'held':
        E0[0] = float(a.nav_e0) * 1e-3
    OBS.clear(); OBS.update(tie=[], deck=[], ctx=None)'''
assert old in s; s = s.replace(old, new, 1)

old = '''    cam, pose, rigblk, rigkey = {}, {}, {}, {}
'''
new = '''    cam, pose, rigblk, rigkey = {}, {}, {}, {}
    E0CTX['cam'] = cam
'''
assert old in s; s = s.replace(old, new, 1)

old = '''    # ---- solve
    opt = pyceres.SolverOptions()'''
new = '''    if E0CTX['mode'] != 'off':
        print(f"--nav-e0 {a.nav_e0}: {E0CTX['n']} Navcam observations within {E0CTX['near']:g} m seen from the moved pupil "
              f"({E0CTX['n_far']} further out as before)", flush=True)
        if E0CTX['mode'] == 'held' and prob.has_parameter_block(E0):
            prob.set_parameter_block_constant(E0)
    # ---- solve
    opt = pyceres.SolverOptions()'''
assert old in s; s = s.replace(old, new, 1)

old = '''    rep['args'] = {k: v for k, v in vars(a).items()}'''
new = '''    rep['args'] = {k: v for k, v in vars(a).items()}
    if E0CTX['mode'] != 'off':
        sd_ = None
        if E0CTX['mode'] == 'free' and prob.has_parameter_block(E0):
            try:                                   # the formal sd, where this Ceres build gives a covariance
                cv_ = pyceres.Covariance(pyceres.CovarianceOptions())
                if cv_.compute([(E0, E0)], prob):
                    sd_ = float(np.sqrt(np.asarray(cv_.get_covariance_block(E0, E0), float).ravel()[0]))
            except Exception as e_:                # noqa: BLE001
                print('nav e0: no covariance (%s: %s)' % (type(e_).__name__, e_), flush=True)
        th_ = np.radians([20.0, 40.0, 48.0, 60.0])
        rep['nav_e0'] = {'mode': E0CTX['mode'], 'e0_mm': float(E0[0] * 1e3), 'sd_mm': None if sd_ is None else sd_ * 1e3,
                         'observations': E0CTX['n'], 'observations_further_out': E0CTX['n_far'], 'near_m': E0CTX['near'],
                         'pupil_shift_mm': {f'{np.degrees(t_):.0f} deg': float(pupil_s(t_, E0[0]) * 1e3) for t_ in th_}}
        print('nav e0:', json.dumps(rep['nav_e0']), flush=True)'''
assert old in s; s = s.replace(old, new, 1)

# 5 the report's own residuals, seen from the moved pupil too
old = '''        X = np.array([OBS[kind][i][2] for i in idx]); uv = np.array([OBS[kind][i][3] for i in idx])
        out[idx] = (pj((R @ X.T).T + tt) - uv) * im['scale']'''
new = '''        X = np.array([OBS[kind][i][2] for i in idx]); uv = np.array([OBS[kind][i][3] for i in idx])
        Xc_ = (R @ X.T).T + tt
        if E0[0] != 0.0 and str(c['key']).startswith('N'):
            Xc_ = np.array([pupil_point(x_, float(E0[0])) if np.linalg.norm(x_) <= E0CTX['near'] else x_ for x_ in Xc_])
        out[idx] = (pj(Xc_) - uv) * im['scale']'''
assert old in s; s = s.replace(old, new, 1)
Path(sys.argv[2]).write_text(s, encoding="utf-8")
