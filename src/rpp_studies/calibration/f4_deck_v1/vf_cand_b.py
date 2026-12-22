"""New VF candidates for the f4 deck joints (21 Dec 2026): target corners and marked deck features.

Christian, 21 Dec 2026 09:16: "I would help to have more vfs. Use the four corners of the fiducials marks as vfs as with
some other markers on this figure" (the sol 31 frame NLF_0031_0669701705, about 30 red marks).

1 seed      in the sol 31 pair (NLF_0031_0669701705 ... LLJ03 and its NRF): every marked feature (marks_sol0031.json, full-res
            px) and the four strongest corners on the ring of each target seen there are found as corners
            (cornerMinEigenVal + cornerSubPix, as vf_station.find_mark), matched along the epipolar line in the NRF frame by
            normalised cross-correlation, and triangulated.  The NL pose is the frame's resected pose (vic.jsonl); the NR
            pose is the NL pose moved by the D1vf mast chain's NR-from-NL rig.
2 refine    every archive frame of vic.jsonl that sees a seed: the corner within SEARCH px of the prediction (kept within
            KEEP px with enough contrast); each candidate is intersected from all its rays, twice, and a ray more than
            RAY_CUT px off is dropped.
3 write     the old candidates (vf_candidates_f4.json) + the new ones, same format: name, id None, X (m, RNAV), obs
            [{stem, uv (full-res px), res (px), sol, site, drive}], src ("round4 target corner" | "round4 user mark").

    python vf_cand_b.py --vic vic.jsonl --old vf_candidates_f4.json --marks marks_sol0031.json --datadrive D:\\data\\m2020\\datadrive
                        --cmods D:\\rover_blocks\\cmods_f4_seed_pf3 --chain deck_joint_mast_model_D1vf.json --jr jr_D1vf.json
                        --rpp D:\\code\\RPP_f4 --out vf_candidates_f4b.json [--report vf_cand_b.md]
"""
import argparse, glob, json, os, sys
import numpy as np

SEARCH, KEEP, MIN_CONTRAST, RAY_CUT = 10.0, 4.0, 12.0, 2.0
NCC_HALF, NCC_MIN = 15, 0.6
DEPTH_M = (0.5, 4.0)
TARGETS = ('AFT1', 'RPFA1', 'RPFA2', 'TDF1', 'TDF2', 'TDF3', 'TDF4')   # the rigid quadrant targets (no diffusers)
SEED_RES_PX = 2.5                # a seed is kept when it reprojects within this in both eyes (full res)
CORNER_MM = (12.0, 40.0)         # a target corner lies this far from its target's centre
MIN_RAYS = 4                     # a candidate needs this many archive rays (both eyes) to be written


def log(*a):
    print(*a, flush=True)


def to_gray(img):
    g = img.astype(np.float32)
    g = g.mean(2) if g.ndim == 3 else g
    return np.clip(g / max(np.percentile(g, 99.7), 1e-6), 0, 1) ** (1 / 2.2) * 255


def find_mark(g, uvn, rn, avoid=None):
    """vf_station.find_mark: the strongest corner within rn px (native) of uvn, to sub-pixel."""
    import cv2
    H, Wd = g.shape
    x0, y0 = int(round(uvn[0])), int(round(uvn[1])); m = int(np.ceil(rn)) + 6
    if x0 - m < 2 or y0 - m < 2 or x0 + m >= Wd - 2 or y0 + m >= H - 2:
        return None
    patch = g[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1].astype(np.float32)
    lam = cv2.cornerMinEigenVal(patch, 5, 3)
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    lam[np.hypot(xx, yy) > rn] = 0
    k = np.unravel_index(np.argmax(lam), lam.shape)
    if lam[k] <= 0:
        return None
    pt = np.array([[[float(k[1]), float(k[0])]]], np.float32)
    try:
        cv2.cornerSubPix(patch, pt, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    except cv2.error:
        return None
    w = g[max(y0 - 7, 0):y0 + 8, max(x0 - 7, 0):x0 + 8].astype(np.float32)
    p5, p95 = np.percentile(w, [5, 95])
    return dict(uv=[float(pt[0, 0, 0]) - m + x0, float(pt[0, 0, 1]) - m + y0], strength=float(lam[k]), contrast=float(p95 - p5))


def ring_corners(g, c, r_in, r_out, n=4, sep_deg=60.0):
    """The n strongest separated corners in the annulus r_in..r_out (native px) around c."""
    import cv2
    m = int(np.ceil(r_out)) + 6
    x0, y0 = int(round(c[0])), int(round(c[1]))
    H, Wd = g.shape
    if x0 - m < 2 or y0 - m < 2 or x0 + m >= Wd - 2 or y0 + m >= H - 2:
        return []
    patch = g[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1].astype(np.float32)
    lam = cv2.cornerMinEigenVal(patch, 5, 3)
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    rr = np.hypot(xx, yy)
    lam[(rr < r_in) | (rr > r_out)] = 0
    mx = cv2.dilate(lam, np.ones((5, 5), np.uint8))
    cand = np.argwhere((lam == mx) & (lam > 0))
    cand = sorted(cand, key=lambda p: -lam[p[0], p[1]])
    out = []
    for p in cand:
        ang = np.degrees(np.arctan2(p[0] - m, p[1] - m))
        if all(abs((ang - a + 180) % 360 - 180) >= sep_deg for a, _ in out):
            out.append((ang, (float(p[1] - m + x0), float(p[0] - m + y0))))
        if len(out) == n:
            break
    res = []
    for ang, uv in out:
        f = find_mark(g, uv, 3.0)
        if f is not None:
            res.append((ang, f))
    return res


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else -1.0


class Cam:
    """A frame's camera: the law at its temperature, its pose (Xc = R (X - C))."""

    def __init__(self, cmods, eye, T, sol, R, C, scale):
        from rpp.calib.constrain import camera_at
        from rpp.calib.models import load_camera
        from rpp_studies.calibration.fiducials import Projector
        name, par, _ = camera_at(load_camera('N', eye, cmods), T, sol)
        self.p = Projector(name, par)
        self.R, self.C, self.s = np.asarray(R, float), np.asarray(C, float), float(scale)

    def full(self, X):
        Xc = (np.atleast_2d(X) - self.C) @ self.R.T
        uv = np.asarray(self.p(Xc), float).reshape(-1, 2)
        uv[Xc[:, 2] <= 0.2] = np.nan
        return uv

    def native(self, X):
        return (self.full(X) + 0.5) * self.s - 0.5

    def ray(self, uv_native, d0=0.2, d1=6.0):
        """Points along the ray of a native pixel (bisection on depth is not needed: sample the depth range)."""
        from scipy.optimize import least_squares
        uvf = (np.asarray(uv_native, float) + 0.5) / self.s - 0.5

        def r_(q):
            Xc = np.array([q[0], q[1], 1.0])
            return np.asarray(self.p(Xc[None]), float)[0] - uvf
        q = least_squares(r_, [0.0, 0.0], x_scale=[0.5, 0.5]).x
        d = self.R.T @ np.array([q[0], q[1], 1.0])
        return self.C, d / np.linalg.norm(d)


def intersect(rays):
    """Least-squares point nearest to all rays [(C, d)]."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for C, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C
    return np.linalg.solve(A, b)


def refine(X, cams_obs, cams, iters=3):
    """cams_obs: {stem: uv_full}; minimise the reprojection error of X (Gauss-Newton by scipy)."""
    from scipy.optimize import least_squares
    keys = list(cams_obs)

    def r_(x):
        return np.concatenate([cams[k].full(x)[0] - cams_obs[k] for k in keys])
    s = least_squares(r_, X, loss='soft_l1', f_scale=1.0)
    res = r_(s.x).reshape(-1, 2)
    return s.x, {k: float(np.hypot(*res[i])) for i, k in enumerate(keys)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('vic', 'old', 'marks', 'datadrive', 'cmods', 'chain', 'jr', 'rpp', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--report', default='')
    ap.add_argument('--seed-stem', default='NLF_0031_0669701705_000RAD_N0031044NCAM00600_0A00LLJ03')
    ap.add_argument('--seed-only', action='store_true', help='stop after the seed (the test of the sol 31 pair)')
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.rpp, 'src'))
    from rpp.labels import read_pds
    from rpp.mast import chain_pose
    from rpp_studies.calibration.fiducials import SURVEY_MECH_MM, MECH_TO_NAV_MM, UNSURVEYED_NAV_MM
    vic = [json.loads(l) for l in open(a.vic)]
    vic = [r for r in vic if 'R' in r]
    byst = {r['stem']: r for r in vic}
    chain = json.load(open(a.chain))
    chain = chain if 'params' in chain else chain['chain']
    jr = json.load(open(a.jr))
    tgt = {k: (np.asarray(v, float) + MECH_TO_NAV_MM) / 1000.0 for k, v in SURVEY_MECH_MM.items()}
    tgt.update({k: np.asarray(v, float) / 1000.0 for k, v in UNSURVEYED_NAV_MM.items()})
    for k, dmm in (jr.get('deck_points_minus_survey_mm') or {}).items():
        if k in tgt:
            tgt[k] = tgt[k] + np.asarray(dmm, float) / 1000.0
    files = {}

    def img_of(stem, sol):
        if stem not in files:
            hits = glob.glob(os.path.join(a.datadrive, f'{int(sol):05d}', '**', stem + '.IMG'), recursive=True)
            files[stem] = hits[0] if hits else None
        return files[stem]

    # ---------------------------------------------------------------- 1 seed in the sol 31 pair
    sL = byst[a.seed_stem]
    stemR = 'NRF' + a.seed_stem[3:-5]
    pR = sorted(glob.glob(os.path.join(a.datadrive, f"{sL['sol']:05d}", '**', stemR + '*.IMG'), recursive=True))
    pR = [p for p in pR if os.path.basename(p)[:-4][:-2] == stemR[:-2] or True]
    pR = [p for p in pR if '_000RAD_' in p or True]
    pR = [p for p in pR if os.path.getsize(p) == os.path.getsize(img_of(a.seed_stem, sL['sol']))] or pR
    if not pR:
        log('no NRF partner of the seed frame'); return 2
    _, imL = read_pds(img_of(a.seed_stem, sL['sol'])); _, imR = read_pds(pR[0])
    gL, gR = to_gray(imL), to_gray(imR)
    camL = Cam(a.cmods, 'L', sL['T'], sL['sol'], sL['R'], sL['C'], imL.shape[1] / 5120.0)
    RL, CL = chain_pose(chain, 'L', sL['az'], sL['el'], sL['T'])
    RR, CR = chain_pose(chain, 'R', sL['az'], sL['el'], sL['T'])
    Rrel = RR @ RL.T                                   # NR <- NL (chain)
    dC = RL @ (CR - CL)                                # NR centre in NL axes
    RvL, CvL = np.asarray(sL['R']), np.asarray(sL['C'])
    camR = Cam(a.cmods, 'R', sL['T'], sL['sol'], Rrel @ RvL, CvL + RvL.T @ dC, imR.shape[1] / 5120.0)
    sv = camL.s
    marks = json.load(open(a.marks))
    seeds = []                                          # (name, src, uvL native, target centre or None)
    for i, m in enumerate(marks['marks']):
        f = find_mark(gL, np.array(m['uv_full']) * sv, 10.0 * sv)
        if f and f['contrast'] > MIN_CONTRAST:
            seeds.append((f"VFU{i + 1:02d}", 'round4 user mark', f['uv'], None))
    r_mm = float(marks.get('target_ring_mm', 0)) or None
    for name, X in tgt.items():
        if name not in TARGETS:
            continue
        uv = camL.native(X)[0]
        if not np.all(np.isfinite(uv)) or not (40 < uv[0] < gL.shape[1] - 40 and 40 < uv[1] < gL.shape[0] - 40):
            continue
        # the ring radius in px: from the 3-D radius (target_ring_mm) at the target's range, else 30 px
        rng = float(np.linalg.norm(X - CvL))
        fpx = 0.5 * (camL.p.params[0] + camL.p.params[1]) * sv
        rpx = (r_mm / 1000.0) * fpx / rng if r_mm else 30.0 * sv
        cs = sorted(ring_corners(gL, uv, 0.55 * rpx, 1.35 * rpx), key=lambda t: t[0] % 360)
        for q, (ang, f) in enumerate(cs, 1):
            if f['contrast'] > MIN_CONTRAST:
                seeds.append((f"{name}c{q}", 'round4 target corner', f['uv'], X))
    log(f'seed: {len(seeds)} features found in {a.seed_stem}')
    new = []
    H_ = NCC_HALF
    for name, src, uvL, Xt in seeds:
        C0, d = camL.ray(uvL)
        x0, y0 = int(round(uvL[0])), int(round(uvL[1]))
        tL = gL[y0 - H_:y0 + H_ + 1, x0 - H_:x0 + H_ + 1]
        if tL.shape != (2 * H_ + 1, 2 * H_ + 1):
            continue
        best = (-1, None, None)
        if Xt is not None:                              # a target corner: only near the target's range
            zt = float((Xt - C0) @ d)
            zs = np.linspace(zt - 0.06, zt + 0.06, 241)
        else:
            zs = np.geomspace(*DEPTH_M, 400)
        for z in zs:
            uvR = camR.native(C0 + z * d)[0]
            if not np.all(np.isfinite(uvR)):
                continue
            xr, yr = int(round(uvR[0])), int(round(uvR[1]))
            tR = gR[yr - H_:yr + H_ + 1, xr - H_:xr + H_ + 1]
            if tR.shape != tL.shape:
                continue
            c = ncc(tL, tR)
            if c > best[0]:
                best = (c, z, uvR)
        if best[0] < NCC_MIN:
            log(f'  {name}: no match in the NRF frame (ncc {best[0]:.2f})'); continue
        fR = find_mark(gR, best[2], 4.0 * sv)
        if fR is None:
            continue
        X = intersect([camL.ray(uvL), camR.ray(fR['uv'])])
        resL = float(np.hypot(*((camL.native(X)[0]) - uvL))); resR = float(np.hypot(*((camR.native(X)[0]) - fR['uv'])))
        sf = camL.s
        why = ''
        if max(resL, resR) / sf > SEED_RES_PX:
            why = 'reprojects off'
        if Xt is not None and not (CORNER_MM[0] <= np.linalg.norm(X - Xt) * 1000 <= CORNER_MM[1]):
            why = f'{np.linalg.norm(X - Xt) * 1000:.0f} mm from its target'
        log(f'  {name}: ncc {best[0]:.2f}, range {best[1]:.2f} m, X {np.round(X * 1000, 1).tolist()} mm, res L {resL:.2f} R {resR:.2f} px'
            + (f' - left out ({why})' if why else ''))
        if why:
            continue
        new.append(dict(name=name, src=src, X=X, seed=dict(L=uvL, R=fR['uv'], ncc=best[0], resL=resL, resR=resR)))
    # one per place: a user mark within 15 mm of another seed or of an old candidate is left out
    old = json.load(open(a.old))
    oldX = np.array([c['X'] for c in old])
    keep = []
    for c in new:
        dold = np.min(np.linalg.norm(oldX - c['X'], axis=1)) * 1000
        dnew = min([np.linalg.norm(c['X'] - k['X']) * 1000 for k in keep] or [1e9])
        if dold < 5.0 or dnew < 5.0:
            log(f"  {c['name']}: within 5 mm of a candidate already there ({dold:.1f} / {dnew:.1f} mm) - left out"); continue
        keep.append(c)
    new = keep
    if a.seed_only:
        json.dump([dict(name=c['name'], src=c['src'], X=c['X'].tolist(), seed=c['seed']) for c in new], open(a.out, 'w'), indent=1)
        log(f'seed only: {len(new)} written to {a.out}'); return 0
    # ---------------------------------------------------------------- 2 refine over the archive frames
    cams, obs = {}, {c['name']: {} for c in new}
    for k, r in enumerate(vic):
        p = img_of(r['stem'], r['sol'])
        if not p:
            continue
        cam = None
        pred = {}
        for c in new:
            if cam is None:
                cam = Cam(a.cmods, r['eye'], r.get('T'), r['sol'], r['R'], r['C'], float(r['scale']))
            uv = cam.native(c['X'])[0]
            if np.all(np.isfinite(uv)):
                pred[c['name']] = uv
        if not pred:
            continue
        _, im = read_pds(p)
        g = to_gray(im)
        inside = {n: u for n, u in pred.items() if 20 < u[0] < g.shape[1] - 20 and 20 < u[1] < g.shape[0] - 20}
        for n, u in inside.items():
            f = find_mark(g, u, SEARCH * cam.s)
            if f is None:
                continue
            if np.hypot(*(np.array(f['uv']) - u)) / cam.s < KEEP and f['contrast'] > MIN_CONTRAST:
                obs[n][r['stem']] = (np.array(f['uv']) + 0.5) / cam.s - 0.5
                cams[r['stem']] = cam
        if k % 50 == 0:
            log(f'  archive {k + 1}/{len(vic)}: {sum(len(v) for v in obs.values())} marks so far')
    out = list(old)
    rows = []
    for c in new:
        o = obs[c['name']]
        if len(o) < MIN_RAYS:
            rows.append((c['name'], c['src'], len(o), None, 'too few rays')); continue
        X, res = refine(c['X'], o, cams)
        good = {k: v for k, v in o.items() if res[k] < RAY_CUT}
        if len(good) < MIN_RAYS:
            rows.append((c['name'], c['src'], len(good), None, 'too few rays after the cut')); continue
        X, res = refine(X, good, cams)
        rms = float(np.sqrt(np.mean(np.square(list(res.values())))))
        ob = []
        for k, uv in good.items():
            r = byst[k]
            ob.append(dict(stem=k, uv=[float(uv[0]), float(uv[1])], res=res[k], sol=r['sol'], site=r.get('site'), drive=r.get('drive')))
        out.append(dict(name=c['name'], id=None, X=[float(v) for v in X], obs=ob, src=c['src']))
        rows.append((c['name'], c['src'], len(good), rms, 'written'))
    json.dump(out, open(a.out, 'w'))
    nw = sum(1 for r in rows if r[4] == 'written')
    log(f'written: {len(out)} candidates ({len(old)} old + {nw} new) -> {a.out}')
    if a.report:
        with open(a.report, 'w', encoding='utf-8') as fo:
            fo.write(f'# New VF candidates (vf_cand_b.py)\n\n{nw} of {len(new)} seeds written; {len(old)} old candidates kept.\n\n')
            fo.write('| name | source | archive rays | rms px | result |\n|---|---|---|---|---|\n')
            for n, s, k, rms, v in rows:
                fo.write(f"| {n} | {s} | {k} | {'' if rms is None else f'{rms:.2f}'} | {v} |\n")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
