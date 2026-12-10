"""Task: how well do the archive deck pans (the rover-deck block: Mastcam-Z 34 mm + Navcam, real tie tracks) and the
surveyed targets constrain the Navcam vs Mastcam-Z 34 mm vertical scale (aspect)?"""
import numpy as np, pickle, json, sys, time
from fisher import Problem, rotv
from geom import FID, DECK_CENTER, mounts, FH
from plan_geom import in_frame, RIG
MO = mounts()
d = pickle.load(open('deckblock.pkl', 'rb')); q = np.load('rnav_to_block.npy')
Rq = rotv(q[None, :3])[0]; tq = q[3:6]
rng = np.random.default_rng(3)

def build(use_ties=True, use_fid=True, n_pts=8000, add_archive=False, nav_in_block=True):
    if add_archive:
        P, kept = pickle.load(open('existing_nav.pkl', 'rb')); P.gn, P.gp = [], []
        for f in P.frames: f['T'] = -20.0; f['sol'] = 1000
    else:
        P = Problem()
    P.fid = FID; P.Rrig0 = MO['NR'][0]; P.setup(DECK_CENTER, MO['NR'][1], {k: MO[k] for k in ('ZL', 'ZR')}, FH)
    P.extra_priors = {'NL.a': 1e-6, 'NL.b': 1e-6, 'NR.a': 1e-6, 'NR.b': 1e-6, 'rig.': 1e-6, 'ZL.m': 1e-6, 'ZR.m': 1e-6,
                      'deck.alpha': 1e-6}
    fmap = {}
    for iid, (name, cid, R, t) in d['imgs'].items():
        model, w, h, pp = d['cams'][cid]
        e = name[:2]
        if e in ('ZL', 'ZR') and not (4500 < pp[0] < 4950): continue          # 34 mm only
        if e in ('NL', 'NR') and not nav_in_block: continue
        Rc = R @ Rq; tc = R @ tq + t; C = -Rc.T @ tc
        if e == 'NL': RL, CL = Rc, C
        elif e == 'NR': RL = MO['NR'][0].T @ Rc; CL = C - RL.T @ MO['NR'][1]
        else: RL = MO[e][0].T @ Rc; CL = C - RL.T @ MO[e][1]
        fmap[iid] = (P.add_frame(RL, CL, -20.0, 1000), e, cid, Rc, C)
    nobs_f = 0
    if use_fid:
        X = np.array([FID[t] for t in RIG])
        for iid, (f, e, cid, Rc, C) in fmap.items():
            ins, _ = in_frame(e, Rc, C, X)
            for tg in np.array(RIG)[ins]:
                P.add_obs(e, f, target=tg, sigma=0.3, zstate=str(cid)); nobs_f += 1
    if use_ties:
        pts = d['nzpts']; sel = rng.choice(len(pts), min(n_pts, len(pts)), replace=False)
        for k in sel:
            pid_, xyz, tr = pts[k]
            obs = [(fmap[i][0], fmap[i][1], fmap[i][2]) for i, xy in tr if i in fmap]
            es = set(o[1][0] for o in obs)
            if len(obs) < 2 or not ({'N', 'Z'} <= es): continue
            Xr = Rq.T @ (np.asarray(xyz) - tq)
            p = P.add_point(Xr)
            for f, e, cid in obs: P.add_obs(e, f, point=p, sigma=0.4, zstate=str(cid))
    P.declare()
    return P, nobs_f

def aspect_rows(P, C, names):
    from report import evaluate, corr
    r = evaluate(P, C, names)
    out = {k: v for k, v in r.items() if 'aspect' in k or 'focal fx' in k}
    for a, b in (('NL.fy', 'ZL.aspect'), ('NL.fy', 'ZR.aspect'), ('ZL.aspect', 'ZR.aspect')):
        if a in names and b in names: out[f'corr {a} {b}'] = corr(C, names, a, b)
    return out

if __name__ == '__main__':
    S = {}
    for tag, kw in (('block: ties + targets', {}), ('block: targets only', dict(use_ties=False)),
                    ('block: ties only', dict(use_fid=False)), ('block + archive Navcam deck pairs', dict(add_archive=True))):
        t = time.time(); P, nf = build(**kw)
        names, C = P.covariance([n for n in P.gn if 'aspect' in n or n.split('.')[-1] in ('fx', 'fy') or n.startswith(('NL.', 'NR.'))])
        S[tag] = aspect_rows(P, C, names)
        S[tag]['_n'] = dict(frames=len(P.frames), obs=len(P.obs), points=P.npt, target_obs=nf,
                            z_frames=int(sum(1 for o in set((o['frame'], o['cam']) for o in P.obs) if o[1][0] == 'Z')), s=round(time.time() - t))
        print(tag, json.dumps(S[tag], default=float), flush=True)
    json.dump(S, open('res_existing_z.json', 'w'), indent=1, default=float)
