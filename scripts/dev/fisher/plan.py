import numpy as np, pickle
from fisher import Problem
from geom import head_pose, FID, DECK_CENTER, mounts, FH
from plan_geom import in_frame, RIG, ALLT
MO = mounts()
rng = np.random.default_rng(1)

def deck_ties(n=1500):
    d = pickle.load(open('deckblock.pkl', 'rb')); q = np.load('rnav_to_block.npy')
    from fisher import rotv
    R = rotv(q[None, :3])[0]; s = np.exp(q[6]); t = q[3:6]
    P = np.array([p[1] for p in d['nzpts']])
    X = ((P - t) @ R) / s                       # block -> rnav
    keep = (X[:, 2] < -0.9) & (X[:, 2] > -1.6) & (np.abs(X[:, 0]) < 1.3) & (np.abs(X[:, 1]) < 1.1)
    X = X[keep]
    return X[rng.choice(len(X), min(n, len(X)), replace=False)]

def terrain(n=3000, rmin=3.0, rmax=40.0):
    r = np.sqrt(rng.uniform(rmin ** 2, rmax ** 2, n)); a = rng.uniform(0, 2 * np.pi, n)
    return np.c_[r * np.cos(a), r * np.sin(a), rng.normal(0, 0.3, n)]

def workspace(n=400):
    return np.c_[rng.uniform(1.0, 2.6, n), rng.uniform(-1.0, 1.0, n), rng.normal(0, 0.05, n)]

Z_POINTINGS = [(261, 52), (260, 43), (249, 52), (192, 33), (191, 23), (230, 40)]   # (heading, down) deg: 2 targets an eye
WS_POINTINGS = [(0, 45), (0, 60)]

def add_plan(P, Tc=-30.0, dT=20.0, sol=2100, rows=(25, 55), headings=8, z=True, ws=True, fhaz=True, copoint_navcam=True,
             nav_res=1.0, n_deck=1500, n_terr=3000, epochs=('before', 'after'), cold_copoint=False, extra_rows=()):
    """Add the proposed observation to P (frames, obs, points).  Pixel noise: fiducials 0.3 px, ties 0.4 px (Navcam at
    full resolution; nav_res 0.5 = half resolution: noise doubled in full-res px)."""
    global rng
    rng = np.random.default_rng(1)
    sN = 0.3 / nav_res; tN = 0.4 / nav_res
    D = deck_ties(n_deck); TR = terrain(n_terr); WS = workspace()
    pid = {}
    def pt(key, X):
        if key not in pid: pid[key] = P.add_point(X)
        return pid[key]
    Xf = {t: FID[t] for t in ALLT}
    def observe(eyes, hd, dp, T, ep, zst='deck', with_terrain=False, with_ws=False):
        hd, dp = np.radians(hd), np.radians(dp)
        RL, CL = head_pose('NL', hd, dp)
        f = P.add_frame(RL, CL, T, sol)
        for e in eyes:
            R, C = head_pose(e, hd, dp) if e != 'NL' else (RL, CL)
            sig_f, sig_t = (sN, tN) if e in ('NL', 'NR') else (0.3, 0.4)
            ins, _ = in_frame(e, R, C, np.array([Xf[t] for t in ALLT]))
            for t in np.array(ALLT)[ins]:
                P.add_obs(e, f, target=t, sigma=sig_f, zstate=zst, epoch=ep)
            ins, _ = in_frame(e, R, C, D)
            for i in np.flatnonzero(ins): P.add_obs(e, f, point=pt(('d', i), D[i]), sigma=sig_t, zstate=zst, epoch=ep)
            if with_terrain:
                ins, _ = in_frame(e, R, C, TR)
                for i in np.flatnonzero(ins): P.add_obs(e, f, point=pt(('t', i), TR[i]), sigma=sig_t, zstate=zst, epoch=ep)
            if with_ws:
                ins, _ = in_frame(e, R, C, WS)
                for i in np.flatnonzero(ins): P.add_obs(e, f, point=pt(('w', i), WS[i]), sigma=sig_t, zstate=zst, epoch=ep)
        return f
    # the cold two-row 360 (Navcam pairs, full resolution)
    for dp in tuple(rows) + tuple(extra_rows):
        for k in range(headings):
            observe(('NL', 'NR'), 360.0 * k / headings, dp, Tc, 0, with_terrain=True)
    # co-pointed sets before and after
    for j, ep in enumerate(epochs):
        T = Tc if cold_copoint else Tc + dT
        eyes = (('NL', 'NR') if copoint_navcam else ()) + (('ZL', 'ZR') if z else ())
        if not eyes: continue
        for hd, dp in Z_POINTINGS:
            observe(eyes, hd, dp, T, 1 + j)
        if ws:
            for hd, dp in WS_POINTINGS:
                observe(eyes, hd, dp, T, 1 + j, zst='ws', with_ws=True)
    # front Hazcams on the workspace, once per epoch
    if fhaz and ws:
        for j, ep in enumerate(epochs):
            RL, CL = head_pose('NL', 0, np.radians(45))
            f = P.add_frame(RL, CL, Tc + dT, sol, prior_rot_mrad=1e-6, prior_pos_mm=1e-6)   # a dummy head (FHaz on the body)
            for e in ('FL', 'FR'):
                R, C = FH[e]; ins, _ = in_frame('NL', R, C, WS, margin=30)   # FHaz frame 5120x3840 like Navcam
                for i in np.flatnonzero(ins): P.add_obs(e, f, point=pt(('w', i), WS[i]), sigma=0.4, epoch=1 + j)
    return P

def fresh(existing=True):
    if existing:
        P, kept = pickle.load(open('existing_nav.pkl', 'rb'))
        P.gn, P.gp = [], []
    else:
        P = Problem()
    P.fid = FID; P.Rrig0 = MO['NR'][0]; P.setup(DECK_CENTER, MO['NR'][1], {k: MO[k] for k in ('ZL', 'ZR')}, FH)
    return P

def add_existing_ties(P, n_deck=1500, max_per_frame=150, realistic=True):
    """Deck tie points in the archive Navcam deck pairs.  realistic: each point is matched in 3-17 of the pairs that
    have it in frame (pf3's deck joint: 18,251 deck features seen at 3-17 stations), not in all of them."""
    global rng
    rng = np.random.default_rng(2)
    D = deck_ties(n_deck); seen = {}
    for f, fr in enumerate(list(P.frames)):
        for e in ('NL', 'NR'):
            R, C = fr['R0'], fr['C0']
            if e == 'NR':
                R = P.Rrig0 @ R; C = C + fr['R0'].T @ P.nav_rig_t
            ins, _ = in_frame(e, R, C, D)
            for i in np.flatnonzero(ins): seen.setdefault(i, {}).setdefault(f, []).append(e)
    for i, fs in seen.items():
        fl = list(fs)
        if realistic:
            k = int(rng.integers(3, 18))
            if len(fl) > k: fl = list(rng.choice(fl, k, replace=False))
        if len(fl) < 2: continue
        p = P.add_point(D[i])
        for f in fl:
            for e in fs[f]: P.add_obs(e, int(f), point=p, sigma=0.4)
