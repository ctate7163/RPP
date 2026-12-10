import numpy as np, json, time, sys
from plan import fresh, add_plan
from report import evaluate, corr
from geom import FID
u = FID['LDIFF'] - FID['RDIFF']; L = np.linalg.norm(u); u = u / L

def bar_combo(dT, e0=0, e1=1):
    co = {}
    for a, c in zip("xyz", u):
        co[f"LDIFF.e{e1}.{a}"] = co.get(f"LDIFF.e{e1}.{a}", 0) + c * 1e-3 / L * 1e6 / dT
        co[f"RDIFF.e{e1}.{a}"] = co.get(f"RDIFF.e{e1}.{a}", 0) - c * 1e-3 / L * 1e6 / dT
        co[f"LDIFF.e{e0}.{a}"] = co.get(f"LDIFF.e{e0}.{a}", 0) - c * 1e-3 / L * 1e6 / dT
        co[f"RDIFF.e{e0}.{a}"] = co.get(f"RDIFF.e{e0}.{a}", 0) + c * 1e-3 / L * 1e6 / dT
    return co

def run(tag, existing=True, pointing='free', jitter=None, plan_grouping='epoch', **kw):
    t = time.time()
    P = fresh(existing)
    if jitter is not None:
        P.jit_sd = jitter
        for f in P.frames: f['grp'] = int(f['sol'])          # archive pairs: one group per sol
    ties = kw.pop('existing_ties', False)
    if existing and ties:
        from plan import add_existing_ties; add_existing_ties(P)
    n0 = len(P.frames)
    if kw.pop('plan', True): add_plan(P, **kw)
    if jitter is not None:
        for i, f in enumerate(P.frames[n0:]):
            f['grp'] = 100000 + (i if plan_grouping == 'frame' else (0 if f['T'] == kw.get('Tc', -30.0) else 1))
    P.declare()
    pr, pp = (1e3, 1e3) if pointing == 'free' else (15 * np.pi / 180, 0.44)
    for f in P.frames:
        if f['pr'] > 1e-3: f['pr'], f['pp'] = pr, pp
    names, C = P.covariance([n for n in P.gn if not n.startswith('jit.')])
    dT = kw.get('dT', 20.0) if not kw.get('cold_copoint') else 0
    extra = {'bar thermal (ppm/C)': bar_combo(dT)} if dT else {}
    r = evaluate(P, C, names, extra)
    for a, b in (('rig.dT.y', 'NR.bx'), ('rig.dT.y', 'NL.bx'), ('deck.alpha', 'NL.ax'), ('NL.fy', 'ZL.aspect'), ('NL.fx', 'NL.fy')):
        if a in names and b in names: r[f'corr {a} {b}'] = corr(C, names, a, b)
    r['_n'] = dict(frames=len(P.frames), obs=len(P.obs), points=P.npt, seconds=round(time.time() - t))
    print('==', tag, r['_n'], flush=True)
    return r

if __name__ == '__main__':
    S = json.load(open('res_plan.json'))
    J = (44.3, 18.5, 62.8)
    S['R existing + matched deck ties'] = run('R existing', plan=False, existing_ties=True, jitter=J)
    S['R existing + matched deck ties + plan'] = run('R plan', existing_ties=True, jitter=J)
    S['R existing + matched deck ties + plan, no contrast'] = run('R plan nocontrast', existing_ties=True, jitter=J, cold_copoint=True)
    S['R existing + matched deck ties + plan, no Mastcam-Z'] = run('R plan noZ', existing_ties=True, jitter=J, z=False)
    S['R existing + matched deck ties + plan, one row'] = run('R plan one row', existing_ties=True, jitter=J, rows=(25,))
    json.dump(S, open('res_plan.json', 'w'), indent=1)
    sys.exit(0)
    S['J existing + deck ties'] = run('J existing ties', plan=False, existing_ties=True, jitter=J)
    S['J existing + deck ties + plan (rig steady within an epoch)'] = run('J plan epoch', existing_ties=True, jitter=J)
    S['J existing + deck ties + plan (rig jitters every frame)'] = run('J plan frame', existing_ties=True, jitter=J, plan_grouping='frame')
    S['J existing + deck ties + plan, no contrast (epoch)'] = run('J plan nocontrast', existing_ties=True, jitter=J, cold_copoint=True)
    json.dump(S, open('res_plan.json', 'w'), indent=1)
    sys.exit(0)
    S['existing + deck ties'] = run('existing ties', plan=False, existing_ties=True)
    S['existing + deck ties + plan'] = run('existing ties + plan', existing_ties=True)
    S['existing + deck ties + plan, no temperature contrast'] = run('existing ties + plan no contrast', existing_ties=True, cold_copoint=True)
    json.dump(S, open('res_plan.json', 'w'), indent=1)
    sys.exit(0)
    S['existing'] = run('existing', plan=False)
    S['plan only'] = run('plan only', existing=False)
    S['existing + plan'] = run('existing + plan')
    S['+ plan, no Mastcam-Z'] = run('no Z', z=False)
    S['+ plan, 360 only (no co-pointed)'] = run('360 only', z=False, copoint_navcam=False, ws=False, fhaz=False)
    S['+ plan, one 360 row (25 deg)'] = run('one row', rows=(25,))
    S['+ plan, no temperature contrast'] = run('no contrast', cold_copoint=True)
    S['+ plan, dT 10 C'] = run('dT10', dT=10.0)
    S['+ plan, dT 30 C'] = run('dT30', dT=30.0)
    S['+ plan, 360 at half resolution'] = run('half res', nav_res=0.5)
    S['existing (chain priors)'] = run('existing chain', plan=False, pointing='chain')
    S['existing + plan (chain priors)'] = run('existing + plan chain', pointing='chain')
    json.dump(S, open('res_plan.json', 'w'), indent=1)
