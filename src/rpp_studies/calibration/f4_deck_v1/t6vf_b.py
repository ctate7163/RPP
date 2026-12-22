"""T6vf2 (21 Dec 2026): T6vf with the sigmas set from the data and with Christian's relaxed frame rule.

Christian, 21 Dec 09:23: "for the vfs, we want enough such that the reduced chi squared is more than 1, correct?" and
09:27: "what if we expand the rule such that we need at least 1 fiducals and 4 vfs in each frame to count in this
analysis. That would give a more realistic range, right?"

pass 1  pointing_split_vf2.py as T6vf (targets 0.35 native px, each VF its own sigma, archive frames with 4+ targets)
sigmas  from pass 1's 6-parameter fits on targets + VFs of the first option: per kind (target, VF) the mean squared
        normalised residual, each image's share corrected by 2n / (2n - 6) for the six fitted parameters; the target
        sigma and every VF sigma are scaled so that the first option's chi2/dof is 1
pass 2  the same frames with those sigmas (strict: 4+ targets in an archive frame)
pass 3  the relaxed rule: at least 1 target and 4 VFs, at least 8 points, the VFs spanning a third of the frame each way
-> OUT\\pass1, pass2_strict, pass3_relaxed, t6vf2_summary.md / .json

    python t6vf_b.py OUT  <the pointing_split_vf2.py arguments without --out>
"""
import csv, json, math, os, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RELAXED = ['--min-targets', '1', '--min-vfs', '4', '--min-points', '8', '--min-span', '0.33']


def run(out, args, extra=()):
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, 'pointing_split_vf2.py'), '--out', out] + list(args) + list(extra)
    print('#', ' '.join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def sigmas(out, option):
    """(target factor, VF factor, numbers) from pass 1's obs_residuals.csv (the TV six fits)."""
    rows = [r for r in csv.DictReader(open(os.path.join(out, 'obs_residuals.csv'))) if r['option'] == option]
    n_img = defaultdict(int)
    for r in rows:
        n_img[r['stem']] += 1
    acc = defaultdict(lambda: [0.0, 0])
    for r in rows:
        n = n_img[r['stem']]
        if 2 * n - 6 <= 0:
            continue
        q = (float(r['du']) ** 2 + float(r['dv']) ** 2) / (2 * float(r['sigma']) ** 2) * (2 * n) / (2 * n - 6)
        acc[r['kind']][0] += q; acc[r['kind']][1] += 1
    f = {k: math.sqrt(s / max(c, 1)) for k, (s, c) in acc.items()}
    return f.get('target', 1.0), f.get('vf', 1.0), {k: dict(factor=f[k], n_obs=acc[k][1]) for k in acc}


def summary(path):
    try:
        return json.load(open(os.path.join(path, 'pointing_split_vf.json')))
    except (OSError, ValueError):
        return None


def main(argv):
    out, args = argv[0], argv[1:]
    opt = next((x.split('=', 1)[0] for i, x in enumerate(args) if i and args[i - 1] == '--option'), 'pf3')
    p1 = os.path.join(out, 'pass1')
    if not os.path.exists(os.path.join(p1, 'obs_residuals.csv')):
        if run(p1, args) != 0:
            return 1
    ft, fv, info = sigmas(p1, opt)
    sig_t = 0.35 * ft
    print(f'sigmas from pass 1 ({opt}): target x {ft:.3f} -> {sig_t:.3f} native px; VFs x {fv:.3f}', flush=True)
    ex = ['--sig-t-native', f'{sig_t:.4f}', '--vf-sigma-scale', f'{fv:.4f}']
    rc2 = run(os.path.join(out, 'pass2_strict'), args, ex)
    rc3 = run(os.path.join(out, 'pass3_relaxed'), args, ex + RELAXED)
    res = dict(option_for_sigmas=opt, target_sigma_native_px=sig_t, vf_sigma_scale=fv, factors=info,
               passes={n: summary(os.path.join(out, n)) for n in ('pass1', 'pass2_strict', 'pass3_relaxed')}, exit=[rc2, rc3])
    json.dump(res, open(os.path.join(out, 't6vf2_summary.json'), 'w'), indent=1, default=float)
    with open(os.path.join(out, 't6vf2_summary.md'), 'w', encoding='utf-8') as fo:
        fo.write(f'# T6vf2\n\nSigmas from pass 1 ({opt}, 6-parameter fits on targets + VFs, corrected for the fitted parameters): '
                 f'target {sig_t:.3f} native px (x {ft:.3f}), VFs x {fv:.3f}.\n\n')
        for n in ('pass1', 'pass2_strict', 'pass3_relaxed'):
            md = os.path.join(out, n, 'pointing_split_vf.md')
            if os.path.exists(md):
                fo.write(f'## {n}\n\n' + open(md, encoding='utf-8').read().split('\n', 1)[1] + '\n')
    return 0 if rc2 == 0 and rc3 == 0 else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
