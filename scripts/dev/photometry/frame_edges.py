"""Frame edges against the blend of every frame (Christian, 5 Dec 2026: "the disagreement between frame edges, which
si probably visible in the wide fov ecams and possible z34. study this and keep track of it").

For every frame of a station that has its photometry maps (``photometry/<frame>.npz``) and the model rendered from its
own pose (``photometry_jpg/<frame>_rad.jpg`` with ``_rad_render.jpg`` or ``_render.jpg``; else ``_image.jpg``):
ln(frame / render) on sunlit measured terrain (surface 1, shadow 1, both pictures under the tone curve's knee), blurred
8 px, the frame's center (r < 0.35 of the half diagonal) taken out - so a frame's own gain is out and what is left is
where the frame leaves the blend of its neighbors.  Per frame: the radial profile (green), the four edge strips, the
slopes against the phase and emission angles, red against blue at r > 0.8.  The render holds the frame itself where it
is the best view, so the numbers are a lower bound.

    python scripts/dev/photometry/frame_edges.py D:\\rover_blocks\\single_sites Sol0052 Sol1965 ... [--out edges.json]
"""
import glob, json, sys, os, numpy as np, cv2
args = [a for a in sys.argv[1:] if not a.startswith('--')]
B = args[0].rstrip('/\\') + '/'
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'frame_edges.json'
out = {}
def one(S, stem):
    pj = B + S + '/photometry_jpg/' + stem
    a = b = None
    for fa, fb in (('_rad.jpg', '_rad_render.jpg'), ('_rad.jpg', '_render.jpg'), ('_image.jpg', '_render.jpg')):
        if os.path.isfile(pj + fa) and os.path.isfile(pj + fb):
            a, b, pair = cv2.imread(pj + fa), cv2.imread(pj + fb), fa[1:-4] + ' / ' + fb[1:-4]; break
    f = B + S + '/photometry/' + stem + '.npz'
    if a is None or not os.path.isfile(f): return None
    z = np.load(f, allow_pickle=True); h, w = a.shape[:2]
    if b.shape[:2] != (h, w): b = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    rs = lambda k: cv2.resize(z[k].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    surf = rs('surface') == 1; sh = rs('shadow') != 1; ph = rs('phase'); em = rs('emission'); inc = rs('incidence')
    lin = lambda x: (x.max(2) < 160) & (x.min(2) > 14)
    ok = surf & ~sh & (ph >= 0) & (em >= 0) & (em < 86) & (inc >= 0) & (inc < 85) & lin(a) & lin(b)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    A = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 8); R = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 8)
    lr = np.log(np.maximum(A, 1) / np.maximum(R, 1))                    # B, G, R
    yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / np.hypot(w / 2, h / 2)
    cen = ok & (r < 0.35)
    if cen.sum() < 20000 or ok.sum() < 100000: return {"skipped": "too little sunlit terrain", "ok_px": int(ok.sum()), "pair": pair}
    lr = lr - np.median(lr[cen], axis=0)
    g = lr[..., 1]
    bins = np.linspace(0, 1, 11)
    prof = [float(np.median(g[ok & (r >= b0) & (r < b1)])) if (ok & (r >= b0) & (r < b1)).sum() > 5000 else None for b0, b1 in zip(bins[:-1], bins[1:])]
    e = 0.10; sides = {'left': xx < e * w, 'right': xx > (1 - e) * w, 'top': yy < e * h, 'bottom': yy > (1 - e) * h}
    sd = {k: (float(np.median(g[ok & m])) if (ok & m).sum() > 5000 else None) for k, m in sides.items()}
    sub = np.flatnonzero(ok.ravel())[::97]
    X = np.c_[np.ones(sub.size), (ph.ravel()[sub] - 30) / 10, (em.ravel()[sub] - 60) / 10, r.ravel()[sub] ** 2]
    co, *_ = np.linalg.lstsq(X, g.ravel()[sub], rcond=None)
    col = lr[..., 2] - lr[..., 0]                                        # red against blue
    return {"pair": pair, "ok_px": int(ok.sum()), "phase_p5_p50_p95": [float(v) for v in np.percentile(ph[ok], (5, 50, 95))],
            "emission_p5_p50_p95": [float(v) for v in np.percentile(em[ok], (5, 50, 95))], "radial_profile_green": prof,
            "sides_green": sd, "sd_green": float(g[ok].std()), "p95_abs_green": float(np.percentile(np.abs(g[ok]), 95)),
            "fit_per_10deg_phase": float(co[1]), "fit_per_10deg_emission": float(co[2]), "fit_r2_term_at_corner": float(co[3]),
            "red_minus_blue_outer": (float(np.median(col[ok & (r > 0.8)])) if (ok & (r > 0.8)).sum() > 5000 else None)}
for S in args[1:]:
    stems = sorted({os.path.basename(f)[:-4] for f in glob.glob(B + S + '/photometry/*.npz')})
    out[S] = {}
    for st in stems:
        r_ = one(S, st)
        if r_ is not None: out[S][st] = r_
    print(S, len(out[S]), "frames")
    for st, v in out[S].items():
        if v.get("skipped"): print("  %s %s  %s (%d px)" % (st[:3], st[9:19], v["skipped"], v["ok_px"])); continue
        f_ = lambda x: ' n/a  ' if x is None else '%+.3f' % x
        p = v["radial_profile_green"]; s = v["sides_green"]
        print("  %s %s phase %3.0f-%3.0f em %2.0f-%2.0f | r .6 %s .7 %s .8 %s .9 %s | L %s R %s T %s B %s | sd %.3f | /10deg phase %+.3f em %+.3f | r2 %+.3f | R-B %s" % (
            st[:3], st[9:19], v["phase_p5_p50_p95"][0], v["phase_p5_p50_p95"][2], v["emission_p5_p50_p95"][0], v["emission_p5_p50_p95"][2],
            f_(p[6]), f_(p[7]), f_(p[8]), f_(p[9]), f_(s['left']), f_(s['right']), f_(s['top']), f_(s['bottom']), v["sd_green"],
            v["fit_per_10deg_phase"], v["fit_per_10deg_emission"], v["fit_r2_term_at_corner"], f_(v["red_minus_blue_outer"])))
json.dump(out, open(OUT, 'w'), indent=1)
