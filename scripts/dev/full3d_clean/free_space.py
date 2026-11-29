"""Free-space test of a station's fused points against its primary frames' MVS depth maps: a point that two or more
of the station's own frames see PAST (their depth at its pixel, the nearest in 3 x 3, farther than it by 5 % + 5 cm)
and more frames see past than put a surface there is not a surface.  python free_space.py <station dir> <dense dir>"""
import sys, os, json, glob, numpy as np, pycolmap
def read_depth(f):
    with open(f, 'rb') as fh:
        hdr = b''; amp = 0
        while amp < 3:
            c = fh.read(1); hdr += c; amp += c == b'&'
        w, h, ch = map(int, hdr.decode().strip('&').split('&'))
        return np.fromfile(fh, np.float32, w * h * ch).reshape((w, h, ch), order='F')[..., 0].T
def free_space(X, maps, rec, rel=0.05, abs_m=0.05, min_viol=2, masks=None, up=None, sky_el_deg=1.0):
    by = {im.name: im for im in rec.images.values()}
    viol = np.zeros(len(X), np.int16); sup = np.zeros(len(X), np.int16); used = []
    for nm, f in maps:
        im = by.get(nm)
        if im is None: continue
        cam = rec.cameras[im.camera_id]; T = im.cam_from_world()
        xc = X @ T.rotation.matrix().T + T.translation
        z = xc[:, 2]; ok = z > 0.1
        D = read_depth(f); h, w = D.shape; s = w / cam.width
        uv = np.zeros((len(X), 2)); uv[ok] = cam.img_from_cam(xc[ok])
        x = np.rint(uv[:, 0] * s).astype(np.int64); y = np.rint(uv[:, 1] * s).astype(np.int64)
        ok &= (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
        Dv = np.where(D > 0, D, np.inf)
        from scipy.ndimage import minimum_filter
        Dm = minimum_filter(Dv, size=3)
        i = np.flatnonzero(ok); dm = Dm[y[i], x[i]]; d0 = D[y[i], x[i]]
        fin = np.isfinite(dm)
        v = fin & (dm > z[i] * (1 + rel) + abs_m)
        su = (d0 > 0) & (np.abs(d0 - z[i]) <= z[i] * rel + abs_m)
        if masks is not None and up is not None and nm in masks:     # the frame sees SKY there: no depth, masked as sky
            import cv2
            M = cv2.imread(masks[nm], cv2.IMREAD_GRAYSCALE)
            if M is not None:
                M = cv2.resize(M, (w, h), interpolation=cv2.INTER_NEAREST)
                C = -T.rotation.matrix().T @ T.translation
                dv = X[i] - C; el = np.degrees(np.arcsin(np.clip((dv @ up) / np.linalg.norm(dv, axis=1), -1, 1)))
                sky = ~fin & (M[y[i], x[i]] == 0) & (el > sky_el_deg)
                v |= sky
        viol[i[v]] += 1; sup[i[su]] += 1; used.append(nm)
    return (viol >= min_viol) & (viol > sup), viol, sup, used
if __name__ == '__main__':
    sd, dd = sys.argv[1], sys.argv[2]
    st = json.load(open(sd + '/station.json'))
    P = np.array(st['pivot_block_m']); u, n, e = (np.array(st[k]) for k in ('up_block', 'north_block', 'east_block'))
    z = np.load('/tmp/f3d/cloud_' + os.path.basename(dd.rstrip('/')) + '.npz'); X = z['X']; cnt = z['cnt']
    v = X - P; hor = np.linalg.norm(v - np.outer(v @ u, u), axis=1); sel = hor < 20.0
    Xs = X[sel]
    rec = pycolmap.Reconstruction(dd + '/sparse')
    maps = [(os.path.basename(f)[:-len('.geometric.bin')], f) for f in sorted(glob.glob(dd + '/stereo/depth_maps/*.geometric.bin'))]
    maps = [m for m in maps if m[0] in set(st['images'])]
    md = dd + '/masks_fusion/'
    masks = {m[0]: md + m[0] + '.png' for m in maps if os.path.isfile(md + m[0] + '.png')}
    drop, viol, sup, used = free_space(Xs, maps, rec, masks=masks if os.environ.get('FS_SKY', '1') == '1' else None, up=u)
    # height over the local ground (0.5 m cells, 20th percentile)
    vv = Xs - P; xe, xn, xh = vv @ e, vv @ n, vv @ u
    key = (np.floor(xe / 0.5).astype(np.int64) + 100) * 1000 + np.floor(xn / 0.5).astype(np.int64) + 100
    order = np.argsort(key); ks, starts = np.unique(key[order], return_index=True)
    g = np.empty(len(Xs))
    for a, b in zip(starts, list(starts[1:]) + [len(order)]):
        idx = order[a:b]; g[idx] = np.percentile(xh[idx], 20)
    up = xh - g
    print(f'frames used {len(used)}; points within 20 m {len(Xs)}; dropped {drop.sum()} ({100 * drop.mean():.2f} %)')
    for lo, hi in ((-99, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 99)):
        m = (up >= lo) & (up < hi)
        print(f'  height over local ground {lo:>5}..{hi:<4} m: {m.sum():9d} points, dropped {100 * drop[m].mean():6.2f} %')
    post = np.hypot(xe + 3.64, xn - 2.17) < 0.4
    print('  at the Sol1454 post (0.4 m):', int(post.sum()), 'points, dropped', int(drop[post].sum()), '; those over 1 m up:', int((post & (up > 1)).sum()), 'dropped', int((drop & post & (up > 1)).sum()))
    print('  dropped by frames fused (2, 3, 4+):', [int((drop & (cnt[sel] == k)).sum()) for k in (2, 3)], int((drop & (cnt[sel] >= 4)).sum()))
    np.savez('/tmp/f3d/fs_' + os.path.basename(sd) + '.npz', drop=drop, up=up, xe=xe, xn=xn, viol=viol, sup=sup)
