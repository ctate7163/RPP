"""Which frames' MVS depth maps put a surface at a place: python depth_at.py <dense dir> <points.npy (block xyz)> <station dir>
For each staged depth map: the map's depth at the place's pixel (median of 5x5) against the place's own depth and the
ground's (the new one-sheet terrain beneath, cast along the same ray)."""
import sys, glob, os, json, numpy as np, pycolmap
sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean'); sys.path.insert(0, '/home/claude/rpp/src')
dd, pf, sd = sys.argv[1:4]
rec = pycolmap.Reconstruction(dd + '/sparse'); by = {im.name: im for im in rec.images.values()}
X = np.load(pf).mean(0)
def read(f):
    with open(f, 'rb') as fh:
        hdr = b''; amp = 0
        while amp < 3:
            c = fh.read(1); hdr += c; amp += c == b'&'
        w, h, ch = map(int, hdr.decode().strip('&').split('&'))
        return np.fromfile(fh, np.float32).reshape(ch, h, w)[0] if ch > 1 else np.fromfile(fh, np.float32).reshape(h, w, order='F') if False else np.fromfile(fh, np.float32).reshape((w, h, ch), order='F')[..., 0].T
for f in sorted(glob.glob(dd + '/stereo/depth_maps/*.geometric.bin')):
    nm = os.path.basename(f)[:-len('.geometric.bin')]
    im = by.get(nm)
    if im is None: continue
    cam = rec.cameras[im.camera_id]; T = im.cam_from_world(); xc = T.rotation.matrix() @ X + T.translation
    uv = cam.img_from_cam(xc[None])[0]
    D = read(f); h, w = D.shape; s = w / cam.width
    x, y = int(round(uv[0] * s)), int(round(uv[1] * s))
    if not (2 <= x < w - 2 and 2 <= y < h - 2): continue
    win = D[y - 2:y + 3, x - 2:x + 3]; win = win[win > 0]
    md = float(np.median(win)) if len(win) else 0.0
    verdict = 'no depth' if md == 0 else ('AT THE FLOATER' if abs(md - xc[2]) < 0.1 * xc[2] else ('beyond it (sees through)' if md > xc[2] * 1.1 else 'in front'))
    print(f'{nm[:40]:40s} floater z {xc[2]:6.2f}  map {md:6.2f}  -> {verdict}')
