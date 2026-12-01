"""Rebuild a strip's unpainted original (shells20/originals/<lab>_paint.png) from its panorama with the same tone as
make_strips.py, and keep it only when it matches the painted strip everywhere the painter did not paint.

The 30 Nov strips' originals were kept only in a cloud session and are gone (1 Dec 2026). A strip can be rebuilt
exactly when its panorama has not changed since (the strip's json records the panorama's modified time).

python rebuild_originals.py <stations root> <lab> [<lab> ...]      (SKY_LABELS: the shells20 folder)
"""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
from rpp.ibr import sky_labels as sl

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {}
exec(open(os.path.join(HERE, 'make_strips.py')).read().split("for lab in LABS:")[0]
     .replace("os.makedirs(OUT, exist_ok=True)", ""), ns)
tone = ns["tone"]
P = os.environ.get('SKY_LABELS', '/mnt/user-data/uploads/sky_labels/shells20/').rstrip('/') + '/'
MAX_CHANGED = 0.25          # more than this share of pixels changed: not the same panorama


def rebuild(root, lab):
    pano = os.path.join(root, lab, f'{lab}_ods_left_16.png')
    rec = json.load(open(P + f'{lab}_strip.json'))
    was = rec.get('panorama', {}).get('modified')
    if was is not None and abs(os.path.getmtime(pano) - was) > 2:
        print(lab, 'note: the panorama file time differs from the strip record (a staged copy, or a new panorama);'
              ' the pixel check below decides')
    s = sl.cut_strip(cv2.imread(pano, cv2.IMREAD_UNCHANGED)); img = tone(s)
    b, g, r = (img[..., i].astype(int) for i in range(3))
    clash = ((b > 230) & (g < 40) & (r < 40)) | ((g > 230) & (b < 40))
    img[clash] = np.clip(img[clash].astype(int) + (0, -20, 30), 0, 255).astype(np.uint8)
    painted = cv2.imread(P + f'{lab}_paint.png')[..., :3].astype(int)
    d = np.abs(painted - img).max(2)
    changed = float((d > 24).mean()); small = float(((d > 0) & (d <= 24)).mean())
    ok = changed < MAX_CHANGED and small < 0.001
    print(lab, f'changed {changed:.3%} (the strokes), small differences {small:.4%}', 'OK' if ok else 'NOT the same - not kept')
    if ok:
        os.makedirs(P + 'originals', exist_ok=True); cv2.imwrite(P + f'originals/{lab}_paint.png', img)
    return ok


if __name__ == '__main__':
    for lab in sys.argv[2:]:
        rebuild(sys.argv[1], lab)
