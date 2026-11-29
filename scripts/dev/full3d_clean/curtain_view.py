"""The model (as the viewer has it) from one eye, the curtains in red: python curtain_view.py <dir> <prefix> x y z out.jpg"""
import sys, numpy as np, cv2
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import model_check as mc
d, name = sys.argv[1], sys.argv[2]; e = tuple(map(float, sys.argv[3:6])); out = sys.argv[6]
cs = [mc.Caster(p) for p in mc.load_parts(d, name)]
pic = mc.draw(cs, e, width=4096, el_range=(-30, 40))
im = np.clip(pic['rgb'], 0, 255).astype(np.uint8); cur = pic['curtain']
im2 = im.copy(); im2[cur] = (0, 0, 255); im2[pic['hit'] == 0] = (255, 0, 255)
cols = np.flatnonzero(cur.any(0)); print('curtain columns', len(cols))
# the four 25-degree windows with the most curtain
W = im.shape[1]; win = int(25 / 360 * W); score = np.convolve(cur.sum(0), np.ones(win), 'same')
picks = []
for _ in range(4):
    c = int(score.argmax());
    if score[c] <= 0: break
    picks.append(c); score[max(0, c - win):c + win] = 0
rows = []
for c in picks:
    a, b = max(0, c - win // 2), min(W, c + win // 2)
    rows.append(np.hstack([im[:, a:b], im2[:, a:b]]))
    print('window az', round((c / W) * 360, 1), 'curtain px', int(cur[:, a:b].sum()))
cv2.imwrite(out, np.vstack(rows) if rows else im2, [cv2.IMWRITE_JPEG_QUALITY, 85])
