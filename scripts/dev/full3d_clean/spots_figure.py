"""Before / after of a station's worst terrain spots: per spot, the panorama, the full 3D model from 2 m to the side,
and the terrain sheet's height over the local ground from above.  python spots_figure.py <old dir> <new dir> <prefix>
<out.jpg> <x,z> [x,z ...]   (spots in the page frame: x east, z south, m)"""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean')
from rpp.ibr import model_check as mc
import survey
old, new, pre, out = sys.argv[1:5]
spots = [tuple(map(float, s.split(','))) for s in sys.argv[5:]]
TW = 620


def label(t, s):
    t = t.copy()
    cv2.putText(t, s, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5)
    cv2.putText(t, s, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return t


def fit(t, h=None):
    t = cv2.resize(t, (TW, int(t.shape[0] * TW / t.shape[1])))
    if h is not None and t.shape[0] != h:
        t = cv2.resize(t, (TW, h))
    return t


def pano_crop(d, az, el0, el1, half=22):
    img = cv2.imread(f'{d}/{pre}_ods_left.png')
    az0 = float(json.load(open(f'{d}/ods.json')).get('azimuth_of_column_0_deg') or 0)
    H, W = img.shape[:2]
    cols = (np.arange(int(-half / 360 * W), int(half / 360 * W)) + int(((az - az0) % 360) / 360 * W)) % W
    return img[int((90 - el1) / 180 * H):int((90 - el0) / 180 * H)][:, cols]


casters = {k: [mc.Caster(p) for p in mc.load_parts(d, pre)] for k, d in (('old', old), ('new', new))}
grids = {}
for k, d in (('old', old), ('new', new)):
    z = np.load(f'{d}/{pre}_station_scape_terrain.npz')
    top, bot, ins, X, Z = survey.grids(z['V'], z['F'])
    from scipy import ndimage as ndi
    have = np.isfinite(top)
    med = ndi.median_filter(np.where(have, top, np.nanmedian(top)), size=int(2.0 / survey.CELL) | 1)
    grids[k] = (np.where(have, top - med, np.nan), np.where(have, med - bot, np.nan))


def heights(k, x, z, half=4.0):
    up, down = grids[k]
    n = up.shape[0]
    pad = int(half / survey.CELL) + 2
    up = np.pad(up, pad, constant_values=np.nan); down = np.pad(down, pad, constant_values=np.nan)
    c = lambda v: int((v + survey.R) / survey.CELL) + pad
    sl = (slice(c(z - half), c(z + half)), slice(c(x - half), c(x + half)))
    rel = np.where(np.abs(np.nan_to_num(up[sl])) > np.abs(np.nan_to_num(down[sl])), up[sl], -down[sl])
    v = np.clip(rel, -2.0, 2.0)
    f = np.isfinite(v)
    # blue below, white level, red above (BGR)
    tt = np.clip(v, -2, 2) / 2
    B = np.where(tt < 0, 255, 255 * (1 - tt)); G = 255 * (1 - np.abs(tt)); Rr = np.where(tt > 0, 255, 255 * (1 + tt))
    rgb = np.nan_to_num(np.stack([B, G, Rr], -1)).astype(np.uint8)
    rgb[~f] = (60, 60, 60)
    rgb = rgb[::-1]                                             # north (z negative) up
    rgb = cv2.resize(rgb, (TW, TW), interpolation=cv2.INTER_NEAREST)
    cv2.circle(rgb, (TW // 2, TW // 2), 6, (0, 0, 0), 2)
    return rgb


rows = []
for (x, z) in spots:
    r = float(np.hypot(x, z)); az = float(np.degrees(np.arctan2(x, -z)) % 360)
    # the eye 2 m to the side of the line of sight, 10 cm up
    side = np.array([-z, 0.0, -x]) if True else None
    side = side / np.linalg.norm(side) * 2.0
    eye = (float(side[0]), 0.1, float(side[2]))
    ve = np.array([x, 0, z]) - side; az_e = float(np.degrees(np.arctan2(ve[0], -ve[2])) % 360)
    tiles = {}
    for k, d in (('old', old), ('new', new)):
        p = pano_crop(d, az, -30, 15)
        pic = mc.draw(casters[k], eye, width=8192, el_range=(-30, 15), azimuth0_deg=0.0)
        im = np.clip(pic['rgb'], 0, 255).astype(np.uint8); im[pic['hit'] == 0] = (255, 0, 255)
        W = im.shape[1]; cols = (np.arange(int(-22 / 360 * W), int(22 / 360 * W)) + int(az_e / 360 * W)) % W
        m = im[:, cols]
        h = heights(k, x, z)
        tiles[k] = (fit(p), fit(m), h)
    hh = max(tiles['old'][0].shape[0], tiles['new'][0].shape[0])
    head = np.full((44, 2 * TW + 10, 3), 255, np.uint8)
    cv2.putText(head, f'spot {r:.1f} m from the mast at azimuth {az:.0f} deg   (left: before, bundle s / right: after, bundle v)',
                (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    gap = lambda t: np.full((t.shape[0], 10, 3), 255, np.uint8)
    blk = [head]
    for i, nm in enumerate(('panorama', 'full 3D model, head 2 m to the side', 'terrain height over local ground, 8 x 8 m from above (red up, blue down, 2 m)')):
        a = label(fit(tiles['old'][i], hh if i == 0 else None) if i < 2 else tiles['old'][i], nm.split(',')[0] if i < 2 else 'height, before')
        b = label(fit(tiles['new'][i], hh if i == 0 else None) if i < 2 else tiles['new'][i], 'after' if i < 2 else 'height, after')
        if a.shape[0] != b.shape[0]:
            b = cv2.resize(b, (TW, a.shape[0]))
        blk.append(np.hstack([a, gap(a), b]))
    rows.append(np.vstack(blk))
    rows.append(np.full((30, 2 * TW + 10, 3), 255, np.uint8))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86])
print(out, np.vstack(rows).shape)
