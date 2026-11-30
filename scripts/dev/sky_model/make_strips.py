import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import sky_labels as sl
U = '/mnt/user-data/uploads/rover_blocks_f3--single_sites/'; OUT = '/mnt/user-data/outputs/sky_labels_shells20/'
os.makedirs(OUT, exist_ok=True)
LABS = "Sol0052 Sol0449 Sol0474 Sol0477 Sol0686 Sol0784 Sol0797 Sol0816 Sol0965_Z34 Sol1154 Sol1177 Sol1308 Sol1411 Sol1454 Sol1601 Sol1615 Sol1883 Sol1965 Sol2009 Sol2022".split()


def tone(s, p=1.5, sat=1.4):
    """Darker, more contrast in the bright end, the colors spread a little, the glare evened out by azimuth (30 deg,
    at most twice the strip's own white); what is brighter than the white goes to neutral, not to a color."""
    W = s.shape[1]; lum = s.mean(2); base = 1.35 * np.median(lum[: int(s.shape[0] * 0.7)])
    col = np.percentile(lum, 97, axis=0).astype(np.float32); k = W // 12 | 1
    col = cv2.blur(np.concatenate([col[-k:], col, col[:k]])[None, :], (k, 1))[0, k:-k]
    floor = min(np.percentile(lum, 99.9), base)
    wh = np.clip(col, floor, 2.0 * floor)[None, :, None]
    x = s / wh; g = x.mean(2, keepdims=True)
    k_ = sat * np.clip((1.05 - g) / 0.35, 0.0, 1.0)             # the spread fades out from 0.7 to 1.05 of the white
    x = g + np.clip((x - g) * k_, -0.15, 0.15)
    return (np.clip(x, 0, 1) ** p * 255 + 0.5).astype(np.uint8)


for lab in LABS:
    eye = cv2.imread(U + f'{lab}/{lab}_ods_left_16.png', cv2.IMREAD_UNCHANGED)
    ods = json.load(open(U + f'{lab}/ods.json'))
    assert eye.shape[1] == ods['width'], (lab, eye.shape, ods['width'])
    s = sl.cut_strip(eye); del eye
    img = tone(s)
    # the marker colors may not occur in the picture itself
    b, g, r = (img[..., i].astype(int) for i in range(3))
    clash = ((b > 230) & (g < 40) & (r < 40)) | ((g > 230) & (b < 40))
    img[clash] = np.clip(img[clash].astype(int) + (0, -20, 30), 0, 255).astype(np.uint8)
    cv2.imwrite(OUT + f'{lab}_paint.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    rec = sl.strip_record(ods); rec['panorama'] = {'file': f'{lab}_ods_left_16.png', 'width': ods['width'], 'modified': os.path.getmtime(U + f'{lab}/{lab}_ods_left_16.png')}
    json.dump(rec, open(OUT + f'{lab}_strip.json', 'w'), indent=1)
    print(lab, img.shape, int(clash.sum()), round(os.path.getsize(OUT + f'{lab}_paint.png') / 1e6, 1), rec['azimuth_of_column_0_deg'], flush=True)
