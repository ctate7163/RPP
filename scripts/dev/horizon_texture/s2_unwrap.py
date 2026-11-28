import sys, json, numpy as np, cv2
sys.path.insert(0, '/home/claude/study'); import discmap as dm
from pathlib import Path
R = Path("/mnt/user-data/uploads/rover_blocks_f3--single_sites")
lab = sys.argv[1]; PPD = 65.0; EL_LO, EL_HI = -8.0, 14.0
d = R / lab
m = dm.fit(d, lab)
tex = cv2.imread(str(d / f"{lab}_station_scape_terrain.jpg"))
pano = cv2.imread(str(d / f"{lab}_360_3DTD.jpg")); pano = pano[: pano.shape[0] // 2]
print(lab, "pano", pano.shape, "disc", tex.shape)
a = dm.unwrap_disc(tex, m, EL_LO, EL_HI, PPD); b = dm.unwrap_pano(pano, EL_LO, EL_HI, PPD)
del pano
np.save(f"/tmp/{lab}_disc_band.npy", a); np.save(f"/tmp/{lab}_pano_band.npy", b)
# spectra over the far land band (el -5 .. -0.5: all beyond the 20 m terrain edge, below the horizon)
def rows_of(e0, e1): return slice(int((EL_HI - e1) * PPD), int((EL_HI - e0) * PPD))
def spec(img, axis):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.log(np.maximum(g, 1)) 
    x = g - cv2.GaussianBlur(g, (0, 0), 25)
    if axis == 1:   # along rows (lateral)
        segs = x.reshape(x.shape[0], -1, 512)
    else:
        segs = None
    if axis == 1:
        w = np.hanning(512)[None, None, :]
        P = np.abs(np.fft.rfft(segs * w, axis=2)) ** 2
        return np.fft.rfftfreq(512, 1 / PPD), P.mean(axis=(0, 1))
    xt = x.T  # columns: elevation direction
    n = (xt.shape[1] // 128) * 128
    segs = xt[:, :n].reshape(xt.shape[0], -1, 128)
    w = np.hanning(128)[None, None, :]
    P = np.abs(np.fft.rfft(segs * w, axis=2)) ** 2
    return np.fft.rfftfreq(128, 1 / PPD), P.mean(axis=(0, 1))
out = {}
rs = rows_of(-5.0, -0.5)
for name, img in (("disc", a), ("pano", b)):
    W = img.shape[1] // 512 * 512
    f1, p1 = spec(img[rs, :W], 1); f2, p2 = spec(img[rs, :W], 0)
    out[name] = {"f_lat": f1.tolist(), "p_lat": p1.tolist(), "f_el": f2.tolist(), "p_el": p2.tolist()}
json.dump(out, open(f"/tmp/{lab}_spectra.json", "w"))
for name in out:
    f = np.array(out[name]["f_lat"]); p = np.array(out[name]["p_lat"])
    lo = p[(f > 2) & (f < 4)].mean()
    print(name, "lateral power at 8, 12, 16, 22, 28 cyc/deg rel. to 2-4:", [round(float(p[np.argmin(abs(f - x))] / lo), 4) for x in (8, 12, 16, 22, 28)])
    f = np.array(out[name]["f_el"]); p = np.array(out[name]["p_el"]); lo = p[(f > 2) & (f < 4)].mean()
    print(name, "elevation power at 8, 12, 16, 20 rel:", [round(float(p[np.argmin(abs(f - x))] / lo), 4) for x in (8, 12, 16, 20)])
