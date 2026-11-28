"""The terrain disc texture's mapping (azimuthal equidistant about the pivot, knee at the skyline circle), fitted from a
station's own terrain npz, and helpers to unwrap the disc and the panorama to the same angular grid."""
import json, numpy as np, cv2
from pathlib import Path

def fit(folder, lab):
    d = Path(folder)
    rec = json.loads((d / f"{lab}_station_scape_terrain.json").read_text())
    size = int(rec["texture_px"]); ppd = float(rec["texels_per_deg"])
    z = np.load(d / f"{lab}_station_scape_terrain.npz")       # the record rounds ppd: fit it from the vertices
    V = z["V"].astype(float); uv = z["uv"].astype(float)
    rho = np.hypot(uv[:, 0] - 0.5, uv[:, 1] - 0.5) * size
    th = np.degrees(np.arccos(np.clip(-V[:, 1] / np.linalg.norm(V, axis=1), -1, 1)))
    ok = (rho > 100) & (rho < 0.95 * size / 2) & (np.abs(rho / np.maximum(th, 1e-6) - ppd) < 0.5)
    ppd = float(np.median(rho[ok] / th[ok]))
    rpx = size / 2.0
    knee_rho = rec.get("horizon_frac", 0.97) * rpx
    knee_deg = knee_rho / ppd                       # theta from straight down
    return {"size": size, "ppd": ppd, "rpx": rpx, "knee_rho": knee_rho, "knee_deg": knee_deg}

def rho_of(th_deg, m):
    th = np.asarray(th_deg, float)
    return np.where(th <= m["knee_deg"], th * m["ppd"],
                    m["knee_rho"] + (th - m["knee_deg"]) / (180.0 - m["knee_deg"]) * (m["rpx"] - m["knee_rho"]))

def uv_of(V, m):
    """(n, 2) texture coordinates (0..1, v down) of viewer-frame points (x east, y up, -z north; pivot at 0)."""
    d = V / np.maximum(np.linalg.norm(V, axis=1), 1e-12)[:, None]
    th = np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1)))
    ph = np.arctan2(d[:, 0], -d[:, 2])
    r = rho_of(th, m)
    c = m["size"] / 2.0
    return np.stack([(c + r * np.sin(ph)) / m["size"], (c - r * np.cos(ph)) / m["size"]], 1)

def unwrap_disc(tex, m, el_lo, el_hi, ppd_out, az0=0.0, az1=360.0):
    """The disc texture resampled to an equirectangular band (rows: el_hi..el_lo, cols az0..az1) at ppd_out."""
    W = int(round((az1 - az0) * ppd_out)); H = int(round((el_hi - el_lo) * ppd_out))
    az = np.radians(az0 + (np.arange(W) + 0.5) / ppd_out)
    el = el_hi - (np.arange(H) + 0.5) / ppd_out
    r = rho_of(90.0 + el, m)[:, None]
    c = m["size"] / 2.0
    mx = (c + r * np.sin(az)[None, :] - 0.5).astype(np.float32)
    my = (c - r * np.cos(az)[None, :] - 0.5).astype(np.float32)
    return cv2.remap(tex, mx, my, cv2.INTER_LANCZOS4)

def unwrap_pano(pano, el_lo, el_hi, ppd_out, az0=0.0, az1=360.0):
    """The (left-eye) equirectangular panorama (column 0 = azimuth 0, east of north) resampled to the same band."""
    H0, W0 = pano.shape[:2]
    W = int(round((az1 - az0) * ppd_out)); H = int(round((el_hi - el_lo) * ppd_out))
    az = az0 + (np.arange(W) + 0.5) / ppd_out
    el = el_hi - (np.arange(H) + 0.5) / ppd_out
    mx = np.broadcast_to((az / 360.0 * W0 - 0.5)[None, :], (H, W)).astype(np.float32)
    my = np.broadcast_to(((90.0 - el) / 180.0 * H0 - 0.5)[:, None], (H, W)).astype(np.float32)
    return cv2.remap(pano, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_WRAP)
