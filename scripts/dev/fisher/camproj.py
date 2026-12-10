import numpy as np
def project(model, params, Xc):
    """COLMAP camera models -> pixels.  params (k,) or per row (N,k); Xc (N,3) camera frame."""
    p = np.asarray(params, float)
    P = np.broadcast_to(p, (len(Xc), p.shape[-1])) if p.ndim == 1 else p
    c = lambda i: P[:, i] if i < P.shape[1] else 0.0
    x = Xc[:, 0] / Xc[:, 2]; y = Xc[:, 1] / Xc[:, 2]
    fx, fy, cx, cy = c(0), c(1), c(2), c(3)
    if 'FISHEYE' in model:
        k1, k2, p1, p2, k3, k4 = c(4), c(5), c(6), c(7), c(8), c(9)
        r = np.sqrt(x * x + y * y); th = np.arctan(r); th2 = th * th
        thd = th * (1 + k1 * th2 + k2 * th2 ** 2 + k3 * th2 ** 3 + k4 * th2 ** 4)
        s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
        u, v = x * s, y * s; r2 = u * u + v * v
        u, v = u + 2 * p1 * u * v + p2 * (r2 + 2 * u * u), v + p1 * (r2 + 2 * v * v) + 2 * p2 * u * v
    else:
        k1, k2, p1, p2, k3, k4, k5, k6 = (c(i) for i in range(4, 12))
        r2 = x * x + y * y
        rad = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
        u = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x); v = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[fx * u + cx, fy * v + cy]
