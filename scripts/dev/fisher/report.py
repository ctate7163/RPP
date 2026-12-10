import numpy as np
from fisher import NAV, ZC
def combos(P):
    """Derived quantities as linear combinations of the globals: name -> (dict param: coef, unit)."""
    out = {}
    for e in ("NL", "NR"):
        if f"{e}.fx" in P.gn:
            fx0, fy0 = NAV[e][1][0], NAV[e][1][1]
            out[f"{e} aspect fy/fx (ppm)"] = {f"{e}.fy": 1e6 / fy0, f"{e}.fx": -1e6 / fx0}
            out[f"{e} focal fx (ppm)"] = {f"{e}.fx": 1e6 / fx0}
            out[f"{e} cx thermal (px/C)"] = {f"{e}.bx": 1.0}
            out[f"{e} cx thermal as yaw (mdeg/C)"] = {f"{e}.bx": 180e3 / np.pi / fx0}
            out[f"{e} fx thermal (ppm/C)"] = {f"{e}.ax": 1.0}
    if "NL.bx" in P.gn and "NR.bx" in P.gn:
        out["NR-NL cx thermal as yaw (mdeg/C)"] = {"NR.bx": 180e3 / np.pi / NAV["NR"][1][0], "NL.bx": -180e3 / np.pi / NAV["NL"][1][0]}
    for a, nm in zip("xyz", ("pitch", "yaw", "roll")):
        if f"rig.dT.{a}" in P.gn:
            out[f"rig {nm} thermal (mdeg/C)"] = {f"rig.dT.{a}": 1.0}
            out[f"rig {nm} drift (mdeg/1000 sol)"] = {f"rig.dS.{a}": 1.0}
    for z in ("ZL", "ZR"):
        if f"{z}.aspect" in P.gn:
            out[f"{z} aspect fy/fx (ppm)"] = {f"{z}.aspect": 1.0}
            for n in P.gn:
                if n.startswith(f"{z}.f."):
                    out[f"{z} focal {n.split('.')[-1]} (ppm)"] = {n: 1e6 / ZC["f"]}
    for h in ("FL", "FR"):
        if f"{h}.fx" in P.gn:
            out[f"{h} aspect fy/fx (ppm)"] = {f"{h}.fy": 1e6 / 2145.09, f"{h}.fx": -1e6 / 2142.37}
            out[f"{h} pointing x (mdeg)"] = {f"{h}.rot.x": 180 / np.pi}
            out[f"{h} position x (mm)"] = {f"{h}.pos.x": 1.0}
    if "deck.alpha" in P.gn:
        out["deck CTE (ppm/C)"] = {"deck.alpha": 1.0}
        out["deck survey scale (ppm)"] = {"deck.s0": 1.0}
    for t in ("LDIFF",):
        eps = sorted(set(n.split(".")[1] for n in P.gn if n.startswith("LDIFF.e")))
        if len(eps) >= 2:
            # bar length change between the first two epochs, along LDIFF-RDIFF: needs geometry: filled by caller
            pass
    return out

def evaluate(P, C, names, extra=None):
    idx = {n: i for i, n in enumerate(names)}
    res = {}
    for q, co in {**combos(P), **(extra or {})}.items():
        v = np.zeros(len(names)); ok = True
        for n, c in co.items():
            if n not in idx: ok = False; break
            v[idx[n]] = c
        if ok: res[q] = float(np.sqrt(v @ C @ v))
    return res

def corr(C, names, a, b):
    i, j = names.index(a), names.index(b); return C[i, j] / np.sqrt(C[i, i] * C[j, j])
