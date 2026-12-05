"""The Navcam baseline from the archive deck pairs with the cameras and the rig rotation in use held (5 Dec 2026):
per pair, NL's pose in the rover frame (6) and one factor on the rig translation's length (direction held), fitted to
the surveyed rigid targets in both eyes.  python scripts/dev/pf3/deck_baseline_fit.py PF3_DIR OUT.json [RIG.json]"""
import sys, csv, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from rpp_studies.calibration import fiducials as F
from rpp.calib.constrain import camera_at, rig_at
B = sys.argv[1].rstrip("/\\") + "/"; OUT = sys.argv[2]
cams = {e: json.load(open(B + f"final/M2020_N{e}_fisheye_tangential.json")) for e in ("L", "R")}
rig0 = json.load(open(sys.argv[3] if len(sys.argv) > 3 else B + "final/M2020_N_rig.json"))
pairs = list(csv.DictReader(open(B + "tests/T6/deck_pairs.csv", encoding="utf-8")))
det = {}
for d in csv.DictReader(open(B + "tests/T6/deck_detections.csv", encoding="utf-8")):
    if d.get("pass") in ("1", "True", "true") and d["x_full"] and d["y_full"]:
        det.setdefault(d["image"], {})[d["target"]] = np.array([float(d["x_full"]), float(d["y_full"])])
P = F.survey_nav_m(list(F.RIGID))
rows = []
for r in pairs:
    if r.get("error") or not r.get("nl_in_rover_rotvec"): continue
    sol = float(r["sol"]); TL, TR = float(r["T_L"]), float(r["T_R"])
    dL, dR = det.get(r["stem_L"], {}), det.get(r["stem_R"], {})
    kL = [k for k in F.RIGID if k in dL]; kR = [k for k in F.RIGID if k in dR]
    both = [k for k in kL if k in kR]
    if len(both) < 3: continue
    proj = {}
    for e, Te in (("L", TL), ("R", TR)):
        m, prm, _ = camera_at(cams[e], Te, sol); proj[e] = F.Projector(m, prm, E=(cams[e].get("entrance_pupil") or {}).get("E_m"))
    Rr, tr, _ = rig_at(rig0, sol, 0.5 * (TL + TR))
    XL = np.array([P[k] for k in kL]); XR = np.array([P[k] for k in kR]); uL = np.array([dL[k] for k in kL]); uR = np.array([dR[k] for k in kR])
    rv0 = np.array(json.loads(r["nl_in_rover_rotvec"])); t0 = -Rotation.from_rotvec(rv0).as_matrix() @ (1e-3 * np.array(json.loads(r["nl_in_rover_C_mm"])))
    def res(p, lam_free=True):
        Rn = Rotation.from_rotvec(p[:3]).as_matrix(); lam = p[6] if lam_free else 0.0
        a = proj["L"](XL @ Rn.T + p[3:6]) - uL
        b = proj["R"]((XR @ Rn.T + p[3:6]) @ Rr.T + tr * (1.0 + 1e-3 * lam)) - uR      # lam in units of 1000 ppm
        q = np.r_[a.ravel(), b.ravel()]; return np.where(np.isfinite(q), q, 50.0)
    f0 = least_squares(lambda p: res(np.r_[p, 0.0], False), np.r_[rv0, t0], x_scale="jac")
    f1 = least_squares(res, np.r_[f0.x, 0.0], x_scale="jac")
    n = f1.fun.size; dof = n - 7
    try:
        cov = np.linalg.inv(f1.jac.T @ f1.jac) * (f1.fun @ f1.fun) / max(dof, 1); sd = 1e3 * float(np.sqrt(cov[6, 6]))
    except np.linalg.LinAlgError:
        sd = float("nan")
    rows.append({"pair": r["pair"], "sol": sol, "T": 0.5 * (TL + TR), "n_L": len(kL), "n_R": len(kR), "n_both": len(both),
                 "lam_ppm": 1e3 * float(f1.x[6]), "lam_sd_ppm": sd, "rms0_px": float(np.sqrt(np.mean(f0.fun ** 2))), "rms1_px": float(np.sqrt(np.mean(f1.fun ** 2))),
                 "dx_R_px": float(np.mean(f0.fun[2 * len(kL):].reshape(-1, 2)[:, 0])), "dx_L_px": float(np.mean(f0.fun[:2 * len(kL)].reshape(-1, 2)[:, 0])),
                 "rot_rms": float(r["rot_rms"]) if r.get("rot_rms") else None})
json.dump(rows, open(OUT, "w")); print(len(rows), "pairs")
