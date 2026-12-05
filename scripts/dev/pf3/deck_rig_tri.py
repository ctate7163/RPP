"""pf3 test 6 follow-up (5 Dec 2026; the audit's note: "Triangulating with the deck rig would test it"): the surveyed deck
targets triangulated pair by pair from test 6's detections (no images) with four rigs - "block": the rig file in use
(final/M2020_N_rig.json at the pair's sol and temperature); "deck_yaw_rates": the same with the deck joint's yaw rates
(D6/all_rig.json law_candidate; no intercept); "deck_yaw": the deck law's yaw whole; "deck_all": its three angles.
Per pair and rig: the similarity scale of the rigid targets against the survey (ppm), the mean range, the bar.

    python scripts/dev/pf3/deck_rig_tri.py D:\\rover_blocks_f3\\camera_analysis\\pf3 [out.json]

5 Dec 2026, 682 pairs (642 with test 6's rotation fit within 1 px; means clipped at 4 MAD): block -509 +- 48 ppm;
deck_yaw_rates -145 +- 52 (sol >= 250: -66 +- 59); deck_yaw -339 +- 49; deck_all -352 +- 48; -67 ppm per mdeg of yaw.
The block rig's scale against the targets' mean range: +275 +- 306 ppm per m (a yaw error alone: -419; a baseline
error: 0)."""
import sys, csv, json, copy, numpy as np
from scipy.spatial.transform import Rotation
from rpp_studies.calibration import fiducials as F
from rpp.calib.constrain import camera_at, rig_at
B = sys.argv[1].rstrip("/\\") + "/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "deck_rig_tri.json"
cams = {e: json.load(open(B + f"final/M2020_N{e}_fisheye_tangential.json")) for e in ("L", "R")}
rig0 = json.load(open(B + "final/M2020_N_rig.json"))
law = json.load(open(B + "D6/all_rig.json"))["law_candidate"]
pairs = list(csv.DictReader(open(B + "tests/T6/deck_pairs.csv", encoding="utf-8")))
det = {}
for d in csv.DictReader(open(B + "tests/T6/deck_detections.csv", encoding="utf-8")):
    if d.get("pass") in ("1", "True", "true") and d["x_full"] and d["y_full"]:
        det.setdefault(d["image"], {})[d["target"]] = np.array([float(d["x_full"]), float(d["y_full"])])
P = F.survey_nav_m(list(F.RIGID) + list(F.BAR))
T0 = float((rig0.get("thermal") or {}).get("T0_degC", -20.0))
def deck_law_mdeg(a, sol, T):
    L = law[a]; k = float(L["knee_sol"])
    return float(L["a_mdeg"]) + float(L["rate_before"]) * min(sol, k) / 1000 + float(L["rate_after"]) * max(sol - k, 0) / 1000 + float(L["per_degC"]) * (T - T0)
def rig_variant(name, sol, T):
    R, t, ap = rig_at(rig0, sol, T)
    if name == "block": return R, t, 0.0
    off_b = {a: ap.get("drift", {}).get("offset_mdeg", {}).get(a, 0.0) + ap.get("thermal", {}).get("offset_mdeg", {}).get(a, 0.0) for a in ("pitch", "yaw", "roll")}
    base = np.asarray(rig0["R_sensor_from_ref"], float)
    if name == "deck_yaw_rates":       # the block law with the deck law's yaw rates (no intercept): the note's -6 mdeg
        k = 250.0; dy = (float(law["yaw"]["rate_before"]) - 1e3 * float(rig0["drift"]["yaw_early_mdeg_per_sol"])) * min(sol, k) / 1000 \
            + (float(law["yaw"]["rate_after"]) - 1e3 * float(rig0["drift"]["yaw_mdeg_per_sol"])) * max(sol - k, 0) / 1000
        off = dict(off_b, yaw=off_b["yaw"] + dy)
    elif name == "deck_yaw":           # the deck law's yaw whole (intercept, rates, temperature), pitch and roll of the block law
        off = dict(off_b, yaw=deck_law_mdeg("yaw", sol, T))
    elif name == "deck_all":           # the deck law's three angles
        off = {a: deck_law_mdeg(a, sol, T) for a in ("pitch", "yaw", "roll")}
    rv = np.radians(1e-3 * np.array([off["pitch"], off["yaw"], off["roll"]]))
    return Rotation.from_rotvec(rv).as_matrix() @ base, t, off["yaw"] - off_b["yaw"]
VAR = ("block", "deck_yaw_rates", "deck_yaw", "deck_all")
rows = []
for r in pairs:
    if r.get("error") or not r.get("tri_scale_ppm") or not r.get("nl_in_rover_rotvec"): continue
    sol = float(r["sol"]); TL, TR = float(r["T_L"]), float(r["T_R"]); T = 0.5 * (TL + TR)
    dL, dR = det.get(r["stem_L"], {}), det.get(r["stem_R"], {})
    proj = {}
    for e, Te in (("L", TL), ("R", TR)):
        m, prm, _ = camera_at(cams[e], Te, sol)
        proj[e] = F.Projector(m, prm, E=(cams[e].get("entrance_pupil") or {}).get("E_m"))
    Rn = Rotation.from_rotvec(np.array(json.loads(r["nl_in_rover_rotvec"]))).as_matrix(); tn = -Rn @ (1e-3 * np.array(json.loads(r["nl_in_rover_C_mm"])))
    row = {"pair": r["pair"], "sol": sol, "T": T, "csv_tri_scale_ppm": float(r["tri_scale_ppm"]), "csv_tri_n": int(float(r["tri_n"])),
           "rot_rms": float(r["rot_rms"]) if r.get("rot_rms") else None, "csv_bar_ppm": float(r["bar_ppm"]) if r.get("bar_ppm") else None,
           "deckrot_minus_block_yaw": (float(r["rig_deckrot_yaw_mdeg"]) - float(r["rig_block_yaw_mdeg"])) if r.get("rig_deckrot_yaw_mdeg") else None}
    for v in VAR:
        Rr, tr, dyaw = rig_variant(v, sol, T)
        tri = {}
        for k in P:
            if k in dL and k in dR and k not in F.NOT_USED:
                X, rms = F.triangulate(proj["L"], proj["R"], Rr, tr, dL[k], dR[k], Rn @ P[k] + tn)
                if rms <= F.REJECT_FULL_PX: tri[k] = (X, rms)
        rg = [k for k in tri if k in F.RIGID]
        row[v + "_n"] = len(rg); row[v + "_dyaw"] = dyaw
        if len(rg) >= 3:
            sim = F.similarity(np.array([P[k] for k in rg]), np.array([tri[k][0] for k in rg]))
            row[v + "_range_m"] = float(np.mean([np.linalg.norm(tri[k][0]) for k in rg])); row[v + "_targets"] = ",".join(sorted(rg))
            row[v + "_ppm"] = 1e6 * (sim["s"] - 1); row[v + "_shape_mm"] = 1e3 * sim["rms"]; row[v + "_rms_px"] = float(np.sqrt(np.mean([tri[k][1] ** 2 for k in rg])))
        if all(k in tri for k in F.BAR):
            row[v + "_bar_ppm"] = 1e6 * (np.linalg.norm(tri["LDIFF"][0] - tri["RDIFF"][0]) / np.linalg.norm(P["LDIFF"] - P["RDIFF"]) - 1)
    rows.append(row)
json.dump(rows, open(OUT, "w"))
print(len(rows), "pairs")
