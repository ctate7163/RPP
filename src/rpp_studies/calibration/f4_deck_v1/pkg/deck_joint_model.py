"""deck_joint mast model: the Navcam (and front Hazcam) extrinsics in the rover frame from the RSM encoder angles,
solved by the deck_joint BA (joint_ba.py --chain-angles encoder), so that no CAHV extrinsic is needed.

Christian, 7 Nov 2026: "define the mast to rover frame model with the encoder articulation angles and offsets so that I
do [not] rely directly on the CAHV params for the camera extrinsic. call this the deck_joint BA to distinguish it from
the block_joint BA that we relied on before."

Frame: ROVER_NAV_FRAME (RNAV: x forward, y right, z down).  Angles: the RSM azimuth and elevation (rad) of the product
label - the resolver values (the model file says which); T the Navcam camera temperature (C).  The encoder values differ
from the resolver by an approach-direction backlash (az about +-1.1 mrad, el about +-1.3 mrad half-width) and a further
~1 mrad that repeats with nothing in the label, so a model on the encoder angles cannot reach the images' accuracy
(7 Nov: chain pointing rms 57 mdeg on the encoder angles against 9 mdeg on the resolver angles, same 32 stations).
  rotation   R_cam<-RNAV(eye) = Rot(qT_eye (T - T0)) . Rot(Q_eye) . Ry(el (1 + k_el))^T . Rz(az (1 + k_az))^T . Rot(W)
  centre     C_eye (RNAV)     = [P_x, P_y, 0] + Rot(G) . Rz(az (1 + k_az)) . (h + Ry(-el (1 + k_el)) . c_eye)
  W     rover side of the azimuth axis (rotvec)       P   the azimuth axis point in the deck plane z = 0 (m)
  G     azimuth-axis tilt and azimuth zero of the position model (rotvec)
  h     elevation-axis offset from the azimuth axis (m)   c_eye  the camera centre from the elevation axis (m)
  Q_eye the camera in the head frame (rotvec)          qT_eye camera-frame pointing rate (rad/C), T0 = -20 C
  k_az, k_el   scale on the encoder angles
The Navcam stereo rig (NR <- NL) is also given per the deck_joint (baseline at -20 C and its slopes in T and sol, the
rotation with its sol trend); the front Hazcams are one body-fixed mount (FL in RNAV) and the FL -> FR rig.

usage: deck_joint_model.py export JR_JSON [REPORT_JSON] [OUT_JSON]     -> the model file (+ jackknife sd from JR_*_st/jk)
       deck_joint_model.py check MODEL_JSON JR_JSON                    -> the model against the solved frame poses
       from deck_joint_model import load, pose;  R, C = pose(load(path), 'L', az_enc, el_enc, T)
"""
import glob, json, os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation as Rot

MD = 180e3 / np.pi


def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def RV(v): return Rot.from_rotvec(np.asarray(v, float)).as_matrix()


def load(path):
    return json.load(open(path))


def pose(m, eye, az, el, T=None):
    """R (cam <- RNAV, 3x3) and C (RNAV, m) of Navcam eye 'L' or 'R' at encoder az, el (rad) and temperature T (C)."""
    p = m['params']
    ka, ke = p['k_az'], p['k_el']
    dT = 0.0 if T is None else (T - p['T0_C'])
    R = RV(np.asarray(p[f'qT_{eye}_rad_per_C']) * dT) @ RV(p[f'Q_{eye}_rotvec_rad']) @ Ry(el * (1 + ke)).T @ Rz(az * (1 + ka)).T @ RV(p['W_rotvec_rad'])
    C = np.r_[p['P_xy_m'], 0.0] + RV(p['G_rotvec_rad']) @ Rz(az * (1 + ka)) @ (np.asarray(p['h_m']) + Ry(-el * (1 + ke)) @ np.asarray(p[f'c_{eye}_m']))
    return R, C


def cahv_like(m, eye, az, el, T=None):
    """The same pose as a camera axis (A), centre (C) and the image right / down directions in RNAV, for users of CAHV."""
    R, C = pose(m, eye, az, el, T)
    return dict(C=C.tolist(), A=R[2].tolist(), right=R[0].tolist(), down=R[1].tolist())


def _chain(jr):
    ch = jr['chain']
    q = {e: np.array(next(iter(ch[f'Q_{e}_mdeg'].values()))) / MD for e in 'LR'}
    # h_y and c_y are one quantity (a y offset along the elevation axis does not turn with el): fold h_y into c_L,y and c_R,y
    hh = np.array(ch['h_mm']) / 1e3; cL = np.array(ch['c_L_mm']) / 1e3; cR = np.array(ch['c_R_mm']) / 1e3
    cL[1] += hh[1]; cR[1] += hh[1]; hh[1] = 0.0
    ch = dict(ch, h_mm=(hh * 1e3).tolist(), c_L_mm=(cL * 1e3).tolist(), c_R_mm=(cR * 1e3).tolist())
    return dict(W_rotvec_rad=(np.array(ch['W_mdeg']) / MD).tolist(), P_xy_m=(np.array(ch['P_xy_mm']) / 1e3).tolist(),
                h_m=(np.array(ch['h_mm']) / 1e3).tolist(), c_L_m=(np.array(ch['c_L_mm']) / 1e3).tolist(), c_R_m=(np.array(ch['c_R_mm']) / 1e3).tolist(),
                Q_L_rotvec_rad=q['L'].tolist(), Q_R_rotvec_rad=q['R'].tolist(), G_rotvec_rad=(np.array(ch.get('G_pos_mdeg', [0, 0, 0])) / MD).tolist(),
                k_az=float(ch.get('angle_scale_ppm', {}).get('az', 0.0)) * 1e-6, k_el=float(ch.get('angle_scale_ppm', {}).get('el', 0.0)) * 1e-6,
                qT_L_rad_per_C=(np.array(ch.get('qT_mdeg_per_C', {}).get('L', [0, 0, 0])) / MD).tolist(),
                qT_R_rad_per_C=(np.array(ch.get('qT_mdeg_per_C', {}).get('R', [0, 0, 0])) / MD).tolist(), T0_C=-20.0)


def _flat(p):
    return np.concatenate([np.atleast_1d(np.asarray(v, float)) for k, v in sorted(p.items()) if k != 'T0_C'])


def export(jr_path, rep_path=None, out=None, jk_run=None):
    jr = json.load(open(jr_path))
    run = os.path.basename(jr_path)[3:-5]
    d = os.path.dirname(os.path.abspath(jr_path))
    jr_ = jk_run or run                                # the jackknifes may belong to a sibling run (e.g. k_el free)
    jks = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, f'jr_{jr_}_st[0-9].json')) + glob.glob(os.path.join(d, f'jr_{jr_}_jk[0-9].json')))]
    p = _chain(jr)
    sd = None
    if len(jks) >= 2:
        A = []
        for j in jks:
            q = _chain(j)
            # rotation vectors near +-pi (W, Q) compared as small rotations from the main solution
            row = {}
            for k, v in q.items():
                if k.endswith('rotvec_rad') and np.linalg.norm(p[k]) > 1.0:
                    row[k] = Rot.from_matrix(RV(v) @ RV(p[k]).T).as_rotvec()
                else:
                    row[k] = np.asarray(v, float) - np.asarray(p[k], float) if not isinstance(v, float) else v - p[k]
            A.append(row)
        g = len(A)
        sd = {k: (np.sqrt((g - 1) / g * ((np.array([np.atleast_1d(a[k]) for a in A]) - np.mean([np.atleast_1d(a[k]) for a in A], 0)) ** 2).sum(0))).tolist()
              for k in A[0] if k != 'T0_C'}
    m = dict(name='M2020 deck_joint mast model (Navcam, front Hazcams)', created=time.strftime('%Y-%m-%d %H:%M'), source_run=run,
             frame='ROVER_NAV_FRAME', angles='RSM encoder az, el (rad, product label)' if (jr.get('args') or {}).get('chain_angles') == 'encoder' else 'RSM resolver az, el (rad, product label)',
             equations={'R_cam_from_rnav': 'Rot(qT_eye (T - T0)) Rot(Q_eye) Ry(el (1 + k_el))^T Rz(az (1 + k_az))^T Rot(W)',
                        'C_rnav': '[P_x, P_y, 0] + Rot(G) Rz(az (1 + k_az)) (h + Ry(-el (1 + k_el)) c_eye)'},
             symbols={
                 'RNAV': 'rover navigation frame: x forward, y right, z down; origin and orientation set by the deck survey',
                 'camera frame': 'x right, y down, z along the optical axis (COLMAP)',
                 'az, el': 'RSM azimuth and elevation (rad) from the product label (resolver values unless angles says encoder)',
                 'T, T0': 'Navcam camera (plate) temperature of the frame and the reference -20 C',
                 'Rz(a), Ry(a)': 'right-handed rotation matrices by angle a about z and y',
                 'Rot(v)': 'rotation matrix of the rotation vector v (axis * angle)',
                 'W': 'rover side of the azimuth stage: rotation from RNAV into the azimuth-zero frame (contains the 180 deg convention flip, the azimuth zero offset and the azimuth-axis tilt)',
                 'P': 'the azimuth axis point where the axis meets the RNAV plane z = 0 (P_x, P_y), m',
                 'G': 'rotation applied to the position model: azimuth-axis tilt (x, y) and azimuth zero (z) as seen by the camera centres; independent of W',
                 'h': 'offset of the elevation axis from P, in the azimuth-rotated frame (x along the boom, z vertical = elevation-axis height), m; h_y is 0 by convention (folded into c_y)',
                 'c_L, c_R': 'camera centre of NL / NR from the elevation axis, in the head (elevation-rotated) frame, m; c_y is the lateral position of the eye from the azimuth axis (h_y folded in)',
                 'y_L, y_R': 'lateral position of NL / NR from the azimuth axis (h_y + c_y), m; y_L - y_R is the stereo baseline',
                 'Q_L, Q_R': 'rotation from the head frame to the NL / NR camera frame (the camera pointing in the head)',
                 'k_az, k_el': 'scale on the resolver angles: angle used = angle (1 + k)',
                 'qT_L, qT_R': 'camera-frame pointing rate per eye (rad/C), applied as Rot(qT (T - T0)); x/y parts are principal-point motion (dcx = fx qT_y, dcy = -fy qT_x), z is roll'},
             params=p, jackknife_sd=sd, n_jackknife=len(jks), jackknife_runs=jr_,
             survey_sigma_mm=jr.get('survey_sigma_mm'), deck_points_minus_survey_mm=jr.get('deck_points_minus_survey_mm'))
    if jr.get('fhaz_mount'):
        q = np.array(jr['fhaz_mount']['pose']); Rf = Rot.from_quat(q[:4] / np.linalg.norm(q[:4])).as_matrix()
        rg = np.array(jr['fhaz_mount']['rig']); Rr = Rot.from_quat(rg[:4] / np.linalg.norm(rg[:4])).as_matrix()
        m['fhaz'] = dict(R_FL_from_rnav_rotvec_rad=Rot.from_matrix(Rf).as_rotvec().tolist(), C_FL_m=(-Rf.T @ q[4:7]).tolist(),
                         rig_FR_from_FL=dict(rotvec_rad=Rot.from_matrix(Rr).as_rotvec().tolist(), t_m=rg[4:7].tolist(),
                                             baseline_m=float(np.linalg.norm(rg[4:7]))))
    if rep_path and os.path.exists(rep_path):
        r = json.load(open(rep_path))
        tr = r['rig_trends']
        m['navcam_rig'] = dict(model='NR <- NL: value = a + b (T + 20) + c (sol - 1000) / 1000 (station rigs of the deck_joint, robust fit)',
                               baseline_mm={k: tr['baseline_mm']['linear'][k] for k in ('coef', 'jk_se')},
                               C_R_in_L_mm={a: {k: tr[f'C_R_{a}_mm']['linear'][k] for k in ('coef', 'jk_se')} for a in 'xyz'},
                               rotvec_mdeg={a: {k: tr[f'rot_{a}_mdeg']['linear'][k] for k in ('coef', 'jk_se')} for a in ('rx', 'ry', 'rz')},
                               rotvec_knee250_mdeg={a: dict(design='a + b (T + 20) + c (sol - 1000) / 1000 + d max(sol - 250, 0) / 1000',
                                                            coef_abcd=tr[f'rot_{a}_mdeg']['knee250']['coef'], jk_se=tr[f'rot_{a}_mdeg']['knee250']['jk_se'],
                                                            value_at_sol1000_m20C=tr[f'rot_{a}_mdeg']['knee250']['coef'][0] + 0.75 * tr[f'rot_{a}_mdeg']['knee250']['coef'][3],
                                                            per_1000sol_before_250=tr[f'rot_{a}_mdeg']['knee250']['early'],
                                                            per_1000sol_after_250=tr[f'rot_{a}_mdeg']['knee250']['after'])
                                                    for a in ('rx', 'ry')},
                               note='rx = pitch, ry = yaw, rz = roll of NR (sensor frame); pitch and yaw use the knee at sol 250 (as the block_joint), roll linear')
        m['pointing_T_as_pp'] = r.get('pointing_T')
    out = out or os.path.join(d, 'deck_joint_mast_model.json')
    json.dump(m, open(out, 'w'), indent=1)
    print('wrote', out)
    return m


def check(model_path, jr_path):
    """The model's NL / NR poses against the solved frame poses of the run (frame_poses, rig_poses) - the chain residual
    without the per-frame freedom; needs the station json frames for the angles."""
    m = load(model_path); jr = json.load(open(jr_path))
    d = os.path.dirname(os.path.abspath(jr_path))
    enc = 'encoder' in m['angles']
    rows = []
    for fn in glob.glob(os.path.join(d, 'st_*.json')):
        s = json.load(open(fn)); tag = os.path.basename(fn)[3:-5]
        for f in s['frames']:
            r = f.get('rsm') or {}
            az, el = (r.get('az_encoder'), r.get('el_encoder')) if enc else (f['az'], f['el'])
            if az is None:
                continue
            R, C = pose(m, f['eye'], az, el, f.get('T'))
            rows.append(dict(tag=tag, name=f['name'], eye=f['eye'], C_model=C, R_model=R, C_block=np.array(f['C']), R_block=np.array(f['R'])))
    dc = np.array([np.linalg.norm(x['C_model'] - x['C_block']) for x in rows]) * 1e3
    dr = np.array([np.linalg.norm(Rot.from_matrix(x['R_model'] @ x['R_block'].T).as_rotvec()) for x in rows]) * MD
    print(f"{len(rows)} station frames: model vs the station blocks (deck-adjusted): centre median {np.median(dc):.2f} mm (95% {np.percentile(dc, 95):.2f}), "
          f"pointing median {np.median(dr):.1f} mdeg (95% {np.percentile(dr, 95):.1f})")
    return dict(n=len(rows), centre_mm=dict(median=float(np.median(dc)), p95=float(np.percentile(dc, 95))),
                pointing_mdeg=dict(median=float(np.median(dr)), p95=float(np.percentile(dr, 95))))


if __name__ == '__main__':
    if sys.argv[1] == 'export':
        export(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else None,
               sys.argv[5] if len(sys.argv) > 5 else None)
    elif sys.argv[1] == 'check':
        print(json.dumps(check(sys.argv[2], sys.argv[3]), indent=1))
