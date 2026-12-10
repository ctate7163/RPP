import json, numpy as np, sys
sys.path.insert(0, '/home/claude/rpp/src')
from fisher import rotv
from rpp_studies.calibration.fiducials import survey_nav_m
M = json.load(open('/mnt/user-data/uploads/_transfer/mast_pf3/M2020_mast.json'))
CH = M['chain']['params']
def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
R1 = lambda v: rotv(np.asarray(v)[None])[0]
def cam_pose(eye, az, el):
    """R cam-from-rnav, C centre (rnav m) from the PF3 chain, az/el in rad (RSM resolver convention), T = T0."""
    if eye in ('NL', 'NR'):
        Q = CH['Q_L_rotvec_rad' if eye == 'NL' else 'Q_R_rotvec_rad']; c = CH['c_L_m' if eye == 'NL' else 'c_R_m']
    else:
        z = M['zcam'][eye + '034']; Q, c = z['Q_rotvec_rad'], z['c_m']
    ele = el * (1 + CH['k_el'])
    R = R1(Q) @ Ry(ele).T @ Rz(az).T @ R1(CH['W_rotvec_rad'])
    C = np.r_[CH['P_xy_m'], 0.0] + R1(CH['G_rotvec_rad']) @ Rz(az) @ (np.asarray(CH['h_m']) + Ry(-ele) @ np.asarray(c))
    return R, C
def mounts():
    RL, CL = cam_pose('NL', 0.3, -0.5)
    out = {}
    for e in ('NR', 'ZL', 'ZR'):
        R, C = cam_pose(e, 0.3, -0.5); out[e] = (R @ RL.T, RL @ (C - CL))
    return out
FH = {}
for e, (Rv, C) in {'FL': (M['hazcam']['F']['R_L_rotvec_rad'], M['hazcam']['F']['C_L_m'])}.items():
    FH[e] = (R1(Rv), np.asarray(C))
_rig = R1(M['hazcam']['F']['rig_rotvec_rad'])
FH['FR'] = (_rig @ FH['FL'][0], FH['FL'][1] + FH['FL'][0].T @ np.asarray(M['hazcam']['F']['C_R_in_L_m']))
FID = survey_nav_m(['AFT1', 'RPFA1', 'RPFA2', 'TDF1', 'TDF2', 'TDF3', 'TDF4', 'LDIFF', 'RDIFF'])
DECK_CENTER = np.mean([FID[k] for k in ('AFT1', 'RPFA1', 'RPFA2', 'TDF1', 'TDF2', 'TDF3')], axis=0)
def head_pose(eye, heading, down):
    """Upright camera looking along heading (rad, from +x toward +y) and down by `down` (rad)."""
    return cam_pose(eye, heading + np.pi, np.pi / 2 - down)
