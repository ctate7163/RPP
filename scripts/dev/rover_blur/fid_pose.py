"""The surveyed deck targets found in a station's primary Navcam frames (point-symmetry detector), and the rover's
pose from them alone (reprojection, the frames' aligned poses held).  usage: fid_pose.py <station> <block colmap> <fit dir>"""
import sys, json, os, numpy as np, cv2, pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, '/home/claude/rpp/src'); sys.path.insert(0, '/home/claude/rpp/scripts/dev/rover_model_study')
from colmapbin import poses
from rpp.ibr import rover_fit as rf
from rpp_studies.calibration import fiducials as FD
S, B, FIT = sys.argv[1], sys.argv[2], sys.argv[3]
st = json.load(open(S + '/station.json')); ps = poses(B + '/sparse/cahv_ba', B + '/project.json')
frames = []
for n in rf.primary_frames(st):
    jp = f'{S}/photometry_jpg/{n[:-4]}_image.jpg'
    if n in ps and os.path.isfile(jp):
        mid, w, h, prm = ps[n]['cam']
        frames.append(rf.Frame(n, ps[n]['R'], ps[n]['t'], pycolmap.Camera(model='THIN_PRISM_FISHEYE', width=w, height=h, params=list(prm)), cv2.imread(jp, cv2.IMREAD_GRAYSCALE)))
T = {k: (np.array(FD.SURVEY_MECH_MM[k]) + FD.MECH_TO_NAV_MM) / 1000 for k in FD.RIGID}
names = list(T); Xn = np.array([T[k] for k in names])
def detect(pose, search):
    R, t = rf.pose_matrix(pose); obs = []
    for fi, f in enumerate(frames):
        uv, ok = f.project(Xn @ R.T + t); h, w = f.image.shape; s = w / 5120.0
        for j in range(len(names)):
            if not ok[j] or not (25 < uv[j, 0] < w - 25 and 25 < uv[j, 1] < h - 25): continue
            d = FD.detect_target(f.image, uv[j, 0], uv[j, 1], s, search_full_px=search)
            if d: obs.append((fi, j, d['x'], d['y'], s))
    return obs
def resid(x, obs, base):
    R0, t0 = rf.pose_matrix(base); dR = Rot.from_rotvec(x[:3]).as_matrix(); c = Xn.mean(0) @ R0.T + t0
    out = []
    for fi, j, x_, y_, s in obs:
        P = dR @ (R0 @ Xn[j] + t0 - c) + c + x[3:]
        uv, _ = frames[fi].project(P[None]); out += [(uv[0, 0] - x_) / s, (uv[0, 1] - y_) / s]      # full-res px
    return np.array(out)
lab = json.load(open(FIT + '/rover_deck_label.json')); fit = json.load(open(FIT + '/rover_deck.json'))
obs = detect(lab, 14.0)
r0 = resid(np.zeros(6), obs, lab)
sol = least_squares(resid, np.zeros(6), args=(obs, lab), loss='soft_l1', f_scale=1.5)
x = sol.x
# second pass: detect again at the solved pose with a small search, solve again
R0, t0 = rf.pose_matrix(lab); c = Xn.mean(0) @ R0.T + t0; dR = Rot.from_rotvec(x[:3]).as_matrix()
p2 = dict(lab); p2['R_block_from_rnav'] = (dR @ R0).tolist(); p2['t_block_from_rnav'] = (dR @ (t0 - c) + c + x[3:]).tolist()
obs2 = detect(p2, 5.0)
sol2 = least_squares(resid, np.zeros(6), args=(obs2, p2), loss='soft_l1', f_scale=1.0); x2 = sol2.x
dR2 = Rot.from_rotvec(x2[:3]).as_matrix(); R1, t1 = rf.pose_matrix(p2); c1 = Xn.mean(0) @ R1.T + t1
p3 = dict(p2); p3['R_block_from_rnav'] = (dR2 @ R1).tolist(); p3['t_block_from_rnav'] = (dR2 @ (t1 - c1) + c1 + x2[3:]).tolist()
rr = resid(np.zeros(6), obs2, p3).reshape(-1, 2); rf_ = resid(np.zeros(6), obs2, fit).reshape(-1, 2); rl = resid(np.zeros(6), obs2, lab).reshape(-1, 2)
rms = lambda a: float(np.sqrt((a ** 2).sum(1).mean()))
# covariance of the pose from the targets (formal), as the sd of a deck point 1 m from the targets' centroid
J = sol2.jac; cov = np.linalg.inv(J.T @ J) * (rms(rr) ** 2 / 2)
sd_rot = np.degrees(np.sqrt(np.diag(cov)[:3])); sd_t = 1000 * np.sqrt(np.diag(cov)[3:])
def diff(pa, pb):
    Ra, ta = rf.pose_matrix(pa); Rb, tb = rf.pose_matrix(pb)
    X = np.array([[0.09, 0, -1.13], [-1.2, 0.0, -1.13]]); d = (X @ Rb.T + tb) - (X @ Ra.T + ta)
    return np.degrees(np.linalg.norm(Rot.from_matrix(Ra.T @ Rb).as_rotvec())), 1000 * np.linalg.norm(d, axis=1)
from collections import Counter
tg = Counter(names[j] for _, j, *_ in obs2)
print(os.path.basename(S), 'frames', len(frames), '| target observations', len(obs2), dict(tg))
print('   reprojection rms, full-res px: label placement %.2f | body+VF-plane fit (bundle s) %.2f | targets-only pose %.2f' % (rms(rl), rms(rf_), rms(rr)))
a1, d1 = diff(p3, fit); a2, d2 = diff(p3, lab)
print('   targets-only pose vs bundle-s fit: %.3f deg, deck center %.1f mm, stern %.1f mm | vs label: %.3f deg, %.1f mm, %.1f mm' % (a1, d1[0], d1[1], a2, d2[0], d2[1]))
print('   formal sd of the targets-only pose: rot %s deg, t %s mm' % (np.round(sd_rot, 3), np.round(sd_t, 2)))
json.dump(dict(pose=p3, obs=[(frames[fi].name, names[j], x_, y_, s) for fi, j, x_, y_, s in obs2]), open(FIT + '/fid_pose.json', 'w'))
