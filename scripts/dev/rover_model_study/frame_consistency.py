"""Per station: each frame's SfM pose against its label pose (project.json priors), after one rigid fit over the
station's frames - what rover_deck.rover_pose sees."""
import json, sys, numpy as np
sys.path.insert(0, '/home/claude/rstudy')
from colmapbin import poses
from scipy.spatial.transform import Rotation as Rot
S0 = '/mnt/user-data/uploads/rover_blocks_f3--single_sites/'
B0 = '/mnt/user-data/uploads/rover_blocks_f3/'
for s in sys.argv[1:]:
    a = json.load(open(S0 + s + '/with_rover/step_ods.json')); blk = a['argv'][1].split('\\')[-1]
    st = json.load(open(S0 + s + '/station.json'))
    ps = poses(B0 + blk + '/colmap/sparse/cahv_ba', B0 + blk + '/colmap/project.json')
    P = json.load(open(B0 + blk + '/colmap/project.json'))
    pri = {im['name']: im for im in P['images']}
    nm = [n for n in st['images'] if n in ps and n[0] == 'N']
    Rs = [ps[n]['R'].T @ np.array(pri[n]['prior_R_w2c']) for n in nm]      # block_from_world(label)
    R = Rot.from_matrix(np.array(Rs)).mean().as_matrix()
    ts = np.array([ps[n]['C'] - R @ np.array(pri[n]['prior_C']) for n in nm]); t = np.median(ts, 0)
    print(s, blk, len(nm), 'frames')
    for n, Ri, ti in zip(nm, Rs, ts):
        dev = np.degrees(np.linalg.norm(Rot.from_matrix(R.T @ Ri).as_rotvec()))
        print('   %s %5.3f deg  %6.1f mm  ds %.2f' % (n[:30] + n[-14:-4], dev, 1000 * np.linalg.norm(ti - t), ps[n]['ds']))
