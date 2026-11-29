import json, glob, os, numpy as np
from scipy.spatial.transform import Rotation as Rot
for d in sorted(glob.glob('Sol*')):
    a,b=d+'/station.json',d+'/ods.json'
    if not (os.path.isfile(a) and os.path.isfile(b)): continue
    st=json.load(open(a)); o=json.load(open(b)).get('station') or {}
    if 'pivot_block_m' not in o: print(d,'no station in ods.json'); continue
    mm=1000*np.linalg.norm(np.array(st['pivot_block_m'])-np.array(o['pivot_block_m']))
    dg=np.degrees(np.linalg.norm(Rot.from_matrix(np.array(st['R_block_from_enu']).T@np.array(o['R_block_from_enu'])).as_rotvec()))
    print('%-12s moved %8.1f mm %6.3f deg %s'%(d,mm,dg,'  <==' if mm>2 or dg>0.02 else ''))
