import json, sys, numpy as np
sys.path.insert(0,'/home/claude/rstudy'); from colmapbin import poses
from scipy.spatial.transform import Rotation as Rot
S0='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'; B0='/mnt/user-data/uploads/rover_blocks_f3/'
BL={'Sol0052':'mars2020_sol_0015_van_zyl_overlook_huge','Sol0474':'mars2020_sol_0460_rockytop_zcam','Sol0960':'mars2020_sol_0960_airey_hill_zcam','Sol1308':'mars2020_sol_1307_pico_turquino_zcam','Sol1411':'mars2020_sol_1359_south_arm_zcam'}
for s,b in BL.items():
    ps=poses(B0+b+'/colmap/sparse/cahv_ba',B0+b+'/colmap/project.json')
    P={i['name']:i for i in json.load(open(B0+b+'/colmap/project.json'))['images']}
    st=json.load(open(S0+s+'/station.json')); sol=s[3:]
    nm=[n for n in st['images'] if n in ps and n[0]=='N']
    own=[n for n in nm if n[4:8]==sol]
    # stereo baselines
    bl=[]
    for n in own:
        if n[1]=='L':
            r=[m for m in own if m[1]=='R' and m[4:23]==n[4:23]]
            if r: bl.append(1000*np.linalg.norm(ps[n]['C']-ps[r[0]]['C']))
    # similarity fit label centers -> sfm centers (own frames)
    A=np.array([P[n]['prior_C'] for n in own]); Bc=np.array([ps[n]['C'] for n in own])
    a0,b0=A-A.mean(0),Bc-Bc.mean(0)
    U,Sg,Vt=np.linalg.svd(a0.T@b0); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R=Vt.T@D@U.T
    sc=(Sg*np.diag(D)).sum()/(a0**2).sum()
    res=np.linalg.norm(b0-sc*a0@R.T,axis=1)*1000; res1=np.linalg.norm(b0-a0@R.T,axis=1)*1000
    print(s,'own frames',len(own),'of',len(nm),'| baseline mm median %.2f (min %.2f max %.2f)'%(np.median(bl),min(bl),max(bl)),'| centers: scale %.4f, rms %.1f mm with scale, %.1f without; spread of centers %.0f mm'%(sc,np.sqrt((res**2).mean()),np.sqrt((res1**2).mean()),1000*np.sqrt((a0**2).sum(1).mean())))
    kinds={}
    for n in st['images']: kinds[n[:2]+('_own' if n[4:8]==sol else '_other')]=kinds.get(n[:2]+('_own' if n[4:8]==sol else '_other'),0)+1
    print('    station images:',kinds)
