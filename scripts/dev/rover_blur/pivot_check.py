import json, sys, numpy as np
sys.path.insert(0,'/home/claude/rstudy'); sys.path.insert(0,'/home/claude/rpp/src')
from colmapbin import poses
from rpp.ibr.station import fit_pivot, mastcamz_height_pivot
S0='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'; B0='/mnt/user-data/uploads/rover_blocks_f3/'
BL={'Sol0052':'mars2020_sol_0015_van_zyl_overlook_huge','Sol0474':'mars2020_sol_0460_rockytop_zcam','Sol0960':'mars2020_sol_0960_airey_hill_zcam','Sol1308':'mars2020_sol_1307_pico_turquino_zcam','Sol1411':'mars2020_sol_1359_south_arm_zcam'}
AX=np.array([0.80119,0.55688])      # DJ32 azimuth axis in RNAV (m)
for s,b in BL.items():
    ps=poses(B0+b+'/colmap/sparse/cahv_ba',B0+b+'/colmap/project.json')
    st=json.load(open(S0+s+'/station.json')); sol=s[3:]
    allf=[n for n in st['images'] if n in ps and n[0]=='N']; own=[n for n in allf if n[4:8]==sol]
    up=np.array(st['up_block'])
    def piv(nm):
        C=np.array([ps[n]['C'] for n in nm]); R=np.array([ps[n]['R'] for n in nm]); G=[n[:2] for n in nm]
        f=fit_pivot(C,R,G); p2,h=mastcamz_height_pivot(np.array(f['pivot']),C,R,G,up); return np.array(f['pivot']),p2,f['rms_m']
    Pa,Pa2,ra=piv(allf); Po,Po2,ro=piv(own)
    # the rover pose in the current alignment: fitted (rover_fit) pose
    dk=json.load(open(f'fitb_{s}/rover_deck.json')); R=np.array(dk['R_block_from_rnav']); t=np.array(dk['t_block_from_rnav'])
    a=-R[:,2]; q=R@np.array([AX[0],AX[1],-2.0])+t           # axis direction (rover up) and a point on it
    def off(P): v=P-q; return 1000*np.linalg.norm(v-(v@a)*a)
    tilt=np.degrees(np.arccos(abs(a@up)))
    print('%s tilt %.1f deg | frames all %d own %d | station.json pivot off the mast axis %.1f mm | fitted point (own frames) off axis %.1f mm, rms %.1f mm | own-frames pivot after the move up: %.1f mm off axis (moved %.0f mm along gravity) | all-vs-own fitted point %.1f mm'%(
        s,tilt,len(allf),len(own),off(np.array(st['pivot_block_m'])),off(Po),1000*ro,off(Po2),1000*np.linalg.norm(Po2-Po),1000*np.linalg.norm(Pa-Po)))
