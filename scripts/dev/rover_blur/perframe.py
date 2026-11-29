import json, sys, numpy as np
sys.path.insert(0,'/home/claude/rstudy'); from colmapbin import poses
from scipy.spatial.transform import Rotation as Rot
S0='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'; B0='/mnt/user-data/uploads/rover_blocks_f3/'
s,b=sys.argv[1],sys.argv[2]
ps=poses(B0+b+'/colmap/sparse/cahv_ba',B0+b+'/colmap/project.json')
P={i['name']:i for i in json.load(open(B0+b+'/colmap/project.json'))['images']}
st=json.load(open(S0+s+'/station.json'))
nm=sorted([n for n in st['images'] if n in ps and n[0]=='N'], key=lambda n:n[9:19])
if len(sys.argv)>3: print({k:(v if not isinstance(v,(list,dict)) else '...') for k,v in P[nm[0]].items()})
X=np.array([0.0,0.0,0.0])   # use prior frame origin: point 1.5 m below/forward of the mast in the label frame
rows=[]
for n in nm:
    Rl=np.array(P[n]['prior_R_w2c']); Cl=np.array(P[n]['prior_C']); R=ps[n]['R']; C=ps[n]['C']
    Rbw=R.T@Rl; t=C-Rbw@Cl      # block_from_labelworld, per frame
    rows.append((n,Rbw,t))
Rm=Rot.from_matrix(np.array([r[1] for r in rows])).mean().as_matrix()
# deck center in the label world frame: mean camera center minus ~1.2 m along label 'down'? use centroid of prior_C shifted
Cc=np.mean([P[n]['prior_C'] for n in nm],0)
pts=[Cc, Cc+Rm.T@np.array([0,0,-1.0])]   # the head, and 1 m below it in the block's vertical
ref=[np.median([R_@p+t_ for _,R_,t_ in rows],0) for p in pts]
t0=int(nm[0][9:19])
for n,R_,t_ in rows:
    d=[1000*(R_@p+t_-r) for p,r in zip(pts,ref)]
    ang=np.degrees(Rot.from_matrix(Rm.T@R_).as_rotvec())
    print('%s %s t+%6ds ds%.0f  head %6.1f %6.1f %6.1f | 1m below %6.1f %6.1f %6.1f mm | rot %5.2f %5.2f %5.2f deg  T %s'%(n[:3],n[4:8],int(n[9:19])-t0,ps[n]['ds'],*d[0],*d[1],*ang,P[n].get('temperature_c',P[n].get('temp_c',''))))
