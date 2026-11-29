import numpy as np, sys
name=sys.argv[1]
z=np.load(f'/tmp/f3d/{name}_stages.npz'); H0,H1,E,N=z['H0'],z['H1'],z['east'],z['north']
import glob
s=np.load(glob.glob(f'/mnt/user-data/uploads/rover_blocks_f3--single_sites/{name}/*_station_scape_terrain.npz')[0]); V=s['V']
# page frame: x east, y up, z south -> east=x, north=-z ; grid index by nearest (east,north) - grid axes are e1,e2, not east/north: build KD
from scipy.spatial import cKDTree
sub=4
t=cKDTree(np.stack([E[::sub,::sub].ravel(),N[::sub,::sub].ravel()],1))
_,i=t.query(np.stack([V[:,0],-V[:,2]],1))
h1=H1[::sub,::sub].ravel()[i]; h0=H0[::sub,::sub].ravel()[i]
dv=V[:,1]-h1
r=np.hypot(V[:,0],V[:,2])
ok=np.isfinite(dv)&(r<19.5)
print('sheet vertices', len(V), 'above cleaned grid by >0.3 m:', int((ok&(dv>0.3)).sum()), ' below by >0.3:', int((ok&(dv<-0.3)).sum()))
up=ok&(dv>0.3)
print(' of those above: where the floater rule lowered the grid (H0-H1>0.3):', int((up&((h0-h1)>0.3)).sum()))
dn=ok&(dv<-0.3)
import collections
for m,lab in ((up,'above'),(dn,'below')):
    xs=V[m]
    if len(xs):
        hh,xe,ye=np.histogram2d(xs[:,0],-xs[:,2],bins=[np.arange(-20,21,2),np.arange(-20,21,2)])
        idx=np.argsort(hh.ravel())[::-1][:6]
        print(lab,[(xe[k//20],ye[k%20],int(hh.ravel()[k])) for k in idx if hh.ravel()[k]>0], 'max dev', float(np.abs(dv[m]).max()))
