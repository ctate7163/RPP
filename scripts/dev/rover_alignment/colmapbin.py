import struct, json, numpy as np
NP={10:12,0:3,1:4,2:4,3:5,4:8,5:8,6:12,8:4,9:5,11:16}
def qmat(w,x,y,z):
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def cameras(p):
    b=open(p,'rb').read(); n=struct.unpack_from('<Q',b,0)[0]; o=8; out={}
    for i in range(n):
        cid,mid=struct.unpack_from('<Ii',b,o); o+=8; w,h=struct.unpack_from('<QQ',b,o); o+=16
        k=NP[mid]; out[cid]=(mid,w,h,struct.unpack_from(f'<{k}d',b,o)); o+=8*k
    return out
def rigs(p):
    b=open(p,'rb').read(); n=struct.unpack_from('<Q',b,0)[0]; o=8; out={}
    for i in range(n):
        rid,ns=struct.unpack_from('<II',b,o); o+=8
        sens={}
        if ns>0:
            t,sid=struct.unpack_from('<iI',b,o); o+=8; sens[sid]=(np.eye(3),np.zeros(3)); ref=sid
            for j in range(ns-1):
                t,sid=struct.unpack_from('<iI',b,o); o+=8; hp=b[o]; o+=1
                if hp:
                    q=struct.unpack_from('<7d',b,o); o+=56
                    sens[sid]=(qmat(*q[:4]),np.array(q[4:]))
                else: sens[sid]=None
        out[rid]=sens
    return out
def frames(p):
    b=open(p,'rb').read(); n=struct.unpack_from('<Q',b,0)[0]; o=8; out={}
    for i in range(n):
        fid,rid=struct.unpack_from('<II',b,o); o+=8
        q=struct.unpack_from('<7d',b,o); o+=56
        nd=struct.unpack_from('<I',b,o)[0]; o+=4
        ds=[]
        for j in range(nd): ds.append(struct.unpack_from('<iIQ',b,o)); o+=16
        out[fid]=(rid,qmat(*q[:4]),np.array(q[4:]),ds)
    assert o==len(b)
    return out
def poses(d, project):
    cams=cameras(d+'/cameras.bin'); rg=rigs(d+'/rigs.bin'); fr=frames(d+'/frames.bin')
    P=json.load(open(project)); out={}
    for im in P['images']:
        f=fr.get(im['frame_id'])
        if f is None: continue
        rid,R,t,ds=f
        m=[x for x in ds if x[2]==im['image_id']]
        if not m: continue
        cid=m[0][1]
        s=rg[rid].get(cid)
        if s is None: continue
        Rs,ts=s
        Rc=Rs@R; tc=Rs@t+ts
        out[im['name']]=dict(R=Rc,t=tc,C=-Rc.T@tc,cam=cams[cid],cid=cid,ds=im.get('downsample_scale',1.0),prior_C=im.get('prior_C'),native=im.get('native_size'))
    return out
