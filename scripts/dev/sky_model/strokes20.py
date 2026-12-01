import cv2, numpy as np
import os
# 1 Dec 2026: the labels live in D:\masks\sky_labels (staged as uploads/sky_labels); SKY_LABELS overrides
P=os.environ.get('SKY_LABELS','/mnt/user-data/uploads/sky_labels/shells20/').rstrip('/')+'/'; O='/mnt/user-data/outputs/sky_labels_shells20/'; O2='/mnt/user-data/outputs/sky_labels_more/'
MORE=('Sol0449','Sol0078_Z34')
def read(lab):
    """codes at 8192 x 865: 1 sky (blue), 2 terrain (yellow), 9 red; only pixels the painter changed"""
    a=cv2.imread(P+lab+'_paint.png',cv2.IMREAD_UNCHANGED)[...,:3].astype(int)
    # 1.1.0 (1 Dec 2026): the unpainted original beside the strips (shells20\originals) first - the 1 Dec strips
    # (Sol1968_Z34, Sol2022 again) keep theirs there; the 30 Nov ones were kept in the cloud session's outputs
    oo=P+'originals/'+lab+'_paint.png'
    if not os.path.isfile(oo):
        oo=(O if os.path.isfile(O+lab+'_paint.png') and lab not in MORE else O2)+lab+'_paint.png'
    if not os.path.isfile(oo):
        return read_by_color(a)
    o=cv2.imread(oo).astype(int)
    ch=np.abs(a-o).max(2)>24
    b,g,r=a[...,0],a[...,1],a[...,2]
    y=np.zeros(a.shape[:2],np.uint8)
    y[ch&(b>170)&(b-r>90)&(g>80)&(g<190)]=1
    y[ch&(r>200)&(g>160)&(b<120)&(r-b>120)]=2
    y[ch&(r>170)&(g<90)&(b<110)&(r-g>110)]=9
    return y,ch
MIN_BLOB_PX=50
# 1 Dec 2026 (Christian: "maybe I should annotate the ncam version and we can transfer those traces over to zcam"):
# a Mastcam-Z strip takes the strokes of the Navcam strip at the same stop (same site/drive, same azimuth grid:
# column 0 at azimuth 0, rows el +30..-8) wherever it has none of its own; its own strokes win.
CARRY={'Sol0789_Z34':'Sol0784','Sol0805_Z34':'Sol0797','Sol0817_Z34':'Sol0816','Sol1968_Z34':'Sol1965'}
def read_carried(lab):
    y,ch=read(lab)
    src=CARRY.get(lab)
    if src and os.path.isfile(P+src+'_paint.png'):
        y2,ch2=read(src)
        if y2.shape==y.shape:
            take=(y==0)&(y2>0)&(y2!=9); y=y.copy(); y[take]=y2[take]; ch=ch|take
    return y,ch
def read_by_color(a):
    """No unpainted original (the 30 Nov strips: theirs were kept only in a cloud session, and the panoramas have been
    remade since, so rebuild_originals.py cannot make them again). The stroke colors alone: on six unpainted strips
    (1 Dec 2026) the sky rule hit 0-142 scattered pixels and the terrain rule none, against 200k-400k painted pixels,
    so blobs under MIN_BLOB_PX are dropped; red is not read this way (one unpainted strip had 11k red-rule pixels)."""
    b,g,r=a[...,0],a[...,1],a[...,2]
    y=np.zeros(a.shape[:2],np.uint8)
    for code,m in ((1,(b>170)&(b-r>90)&(g>80)&(g<190)),(2,(r>200)&(g>160)&(b<120)&(r-b>120))):
        n,lab_,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        big=np.zeros(n,bool); big[1:]=st[1:,cv2.CC_STAT_AREA]>=MIN_BLOB_PX
        y[big[lab_]]=code
    return y,y>0
if __name__=='__main__':
    import glob,os,json
    out={}
    for f in sorted(glob.glob(P+'*_paint.png')):
        lab=os.path.basename(f)[:-10]; y,ch=read(lab)
        print(lab,'sky',int((y==1).sum()),'terrain',int((y==2).sum()),'red',int((y==9).sum()),'unclassified',int((ch&(y==0)).sum()))
        if (y==9).any():
            n,cc,st,_=cv2.connectedComponentsWithStats(cv2.dilate((y==9).astype(np.uint8),np.ones((41,41),np.uint8)))
            regs=[]
            for i in range(1,n):
                x,yy,w,h,a=st[i]
                if a<3000: continue
                regs.append(dict(az=[round(x/8192*360,1),round((x+w)/8192*360,1)],el=[round(30-yy/865*38,1),round(30-(yy+h)/865*38,1)],box=[int(x),int(yy),int(w),int(h)]))
            out[lab]=regs; print('   ',[(r['az'],r['el']) for r in regs])
    json.dump(out,open('red.json','w'),indent=1)
