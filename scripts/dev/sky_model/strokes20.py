import cv2, numpy as np
import os
P='/mnt/user-data/uploads/_transfer/sky_labels/shells20/'; O='/mnt/user-data/outputs/sky_labels_shells20/'; O2='/mnt/user-data/outputs/sky_labels_more/'
MORE=('Sol0449','Sol0078_Z34')
def read(lab):
    """codes at 8192 x 865: 1 sky (blue), 2 terrain (yellow), 9 red; only pixels the painter changed"""
    a=cv2.imread(P+lab+'_paint.png',cv2.IMREAD_UNCHANGED)[...,:3].astype(int); o=cv2.imread((O if os.path.isfile(O+lab+'_paint.png') and lab not in MORE else O2)+lab+'_paint.png').astype(int)
    ch=np.abs(a-o).max(2)>24
    b,g,r=a[...,0],a[...,1],a[...,2]
    y=np.zeros(a.shape[:2],np.uint8)
    y[ch&(b>170)&(b-r>90)&(g>80)&(g<190)]=1
    y[ch&(r>200)&(g>160)&(b<120)&(r-b>120)]=2
    y[ch&(r>170)&(g<90)&(b<110)&(r-g>110)]=9
    return y,ch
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
