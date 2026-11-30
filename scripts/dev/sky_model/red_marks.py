import sys, os, json, numpy as np, cv2
sys.path.insert(0,'/home/claude/rpp/scripts/dev/sky_model'); sys.path.insert(0,os.path.dirname(__file__))
from feats import strip_inputs, W, R0, NR
import strokes20 as L
U='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'
red=json.load(open('red.json'))
def txt(im,s):
    cv2.putText(im,s,(6,16),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),3); cv2.putText(im,s,(6,16),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1); return im
for lab,regs in red.items():
    x=strip_inputs(U+lab,lab); y8,_=L.read(lab)
    paint=cv2.resize(cv2.imread(L.P+lab+'_paint.png')[:864],(W,NR),interpolation=cv2.INTER_AREA)
    pv=cv2.imread(U+lab+'/provenance.png'); f2=pv.shape[1]//W
    pv=pv[R0*f2:(R0+NR)*f2][f2//2::f2,f2//2::f2]
    plain=(np.clip(x['rgb']/np.percentile(x['rgb'],99.7),0,1)**0.6*255).astype(np.uint8)
    labc=np.array([(0,0,0),(60,160,60),(230,200,160),(0,0,255),(40,90,160)],np.uint8)[np.clip(x['label'],0,4)]
    wim=cv2.applyColorMap((x['w']*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
    lr=x['lr']; rim=cv2.applyColorMap((np.clip((lr-0.3)/2.5,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO); rim[x['cnt']<0.5]=(255,255,255)
    r9=cv2.resize((y8[:864]==9).astype(np.uint8),(W,NR),interpolation=cv2.INTER_AREA)>0
    for i,rg in enumerate(regs):
        bx,by,bw,bh=[v//2 for v in rg['box']]
        c0=max(0,bx-60); c1=min(W,bx+bw+60); r0=max(0,by-70); r1=min(NR,by+bh+70)
        inside=np.zeros((NR,W),np.uint8)
        cs,_=cv2.findContours(r9.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(inside,cs,-1,1,-1); m=(inside>0); m[:, :c0]=0; m[:, c1:]=0
        n=max(m.sum(),1); lb=x['label']
        stat=dict(px=int(n),not_imaged=round(float((x['imaged'][m]<0.5).mean()),2),mesh=round(float((lb[m]==1).mean()),2),plane=round(float((lb[m]==4).mean()),2),far=round(float((lb[m]==2).mean()),2),none=round(float((lb[m]==0).mean()),2),sky_weight_mean=round(float(x['w'][m].mean()),2),range_m_median_on_surface=round(float(10**np.median(lr[m&(x['cnt']>0.5)])),1) if (m&(x['cnt']>0.5)).any() else None)
        print(lab,rg['az'],rg['el'],stat)
        rows=[txt(a[r0:r1,c0:c1].copy(),t) for a,t in ((paint,f'{lab} az {rg["az"]} painted strip'),(plain,'16-bit left eye, plain'),(pv,'provenance (source frame colors; pale = no frame)'),(wim,'render sky weight'),(labc,'depth label: green mesh, brown plane, pale far, black none'),(rim,'range (white: no surface)'))]
        im=np.vstack(rows); s=min(1.0,1800/im.shape[1]); s=max(s, 0.0)
        if im.shape[1]<900: im=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
        elif s<1: im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'red_{lab}_{i}.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,88])
