import numpy as np, cv2, sys
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
import cv2x as C
names=C.names; drop=['elevation','L_vs_row','label','far_label*','L','c_rg','c_bg','L_s48','c_rg_s48','c_bg_s48','L_max_below']
keep=[i for i,n in enumerate(names) if not any(n==d or (d.endswith('*') and n.startswith(d[:-1])) for d in drop)]
tiles=[]
for held in sys.argv[1:]:
    X=[];Y=[];Wt=[]
    for l in C.LABS:
        if l==held: continue
        y=C.D[l]['y']; m=(y>0)&(y<4); F=C.D[l]['F'][m][:,keep].astype(np.float32); y=y[m]
        idx=np.random.RandomState(1).permutation(len(y))[:25000]; F=F[idx]; y=y[idx]
        w=np.ones(len(y),np.float32)
        for c in np.unique(y): w[y==c]=1.0/(y==c).sum()
        X.append(F);Y.append(y);Wt.append(w/w.sum())
    m=HGB(max_iter=120,max_depth=4,learning_rate=0.08,l2_regularization=2.0,min_samples_leaf=400,random_state=0).fit(np.concatenate(X),np.concatenate(Y),sample_weight=np.concatenate(Wt)*1e5)
    F=C.D[held]['F'][:,:,keep].astype(np.float32).reshape(-1,len(keep))
    P=m.predict_proba(F)[:,list(m.classes_).index(1)].reshape(432,4096); np.save(f'{held}_psky_cv.npy',P.astype(np.float32))
    rgb=C.D[held]['rgb']; k=np.percentile(rgb,99.5); img=(np.clip(rgb/k,0,1)**(1/2.2)*255).astype(np.uint8)
    y=C.D[held]['y']; lab=img.copy()
    for v,col in ((1,(255,0,0)),(2,(0,255,0)),(3,(0,255,255))): lab[y==v]=col
    def over(mask):
        o=img.copy().astype(np.float32); o[mask]=o[mask]*0.45+np.array((255,80,0),np.float32)*0.55; return o.astype(np.uint8)
    a=np.load(f'{held}_alpha.npy')>127
    rows=[lab,over(a),over(P>0.8)]
    for r,t in zip(rows,(f'{held}: strip with your strokes (blue sky, green 100 m-1 km, yellow >1 km)','current rule: cleaned as sky (blue tint)','model, station held out of training: cleaned as sky (blue tint)')):
        r=cv2.resize(r,(2000,211),interpolation=cv2.INTER_AREA)
        cv2.putText(r,t,(8,20),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),3,cv2.LINE_AA); cv2.putText(r,t,(8,20),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
        tiles.append(r)
cv2.imwrite('/mnt/user-data/outputs/sky_model_first_training_heldout.jpg',np.concatenate(tiles,0),[cv2.IMWRITE_JPEG_QUALITY,86]); print(len(tiles))
