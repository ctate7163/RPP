import numpy as np, sys, json, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
LABS=['Sol2009','Sol0784','Sol0477','Sol1411','Sol1601','Sol1883']
D={l:np.load(f'{l}.npz',allow_pickle=True) for l in LABS}
names=[str(n) for n in D[LABS[0]]['names']]
def run(drop, binary=False, n_max=25000, **kw):
    keep=[i for i,n in enumerate(names) if not any(n==d or (d.endswith('*') and n.startswith(d[:-1])) for d in drop)]
    S={}
    for l in LABS:
        y=D[l]['y']; m=(y>0)&(y<4); S[l]=(D[l]['F'][m][:,keep].astype(np.float32), y[m])
    out={}
    for held in LABS:
        X=[];Y=[];Wt=[]
        for l in LABS:
            if l==held: continue
            F,y=S[l]; idx=np.random.RandomState(1).permutation(len(y))[:n_max]; F=F[idx]; y=y[idx]
            if binary: y=np.where(y==1,1,2)
            w=np.ones(len(y),np.float32)
            for c in np.unique(y): w[y==c]=1.0/(y==c).sum()
            X.append(F);Y.append(y);Wt.append(w/w.sum())
        p=dict(max_iter=120,max_depth=4,learning_rate=0.08,l2_regularization=2.0,min_samples_leaf=400,random_state=0); p.update(kw)
        m=HGB(**p).fit(np.concatenate(X),np.concatenate(Y),sample_weight=np.concatenate(Wt)*1e5)
        F,y=S[held]; P=m.predict_proba(F); out[held]=(P[:,list(m.classes_).index(1)],y)
    return out
def table(tag,out,ths=(0.5,0.8,0.95)):
    for th in ths:
        sr=[float(((p>th)&(y==1)).sum()/max((y==1).sum(),1)) for p,y in out.values()]
        lk=[float(((p<=th)&(y>1)).sum()/max((y>1).sum(),1)) for p,y in out.values()]
        print(f"{tag:28s} th {th}: sky cleaned mean {np.mean(sr):.3f} min {np.min(sr):.3f} | land kept mean {np.mean(lk):.3f} min {np.min(lk):.3f}  [{' '.join(f'{a:.2f}/{b:.2f}' for a,b in zip(sr,lk))}]",flush=True)
if __name__=='__main__':
    V={'all':[], 'no_elev':['elevation'], 'no_abs':['elevation','L_vs_row','label','far_label*'],
       'lean':['elevation','L_vs_row','label','far_label*','L','c_rg','c_bg','L_s48','c_rg_s48','c_bg_s48','L_max_below']}
    for k in sys.argv[1:]:
        table(k,run(V[k])); table(k+' binary',run(V[k],binary=True))
