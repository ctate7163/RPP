import sys, numpy as np, json
sys.path.insert(0,'/home/claude/rpp/src')
from rpp.ibr import model_check as mc
name=sys.argv[1]; d='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'+name
parts=mc.load_parts(d,name); cs=[mc.Caster(p) for p in parts]
by={c.part['name']:c for c in cs}
s=np.load(f'{d}/{name}_station_scape_shell.npz'); lay=s['layer']; Fs=s['F']; Vs=s['V']
tl=lay[Fs].max(1)  # 1 if any back vertex
r=np.linalg.norm(Vs,axis=1); rr=r[Fs]; ratio=rr.max(1)/np.maximum(rr.min(1),1e-6)
tot={}
for e in mc.OFF_EYES:
    pic=mc.draw(cs,e,width=2048,el_range=(-25,25))
    dd,h,el=mc.directions(2048,(-25,25))
    o=np.asarray(e,np.float32)[None]
    rays=np.concatenate([np.broadcast_to(o,dd.shape),dd],1).astype(np.float32)
    hh=by['horizon'].scene.cast_rays(mc.o3d.core.Tensor(rays)) if hasattr(mc,'o3d') else None
    import open3d as o3d
    hh=by['horizon'].scene.cast_rays(o3d.core.Tensor(rays))
    prim=hh['primitive_ids'].numpy().astype(np.int64)
    cur=pic['curtain'].ravel()
    p=prim[cur]
    t=hh['t_hit'].numpy()[cur]
    vr=Vs[Fs[p]]; hdmin=np.hypot(vr[...,0],vr[...,2]).min(1)
    k=f"{e}"
    tot[k]=dict(n=int(cur.sum()), share=round(float(cur.mean())*100,3), back=round(float((tl[p]==1).mean()),3),
       t_med=round(float(np.median(t)),1) if len(t) else None, near_hd_med=round(float(np.median(hdmin)),1) if len(t) else None,
       ratio_med=round(float(np.median(ratio[p])),2) if len(t) else None,
       el_med=round(float(np.median(np.repeat(el,2048)[cur])),1) if len(t) else None)
print(name, json.dumps(tot,indent=0))
