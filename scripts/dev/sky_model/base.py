import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0,'/home/claude/rpp/src')
from rpp.ibr import sky as S
U=Path('/mnt/user-data/uploads/rover_blocks_f3--single_sites')
for lab in sys.argv[1:]:
    d=Path('/tmp/look')/lab; d.mkdir(exist_ok=True)
    for f in (U/lab).iterdir():
        if f.suffix in('.png','.npz') and not (d/f.name).exists(): (d/f.name).symlink_to(f)
    r=S.station_sky(d,lab,force=True)
    a=cv2.resize(r['alpha'],(4096,2048),interpolation=cv2.INTER_AREA)[683:683+432]
    np.save(f'{lab}_alpha.npy',a); print(lab,'alpha',a.shape,round(float((a>127).mean()),3))
