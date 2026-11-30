import cv2, numpy as np
def strip16(eye):
    H=eye.shape[0]; r0=int(round((90-30)/180*H)); r1=r0+int(round(38/180*H))
    return cv2.resize(eye[r0:r1,:,:3].astype(np.float32),(4096,432),interpolation=cv2.INTER_AREA)
def tone(s, p=1.5, sat=1.6):
    """Darker, with more contrast in the bright end: (linear / white) ** p, colors spread about the gray by sat."""
    lum=s.mean(2); base=1.35*np.median(lum[:300])
    col=np.percentile(lum,97,axis=0).astype(np.float32); k=341           # the glare by azimuth (30 deg), wrapped
    col=cv2.blur(np.concatenate([col[-k:],col,col[:k]])[None,:],(k,1))[0,k:-k]
    wh=np.maximum(col, min(np.percentile(lum,99.9), base))[None,:,None]
    x=np.clip(s/wh,0,1.2); g=x.mean(2,keepdims=True)
    x=np.clip(g+(x-g)*sat,0,1.2)
    return (np.clip(x**p,0,1)*255+0.5).astype(np.uint8)
if __name__=='__main__':
    U='/mnt/user-data/uploads/rover_blocks_f3--single_sites/'
    rows=[]
    for lab in ('Sol1601','Sol2009','Sol1411','Sol0477','Sol1883'):
        s=strip16(cv2.imread(U+f'{lab}/{lab}_ods_left_16.png',-1))
        rows.append(tone(s)[:, ::2])
    cv2.imwrite('tone_test2.jpg', np.vstack(rows))
