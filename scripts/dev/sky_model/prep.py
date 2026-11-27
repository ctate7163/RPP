import numpy as np, cv2, sys
sys.path.insert(0, '.')
from feats import strip_inputs, features
U = '/mnt/user-data/uploads/rover_blocks_f3--single_sites/'
for lab in sys.argv[1:]:
    x = strip_inputs(U + lab, lab); F, N = features(x)
    y = cv2.imread(f'/mnt/attach/outputs/sky_labels_painted/A_hard_{lab}_labels.png', cv2.IMREAD_UNCHANGED)
    np.savez_compressed(f'{lab}.npz', F=F.astype(np.float16), y=y, names=np.array(N), rgb=x['rgb'].astype(np.float32), label_vals=np.unique(x['label']))
    print(lab, F.shape, 'depth labels', np.unique(x['label']), 'nan', int(np.isnan(F).sum()), 'painted', int((y > 0).sum()))
