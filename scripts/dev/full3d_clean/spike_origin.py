"""Which of mesh.ply's triangles make a spike, and which mesh step made them: python spike_origin.py <station dir> east north [radius]
Triangle order in mesh.ply (rpp.ibr.mesh.tidy_sheets): measured, crack bridges, hole fans, then the fill."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/rpp/scripts/dev/full3d_clean')
import sheetio
d = sys.argv[1]; E0, N0 = float(sys.argv[2]), float(sys.argv[3]); rad = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
V, F, P, u, n, e, fill, st, rep = sheetio.load(d)
td = rep['fill']['tidy']; mo = td['measured_out']; nz = td['cracks_bridged']['triangles']; nc = td['holes_closed']['triangles']
kind = np.full(len(F), 'measured', object); kind[mo - nz - nc:mo - nc] = 'crack bridge'; kind[mo - nc:mo] = 'hole fan'; kind[mo:] = 'fill'
C = V[F].mean(1) - P
ce, cn, ch = C @ e, C @ n, C @ u
near = np.hypot(ce - E0, cn - N0) < rad
gr = np.percentile(ch[np.hypot(ce - E0, cn - N0) < 2.0], 20)            # the local ground
T = V[F[near]]
tall = (T @ u).max(1) - (T @ u).min(1)
edge = np.max(np.linalg.norm(T - np.roll(T, 1, 1), axis=2), 1)
hi = ch[near] - gr
sel = hi > 0.25
print(f'ground {gr:.2f} m about the pivot; triangles within {rad} m: {near.sum()}, standing over 0.25 m above it: {sel.sum()}')
for k in ('measured', 'crack bridge', 'hole fan', 'fill'):
    m = sel & (kind[near] == k)
    if m.any():
        print(f'  {k:12s} {m.sum():6d}  height up to {hi[m].max():.2f} m, longest edge median {np.median(edge[m]):.3f} m, tall median {np.median(tall[m]):.3f} m')
np.save('/tmp/f3d/spike_tris.npy', np.flatnonzero(near)[sel])
