import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, '/home/claude/rpp/src')
from rpp.ibr import rover_model as rm
G = np.load('grid.npz'); grid, cnt, spr, lo, CS = G['grid'], G['cnt'], G['spr'], G['lo'], float(G['CS'])
ii = np.argwhere(cnt >= 3); val = grid[tuple(ii.T)] * 1000; cen = (ii + lo + 0.5) * CS * 1000
cons = spr[tuple(ii.T)] * 1000 < 0.5 * np.abs(val)
S = rm.surface_samples(['body', 'arm', 'arm_base', 'suspension', 'wheels', 'antenna'], 0.02) * 1000
cmap = LinearSegmentedColormap.from_list('div', ['#257de0', '#efefef', '#ec4647'])
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.32, wspace=0.22)
o = np.argsort(np.abs(val))
for k, (ax_i, a, b, lab) in enumerate([(gs[0, 0], 0, 1, 'y right (mm)'), (gs[0, 1], 0, 2, 'z down (mm)')]):
    ax = fig.add_subplot(ax_i)
    ax.scatter(S[:, a], S[:, b], s=0.3, c='#c8c8c8', lw=0, rasterized=True)
    sc = ax.scatter(cen[o, a], cen[o, b], c=np.clip(val[o], -30, 30), cmap=cmap, vmin=-30, vmax=30, s=np.where(cons[o], 22, 6),
                    marker='s', edgecolors=np.where(cons[o], '#333333', 'none'), linewidths=0.3)
    ax.set_xlabel('x forward (mm)'); ax.set_ylabel(lab); ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(['Top view (RMECH)', 'Side view (RMECH)'][k], fontsize=11, loc='left')
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
cb = fig.colorbar(sc, ax=fig.axes[:2], orientation='horizontal', fraction=0.04, pad=0.1, aspect=50)
cb.set_label('real surface minus NASA model, along the model normal (mm): median over stations, 3 cm cells seen at 3 or more stations; outlined = the same sign and size at every station')
ST = ['Sol0052', 'Sol0474', 'Sol0960', 'Sol1308', 'Sol1411']
pl = [json.load(open(f'f3_{s}_placement.json')) for s in ST]
ax = fig.add_subplot(gs[1, 0])
sh = [p['shift_mm'] for p in pl]
ax.bar(range(5), sh, color='#257de0', width=0.6)
for i, (v, p) in enumerate(zip(sh, pl)): ax.text(i, v + 0.1, '%.1f mm\n%.2f°' % (v, p['rot_deg']), ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(5)); ax.set_xticklabels(ST); ax.set_ylabel('rover placement error at the deck (mm)')
ax.set_title('Rover placement (label poses) vs VFs and survey', fontsize=11, loc='left')
ax.set_ylim(0, 8); ax.grid(axis='y', color='#e6e6e6'); ax.set_axisbelow(True)
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
def med(f, parts):
    D = json.load(open(f)); a = np.array([x[3:7] for x in D['rows']], float); p = np.array([x[7] for x in D['rows']])
    g = (a[:, 2] > 0.6) & (a[:, 3] > 0.08) & (a[:, 0] < 20) & np.isin(p, parts); return np.median(a[g, 0])
labs = ['Sol0052', 'Sol0474', 'Sol0474\nplacement\ncorrected', 'Sol0960', 'Sol1308', 'Sol1411']
fs = ['ev_0052_asis.json', 'ev_0474_asis.json', 'ev_0474_pl.json', 'ev_0960_asis.json', 'ev_1308_asis.json', 'ev_1411_asis.json']
body = [med(f, ['body', 'arm_base', 'antenna']) for f in fs]; wh = [med(f, ['wheels']) for f in fs]
ax = fig.add_subplot(gs[1, 1]); x = np.arange(6)
ax.bar(x - 0.17, body, 0.32, color='#257de0', label='body, deck and antenna')
ax.bar(x + 0.17, wh, 0.32, color='#f47230', label='wheels')
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9); ax.set_ylabel('median shift (mm)'); ax.set_ylim(0, 6)
ax.set_title('Frame-to-frame shift on the rover (blur)', fontsize=11, loc='left')
ax.legend(frameon=False, loc='upper left', ncol=2); ax.grid(axis='y', color='#e6e6e6'); ax.set_axisbelow(True)
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
fig.suptitle('Rover model study, 28 Nov 2026: five freeze-3 stations, their own Navcam frames triangulated on the rover', fontsize=13, x=0.06, ha='left')
fig.savefig('/mnt/user-data/outputs/rover_model_study_20261128.png', dpi=200, bbox_inches='tight')
print(body, wh)
