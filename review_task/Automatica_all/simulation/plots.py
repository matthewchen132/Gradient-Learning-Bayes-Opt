import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from sim import CFG, hstar
import sys, os
BAR = sys.argv[1] if len(sys.argv) > 1 else 'rkhs'
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper', 'figures')

# validated categorical slots (light surface): blue, orange, aqua; neutrals for context
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID, OBST = '#0b0b0b', '#52514e', '#e4e3df', '#c9c8c2'
plt.rcParams.update({'text.usetex': False, 'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.5,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42})
res = pickle.load(open('results_%s.pkl' % BAR, 'rb'))
_g1, _g2 = np.linspace(-3.9, 3.9, 391), np.linspace(-2.6, 2.6, 261)
_H = hstar(np.array([[a, b] for b in _g2 for a in _g1]), dict(CFG, barrier='rkhs')).reshape(len(_g2), len(_g1))
get = lambda m: next(r for r in res if r['method'] == m and r['seed'] == 0 and r['M'] == 2 and 'log' in r)

# ---------------- Figure 1: joint space, proposed vs passive ------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.62), sharey=True)
tt = np.linspace(0, 2 * np.pi, 800)
ref = np.stack([np.pi * np.sin(tt), np.pi / 2 * np.sin(4 * tt)], 1)
for ax, m, title in zip(axs, ['proposed', 'passive'], ['(a) Proposed sampling rule', '(b) Passive sampling']):
    r = get(m); L = r['log']
    if BAR == 'rkhs':                                  # unsafe set of the kernel-expansion barrier
        ax.contourf(_g1, _g2, _H, levels=[-1e9, 0.0], colors=[OBST], zorder=1); ax.contour(_g1, _g2, _H, levels=[0.0], colors=[INK2], linewidths=0.5, zorder=1)
    else:
        for (c1, c2, R) in CFG['obstacles']:
            ax.add_patch(Circle((c1, c2), R, facecolor=OBST, edgecolor=INK2, lw=0.5, zorder=1))
    ax.plot(ref[:, 0], ref[:, 1], color=INK2, lw=0.6, ls=(0, (4, 2)), zorder=2)
    ax.scatter(r['X'][:, 0], r['X'][:, 1], s=1.6, color=INK, alpha=0.45, linewidths=0, zorder=3)
    g1, g2, lcb = r['grid']
    ax.contour(g1, g2, lcb, levels=[0.0], colors=[ORANGE], linewidths=1.1, zorder=4)
    ax.plot(L['th'][:, 0], L['th'][:, 1], color=BLUE, lw=1.5, zorder=5, solid_joinstyle='round')
    ax.plot(L['th'][0, 0], L['th'][0, 1], 'o', ms=3.5, color=BLUE, mec='white', mew=0.8, zorder=6)
    ax.set_aspect('equal'); ax.set_xlim(-3.8, 3.8); ax.set_ylim(-2.45, 2.45)
    ax.set_xlabel(r'$\theta_1$ [rad]'); ax.set_title(title, fontsize=8, pad=3)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticks([-2, -1, 0, 1, 2])
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
axs[0].set_ylabel(r'$\theta_2$ [rad]')
handles = [Line2D([], [], color=BLUE, lw=1.5, label='closed-loop trajectory'),
           Line2D([], [], color=ORANGE, lw=1.1, label=r'boundary of the learned safe set $\mathcal{C}_{\mathrm{GP}}$'),
           Line2D([], [], color=INK2, lw=0.6, ls=(0, (4, 2)), label='reference'),
           Line2D([], [], color=INK, marker='o', ms=1.8, lw=0, alpha=0.6, label='query points'),
           Line2D([], [], color=OBST, marker='o', ms=6, lw=0, mec=INK2, mew=0.5, label='unsafe set')]
fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, handlelength=1.8, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.25, wspace=0.05)
if BAR == 'rkhs': fig.savefig(os.path.join(FIGDIR, 'fig_joint_space.pdf'))
fig.savefig('fig_joint_space_%s.png' % BAR, dpi=170)

# ---------------- Figure 2: gradient error bound and speed over time ----------------------------
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.15), sharex=True)
series = [('passive', AQUA, 1.1, (0, (5, 1.5)), 'passive'), ('gibo', ORANGE, 1.1, (0, (1.5, 1.2)), 'gradient only'), ('proposed', BLUE, 1.6, '-', 'proposed')]
orc = get('oracle')['log']
ax = axs[0]
for m, col, lw, ls, lab in series:
    L = get(m)['log']; ax.plot(L['t'], L['eg'], color=col, lw=lw, ls=ls, label=lab)
ax.set_yscale('log'); ax.set_ylabel(r'gradient error bound $e_\nabla$'); ax.set_ylim(0.4, 16)
ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(['0.5', '1', '2', '5', '10']); ax.minorticks_off()
ax = axs[1]
ax.plot(orc['t'], np.linalg.norm(orc['om'], axis=1), color=INK2, lw=0.7, label='known $h$')
for m, col, lw, ls, lab in series:
    L = get(m)['log']; ax.plot(L['t'], np.linalg.norm(L['om'], axis=1), color=col, lw=lw, ls=ls, label=lab)
ax.set_ylabel(r'speed $\|\dot{\boldsymbol{\theta}}\|$ [rad/s]'); ax.set_xlabel('time [s]'); ax.set_ylim(0, 8.2); ax.set_xlim(0, 2 * np.pi)
ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
for ax in axs:
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
h, l = axs[1].get_legend_handles_labels()
order = [3, 2, 1, 0]
fig.legend([h[i] for i in order], [l[i] for i in order], loc='upper center', ncol=4, frameon=False, handlelength=2.2, columnspacing=1.0, bbox_to_anchor=(0.54, 1.005))
fig.subplots_adjust(left=0.135, right=0.985, top=0.925, bottom=0.115, hspace=0.12)
if BAR == 'rkhs': fig.savefig(os.path.join(FIGDIR, 'fig_time_series.pdf'))
fig.savefig('fig_time_series_%s.png' % BAR, dpi=200)
print("figures written")
