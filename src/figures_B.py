"""Figures for Protocol B. Usage: python -I figures_B.py <confirmatory_out> <exploratory_out> <fig_dir>"""
import sys, json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
CONF, EXPL, FIG = sys.argv[1:4]; os.makedirs(FIG, exist_ok=True)
D = pd.read_csv(f'{CONF}/deltas_PRIVATE.csv'); R = json.load(open(f'{CONF}/results_B.json')); X = json.load(open(f'{EXPL}/exploratory_B.json'))
COL = {'SPD': '#2a78d6', 'MAGF': '#eb6834', 'PAIR': '#1baf7a', 'speed': '#6b6a64'}
NAME = {'SPD': 'Speed model\n(SPD)', 'MAGF': 'MotionAGFormer\nhead (MAGF)', 'PAIR': 'Within-person\nranker (PAIR)'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444'})

# Fig 1: participant-level OFF-ON deltas by site and scorer, with SRM and 95% CI
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
rng = np.random.default_rng(0)
for ax, (site, key) in zip(axes, [('BMCLab', 'BMCLab'), ('E-LC', 'ELC')]):
    Dx = D[D.site == site]
    for i, c in enumerate(['SPD', 'MAGF', 'PAIR']):
        y = Dx['d_' + c].values; x = i + rng.uniform(-0.12, 0.12, len(y))
        ax.scatter(x, y, s=22, color=COL[c], alpha=0.75, edgecolor='white', linewidth=0.8, zorder=3)
        ax.hlines(y.mean(), i - 0.25, i + 0.25, color='#222', lw=2, zorder=4)
        s = R[key][c]; ax.text(i, 3.05, f"SRM {s['srm']:.2f}\n[{s['srm_lo']:.2f}, {s['srm_hi']:.2f}]", ha='center', va='bottom', fontsize=7.5, color='#333')
    ax.axhline(0, color='#999', lw=0.8, ls='--', zorder=1); ax.set_ylim(-0.9, 3.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAME[c] for c in ['SPD', 'MAGF', 'PAIR']], fontsize=7.5)
    ax.set_title(f"{site} (n = {len(Dx)}{', unseen in training' if site == 'E-LC' else ', leave-cohort-out'})", fontsize=9)
    ax.grid(axis='y', color='#eee', lw=0.6)
axes[0].set_ylabel('OFF − ON score difference\n(training-SD units; >0 = worse OFF)')
fig.tight_layout(); fig.savefig(f'{FIG}/Fig1_levodopa_responsiveness.png', dpi=300); fig.savefig(f'{FIG}/Fig1_levodopa_responsiveness.pdf'); plt.close(fig)

# Fig 2: delta score vs delta speed (participant level)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True)
for ax, c in zip(axes, ['SPD', 'MAGF', 'PAIR']):
    for site, mk in [('BMCLab', 'o'), ('E-LC', 's')]:
        Dx = D[D.site == site]
        ax.scatter(Dx.d_speed_median, Dx['d_' + c], s=20, marker=mk, color=COL[c], alpha=0.75 if site == 'BMCLab' else 0.45, edgecolor='white', linewidth=0.8, label=site)
    r = X['speed_R2'][f'pooled:{c}']['r']; ax.set_title(f"{NAME[c].replace(chr(10), ' ')}\npooled r = {r:.2f}", fontsize=8)
    ax.axhline(0, color='#bbb', lw=0.7); ax.axvline(0, color='#bbb', lw=0.7); ax.grid(color='#f0f0f0', lw=0.5)
axes[0].set_ylabel('Δ score (OFF − ON)'); fig.supxlabel('Δ walking speed (OFF − ON, training-SD units; <0 = slower OFF)', fontsize=8.5)
axes[0].legend(frameon=False, fontsize=7, loc='upper right')
fig.tight_layout(); fig.savefig(f'{FIG}/Fig2_delta_vs_speed.png', dpi=300); fig.savefig(f'{FIG}/Fig2_delta_vs_speed.pdf'); plt.close(fig)

# Fig 3: LOCO within-participant label concordance by held-out cohort (incl. raw speed)
L = X['LOCO_within_label_concordance']; cohorts = ['PD-GaM', 'T-SDU-PD', 'BMCLab', '3DGait']; keys = ['speed', 'SPD', 'MAGF', 'PAIR']
fig, ax = plt.subplots(figsize=(7.2, 2.8)); wdt = 0.19
for j, k in enumerate(keys):
    v = [L[c][k]['Cw'] for c in cohorts]; lo = [L[c][k]['Cw'] - L[c][k]['lo'] for c in cohorts]; hi = [L[c][k]['hi'] - L[c][k]['Cw'] for c in cohorts]
    xs = np.arange(4) + (j - 1.5) * (wdt + 0.02)
    ax.bar(xs, v, wdt, color=COL[k], label={'speed': 'Raw walking speed (no training)', 'SPD': 'SPD', 'MAGF': 'MAGF', 'PAIR': 'PAIR'}[k], zorder=3)
    ax.errorbar(xs, v, yerr=[lo, hi], fmt='none', ecolor='#333', elinewidth=0.8, capsize=2, zorder=4)
ax.axhline(0.5, color='#999', ls='--', lw=0.8); ax.set_ylim(0.3, 1.02)
ax.set_xticks(range(4)); ax.set_xticklabels([f'{c}\n(held out)' for c in cohorts]); ax.set_ylabel('Within-participant\nlabel concordance')
ax.legend(frameon=False, fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0)); ax.grid(axis='y', color='#eee', lw=0.6)
fig.tight_layout(); fig.savefig(f'{FIG}/Fig3_LOCO_within_concordance.png', dpi=300); fig.savefig(f'{FIG}/Fig3_LOCO_within_concordance.pdf'); plt.close(fig)
print('ok')
