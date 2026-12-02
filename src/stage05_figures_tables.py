"""Stage 05 figures and tables. Usage: python -I stage05_figures_tables.py <corrected_json> <patient_deltas_CORRECTED.csv> <walk_predictions_CORRECTED.csv> <archived_ELC_features.parquet> <speed_fixed.csv> <fig_dir>"""
import sys, os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
RJ, PD_CSV, WP, ARCH, SFIX, FIG = sys.argv[1:7]; os.makedirs(FIG, exist_ok=True)
R = json.load(open(RJ)); D = pd.read_csv(PD_CSV)
COL = {'SPEED': '#6b6a64', 'SPD': '#2a78d6', 'MAGF': '#eb6834', 'PAIR': '#1baf7a'}
LAB = {'SPEED': 'Raw walking speed', 'SPD': 'Speed/cadence model (SPD)', 'MAGF': 'MotionAGFormer head (MAGF)', 'PAIR': 'Within-person ranker (PAIR)'}
SETL = {'BMCLab': 'BMCLab, full trial (n=19)', 'ELC_full': 'E-LC, full TUG (n=16)', 'ELC_walk': 'E-LC, walking-only* (n=16)', 'pooled_full': 'Pooled, full (n=35)'}
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'xtick.color': '#444', 'ytick.color': '#444'})

# Fig S5-1: forest plot of SRM by sample and scorer
fig, ax = plt.subplots(figsize=(7.2, 4.5)); y = 0; yt, yl = [], []
for s in ['BMCLab', 'ELC_full', 'ELC_walk', 'pooled_full']:
    for j, c in enumerate(['SPEED', 'SPD', 'MAGF', 'PAIR']):
        r = R['responsiveness'][s][c]; yy = y - j * 0.18
        ax.errorbar(r['srm'], yy, xerr=[[r['srm'] - r['lo']], [r['hi'] - r['srm']]], fmt='o', color=COL[c], ms=5, elinewidth=1.4, capsize=0, label=LAB[c] if s == 'BMCLab' else None)
    yt.append(y - 0.27); yl.append(SETL[s]); y -= 1
ax.axvline(0, color='#999', lw=0.8, ls='--'); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_xlabel('Standardised response mean, OFF vs ON (95% participant-bootstrap CI)')
ax.legend(frameon=False, fontsize=7.5, loc='lower right'); ax.grid(axis='x', color='#eee')
ax.text(-0.35, -0.2, '*EXPLORATORY: algorithmic walking segmentation (no annotated boundaries); defined after full-TUG results were known.', transform=ax.transAxes, fontsize=7, color='#555')
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(f'{FIG}/FigS5_1_SRM_forest.png', dpi=300); fig.savefig(f'{FIG}/FigS5_1_SRM_forest.pdf'); plt.close(fig)

# Fig S5-2: AI minus raw speed (paired SRM difference)
fig, ax = plt.subplots(figsize=(7.2, 3.2)); y = 0; yt, yl = [], []
for s in ['BMCLab', 'ELC_full', 'ELC_walk', 'pooled_full']:
    for j, c in enumerate(['SPD', 'MAGF', 'PAIR']):
        r = R['ai_vs_speed'][s][c]; yy = y - j * 0.22
        ax.errorbar(r['diff'], yy, xerr=[[r['diff'] - r['lo']], [r['hi'] - r['diff']]], fmt='s', color=COL[c], ms=5, elinewidth=1.4, label=LAB[c] if s == 'BMCLab' else None)
    yt.append(y - 0.22); yl.append(SETL[s]); y -= 1
ax.axvline(0, color='#999', lw=0.8, ls='--'); ax.set_yticks(yt); ax.set_yticklabels(yl)
ax.set_xlabel('SRM(model) − SRM(raw speed), same patients (95% paired bootstrap CI)'); ax.legend(frameon=False, fontsize=7.5, loc='lower left'); ax.grid(axis='x', color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/FigS5_2_AI_minus_speed.png', dpi=300); fig.savefig(f'{FIG}/FigS5_2_AI_minus_speed.pdf'); plt.close(fig)

# Fig S5-3: participant delta vs delta speed (corrected speed), full trial and E-LC walking-only
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
for ax, c in zip(axes, ['MAGF', 'PAIR']):
    for (site, var), mk, al in [(('BMCLab', 'full'), 'o', .8), (('E-LC', 'full'), 's', .45), (('E-LC', 'walk'), '^', .8)]:
        q = D[(D.site == site) & (D.variant == var)]
        ax.scatter(-q.SPEED, q[c], s=20, marker=mk, color=COL[c], alpha=al, edgecolor='white', lw=.6, label=f'{site} {"walking-only" if var == "walk" else "full"}')
    ax.axhline(0, color='#bbb', lw=.7); ax.axvline(0, color='#bbb', lw=.7); ax.set_title(LAB[c], fontsize=8.5); ax.grid(color='#f2f2f2')
axes[0].set_ylabel('Δ score, OFF − ON (training-SD units)'); axes[0].legend(frameon=False, fontsize=7)
fig.supxlabel('Δ walking speed, OFF − ON (training-SD units; <0 = slower OFF)', fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/FigS5_3_delta_vs_speed_corrected.png', dpi=300); fig.savefig(f'{FIG}/FigS5_3_delta_vs_speed_corrected.pdf'); plt.close(fig)

# Fig S5-4: speed-axis audit (archived vs fixed-axis speed, E-LC full recordings)
a = pd.read_parquet(ARCH); f = pd.read_csv(SFIX, dtype={'subject': str, 'walk': str}); f = f[f.scope == 'ELC_full']
m = a.assign(subject=a.subject.astype(str)).merge(f, on=['subject', 'walk'], suffixes=('_arch', '_fix'))
fig, ax = plt.subplots(figsize=(3.6, 3.2))
for ax_, col in [(1, '#2a78d6'), (2, '#eb6834')]:
    q = m[m.vert_axis == ax_]; ax.scatter(q.speed_median_fix, q.speed_median_arch, s=16, color=col, alpha=.8, label=f'archived axis chosen = {ax_}')
lim = [0, max(m.speed_median_fix.max(), m.speed_median_arch.max()) * 1.05]; ax.plot(lim, lim, color='#999', lw=.8, ls='--')
ax.set_xlabel('speed_median, vertical axis fixed (m/s)'); ax.set_ylabel('speed_median, archived (m/s)'); ax.legend(frameon=False, fontsize=7); ax.set_title('E-LC: speed-axis audit', fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{FIG}/FigS5_4_speed_axis_audit.png', dpi=300); plt.close(fig)

# Tables
rows = []
for s in ['BMCLab', 'ELC_full', 'ELC_walk', 'pooled_full', 'pooled_walk']:
    for c in ['SPEED', 'SPD', 'MAGF', 'PAIR']:
        r = R['responsiveness'][s][c]; rows.append(dict(sample=s, scorer=c, n=r['n'], mean_delta_SDunits=round(r['mean'], 3), SRM=round(r['srm'], 3), CI_low=round(r['lo'], 3), CI_high=round(r['hi'], 3),
                                                        p_signflip_one_sided=round(r['p_signflip'], 5), share_delta_pos=round(r['share_pos'], 3)))
pd.DataFrame(rows).to_csv(f'{FIG}/TableS5_1_responsiveness_SRM.csv', index=False)
rows = []
for s in ['BMCLab', 'ELC_full', 'ELC_walk', 'pooled_full', 'pooled_walk']:
    for c in ['SPD', 'MAGF', 'PAIR']:
        r = R['ai_vs_speed'][s][c]; bsp = R['beyond_speed'][s][c]
        rows.append(dict(sample=s, scorer=c, SRM_model=round(r['srm_ai'], 3), SRM_raw_speed=round(r['srm_speed'], 3), SRM_diff=round(r['diff'], 3), diff_CI_low=round(r['lo'], 3), diff_CI_high=round(r['hi'], 3),
                         r_delta_model_vs_delta_speed=round(r['r'], 3), sign_agreement=round(r['sign_agree'], 3), n_model_pos_speed_nonpos=r['ai_only_pos'], n_speed_pos_model_nonpos=r['speed_only_pos'],
                         LOO_diff_range=f"[{r['loo_min']:.3f}, {r['loo_max']:.3f}]", speed_adjusted_intercept=round(bsp['a'], 3), intercept_CI_low=round(bsp['lo'], 3), intercept_CI_high=round(bsp['hi'], 3),
                         intercept_p_signflip=round(bsp['p_signflip'], 4), intercept_MDES80=round(bsp['mdes80'], 3), intercept_share_of_mean_delta=round(bsp['share'], 3)))
pd.DataFrame(rows).to_csv(f'{FIG}/TableS5_2_AI_vs_speed_and_speed_adjusted.csv', index=False)
print('ok')
