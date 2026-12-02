"""Stage 06 manuscript figures and tables (aggregate only).
Usage: python -I stage06_figures_tables.py <stage05_corrected_json> <stage05_patient_deltas_CORRECTED.csv> <stage06_json> <stage06_patient_deltas.csv> <stage05_dir> <fig_dir> <table_dir>"""
import sys, os, json, shutil
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R5J, D5C, R6J, D6C, S5DIR, FIG, TAB = sys.argv[1:8]; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
R5, R6 = json.load(open(R5J)), json.load(open(R6J)); D5 = pd.read_csv(D5C)
COL = {'SPEED': '#6b6a64', 'SPD': '#2a78d6', 'MAGF': '#eb6834', 'PAIR': '#1baf7a'}
LAB = {'SPEED': 'Walking speed (SMPL-derived)', 'SPD': 'Speed/cadence model (SPD)', 'MAGF': 'MotionAGFormer head (MAGF)', 'PAIR': 'Within-person ranker (PAIR)'}
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'xtick.color': '#444', 'ytick.color': '#444'})

# ---------------- Figure 1: design
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(-0.45, 4.6)
def box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.08', fc=fc, ec='#777', lw=0.8)); ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=7.6)
box(0.1, 3.3, 2.2, 1.1, 'PD-GaM (30 / 1,701)\nT-SDU-PD (14 / 381)\n3DGait (43 / 90)\nclinician item 3.10', '#eef3fb')
box(0.1, 1.7, 2.2, 1.1, 'BMCLab (23 / 779)\nclinician item 3.10\n+ medication state', '#eef3fb')
box(3.0, 3.3, 2.5, 1.1, 'Model set S1\ntrained on 3 cohorts\n(87 participants)', '#f4f4f2')
box(3.0, 1.7, 2.5, 1.1, 'Model set S2\ntrained on all 4 cohorts\n(110 participants)', '#f4f4f2')
box(6.4, 3.3, 3.4, 1.1, 'External test 1: BMCLab\n19 participants OFF and ON\n(leave-cohort-out; S1)', '#eaf6f0')
box(6.4, 1.7, 3.4, 1.1, 'External test 2: E-LC (Emory)\n16 PD participants OFF and ON\nTUG; never used in training (S2)', '#eaf6f0')
box(0.1, -0.35, 9.7, 1.6, 'Scorers: walking speed (SMPL-derived) | SPD (speed/cadence LR)\nMAGF (frozen MotionAGFormer-S + focal head) | PAIR (within-person ranker)\n'
    'Endpoint: participant-level OFF−ON change, SRM, speed-adjusted intercept\nExploratory: same S1 model set for both sites; E-LC walking-only segments', '#fbf6ee')
for (x0, y0, x1, y1) in [(2.3, 3.85, 3.0, 3.85), (2.3, 3.6, 3.0, 2.35), (2.3, 2.25, 3.0, 2.25), (5.5, 3.85, 6.4, 3.85), (5.5, 2.25, 6.4, 2.25)]:
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='#666', lw=0.9))
ax.annotate('', xy=(6.4, 2.0), xytext=(5.5, 3.55), arrowprops=dict(arrowstyle='->', color='#bbb', lw=0.8, ls='--'))
ax.text(5.55, 2.85, 'exploratory', fontsize=6.5, color='#999', rotation=-55)
ax.text(0.1, 4.48, 'Labelled training cohorts (participants / walks)', fontsize=7.5, color='#444')
fig.savefig(f'{FIG}/Figure1_study_design.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{FIG}/Figure1_study_design.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------- Figure 2: participant-level deltas (primary design, corrected speed)
P = D5[(D5.site == 'BMCLab') | (D5.variant == 'full')]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True); rng = np.random.default_rng(0)
for ax, site, key in [(axes[0], 'BMCLab', 'BMCLab'), (axes[1], 'E-LC', 'ELC_full')]:
    Q = P[P.site == site]
    for i, c in enumerate(['SPEED', 'SPD', 'MAGF', 'PAIR']):
        y = Q[c].values; x = i + rng.uniform(-.12, .12, len(y))
        ax.scatter(x, y, s=18, color=COL[c], alpha=.75, edgecolor='white', lw=.7, zorder=3); ax.hlines(y.mean(), i - .25, i + .25, color='#222', lw=2, zorder=4)
        r = R5['responsiveness'][key][c]; ax.text(i, 3.15, f"{r['srm']:.2f}\n[{r['lo']:.2f}, {r['hi']:.2f}]", ha='center', fontsize=6.8, color='#333')
    ax.axhline(0, color='#999', lw=.8, ls='--'); ax.set_ylim(-0.9, 3.7); ax.set_xticks(range(4)); ax.set_xticklabels(['Speed', 'SPD', 'MAGF', 'PAIR'])
    ax.set_title(f'{site} (n = {len(Q)})', fontsize=9); ax.grid(axis='y', color='#eee')
axes[0].set_ylabel('OFF − ON change (training-SD units)\n>0 = rated worse OFF / slower OFF')
fig.text(0.5, 0.005, 'Numbers: SRM [95% participant-bootstrap CI]', ha='center', fontsize=7, color='#555')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{FIG}/Figure2_participant_changes.png', dpi=300); fig.savefig(f'{FIG}/Figure2_participant_changes.pdf'); plt.close(fig)

# ---------------- Figure 3: SRM difference vs speed across analyses
rows = [('Primary: BMCLab (S1)', R5['ai_vs_speed']['BMCLab']), ('Primary: E-LC full TUG (S2)', R5['ai_vs_speed']['ELC_full']), ('Primary: pooled (S1/S2)', R5['ai_vs_speed']['pooled_full']),
        ('Exploratory: common S1, E-LC', R6['ai_minus_speed']['common_S1:ELC_full']), ('Exploratory: common S1, pooled', R6['ai_minus_speed']['common_S1:pooled_full']),
        ('Exploratory: walking-only E-LC (S2)', R6['ai_minus_speed']['original_S1S2:ELC_walk']), ('Exploratory: walking-only E-LC (S1)', R6['ai_minus_speed']['common_S1:ELC_walk'])]
fig, ax = plt.subplots(figsize=(7.2, 3.8)); yt = []
for i, (lab, d) in enumerate(rows):
    y0 = -i
    for j, c in enumerate(['SPD', 'MAGF', 'PAIR']):
        v = d[c]; v = dict(diff=v.get('diff'), lo=v['lo'], hi=v['hi']); yy = y0 + (1 - j) * 0.22
        ax.errorbar(v['diff'], yy, xerr=[[v['diff'] - v['lo']], [v['hi'] - v['diff']]], fmt='s', ms=4.5, color=COL[c], elinewidth=1.3, label=LAB[c] if i == 0 else None)
    yt.append(y0)
ax.axvline(0, color='#999', lw=.8, ls='--'); ax.axhline(-2.5, color='#ddd', lw=.8)
ax.set_yticks(yt); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel('SRM(model) − SRM(walking speed), same participants (95% paired bootstrap CI)')
ax.legend(frameon=False, fontsize=7, loc='lower left'); ax.grid(axis='x', color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/Figure3_model_minus_speed.png', dpi=300); fig.savefig(f'{FIG}/Figure3_model_minus_speed.pdf'); plt.close(fig)

# ---------------- Figure 4: change vs speed change (primary design)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, c in zip(axes, ['MAGF', 'PAIR']):
    for site, mk in [('BMCLab', 'o'), ('E-LC', 's')]:
        Q = P[P.site == site]; ax.scatter(-Q.SPEED, Q[c], s=20, marker=mk, color=COL[c], alpha=.8 if site == 'BMCLab' else .45, edgecolor='white', lw=.6, label=site)
    r = R5['ai_vs_speed']['pooled_full'][c]['r']; ax.set_title(f'{LAB[c]}\npooled r with speed change = {-r:.2f}', fontsize=8)
    ax.axhline(0, color='#bbb', lw=.7); ax.axvline(0, color='#bbb', lw=.7); ax.grid(color='#f2f2f2')
axes[0].set_ylabel('Model change, OFF − ON (SD units)'); axes[0].legend(frameon=False, fontsize=7)
fig.supxlabel('Walking-speed change, OFF − ON (training-SD units; <0 = slower OFF)', fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/Figure4_change_vs_speed_change.png', dpi=300); fig.savefig(f'{FIG}/Figure4_change_vs_speed_change.pdf'); plt.close(fig)

# ---------------- Figure 5: speed-adjusted intercepts across analyses
rows = [('Primary pooled (S1/S2)', R5['beyond_speed']['pooled_full']), ('Primary BMCLab (S1)', R5['beyond_speed']['BMCLab']), ('Primary E-LC (S2)', R5['beyond_speed']['ELC_full']),
        ('Expl. common S1 pooled', R6['speed_adjusted']['common_S1:pooled_full']), ('Expl. common S1 E-LC', R6['speed_adjusted']['common_S1:ELC_full']),
        ('Expl. walking-only pooled (S1/S2)', R6['speed_adjusted']['original_S1S2:pooled_walk']), ('Expl. walking-only pooled (S1)', R6['speed_adjusted']['common_S1:pooled_walk'])]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); yt = []
for i, (lab, d) in enumerate(rows):
    for j, c in enumerate(['MAGF', 'PAIR']):
        v = d[c]; yy = -i + (0.5 - j) * 0.3
        ax.errorbar(v['a'], yy, xerr=[[v['a'] - v['lo']], [v['hi'] - v['a']]], fmt='o', ms=4.5, color=COL[c], elinewidth=1.3, label=LAB[c] if i == 0 else None)
    yt.append(-i)
ax.axvline(0, color='#999', lw=.8, ls='--'); ax.set_yticks(yt); ax.set_yticklabels([r[0] for r in rows]); ax.axhline(-2.5, color='#ddd', lw=.8)
ax.set_xlabel('Speed-adjusted change (intercept a, SD units; 95% participant-bootstrap CI)'); ax.legend(frameon=False, fontsize=7, loc='upper right'); ax.grid(axis='x', color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/Figure5_speed_adjusted.png', dpi=300); fig.savefig(f'{FIG}/Figure5_speed_adjusted.pdf'); plt.close(fig)

# supplementary figures copied from Stage 05 (unchanged)
for src, dst in [('02_ELC_WALKING_ONLY/QC_segmentation_8random_state_hidden.png', 'FigureS1_walking_segmentation_QC.png'),
                 ('04_FIGURES_AND_TABLES/FigS5_4_speed_axis_audit.png', 'FigureS2_speed_axis_audit.png')]:
    shutil.copy(f'{S5DIR}/{src}', f'{FIG}/{dst}')

# ---------------- Tables
def fmt(r): return f"{r['srm']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
T2 = []
for lab, key, src in [('BMCLab (S1)', 'BMCLab', R5), ('E-LC full TUG (S2)', 'ELC_full', R5), ('Pooled (S1/S2)', 'pooled_full', R5)]:
    T2.append(dict(Sample=lab, n=src['responsiveness'][key]['MAGF']['n'], **{c: fmt(src['responsiveness'][key][c]) for c in ['SPEED', 'SPD', 'MAGF', 'PAIR']}))
for lab, key in [('E-LC full TUG (common S1)', 'common_S1:ELC_full'), ('Pooled (common S1)', 'common_S1:pooled_full'), ('E-LC walking-only (S2)', 'original_S1S2:ELC_walk'), ('E-LC walking-only (common S1)', 'common_S1:ELC_walk')]:
    T2.append(dict(Sample='[Exploratory] ' + lab, n=R6['responsiveness'][key]['MAGF']['n'], **{c: fmt(R6['responsiveness'][key][c]) for c in ['SPEED', 'SPD', 'MAGF', 'PAIR']}))
pd.DataFrame(T2).rename(columns={'SPEED': 'Walking speed', 'SPD': 'SPD', 'MAGF': 'MAGF', 'PAIR': 'PAIR'}).to_csv(f'{TAB}/Table2_SRM.csv', index=False)
T3 = []
def fd(v): return f"{v['diff']:+.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
def fa(v): return f"{v['a']:+.3f} [{v['lo']:.3f}, {v['hi']:.3f}]; p={v['p_signflip']:.3f}"
for lab, key, src, kd, ka in [('BMCLab (S1)', 'BMCLab', R5, 'ai_vs_speed', 'beyond_speed'), ('E-LC full (S2)', 'ELC_full', R5, 'ai_vs_speed', 'beyond_speed'), ('Pooled (S1/S2)', 'pooled_full', R5, 'ai_vs_speed', 'beyond_speed'),
                              ('[Exploratory] E-LC full (common S1)', 'common_S1:ELC_full', R6, 'ai_minus_speed', 'speed_adjusted'), ('[Exploratory] Pooled (common S1)', 'common_S1:pooled_full', R6, 'ai_minus_speed', 'speed_adjusted'),
                              ('[Exploratory] E-LC walking-only (S2)', 'original_S1S2:ELC_walk', R6, 'ai_minus_speed', 'speed_adjusted'), ('[Exploratory] Pooled walking-only (common S1)', 'common_S1:pooled_walk', R6, 'ai_minus_speed', 'speed_adjusted')]:
    T3.append(dict(Sample=lab, **{f'dSRM {c}': fd(src[kd][key][c]) for c in ['SPD', 'MAGF', 'PAIR']}, **{f'speed-adjusted {c}': fa(src[ka][key][c]) for c in ['MAGF', 'PAIR']}))
pd.DataFrame(T3).to_csv(f'{TAB}/Table3_model_vs_speed_and_speed_adjusted.csv', index=False)
T4 = [dict(Analysis=k, **{kk: round(vv, 3) for kk, vv in v.items()}) for k, v in R6['ELC_S1_minus_S2'].items()]
pd.DataFrame(T4).to_csv(f'{TAB}/TableS3_ELC_S1_vs_S2.csv', index=False)
print('ok')
