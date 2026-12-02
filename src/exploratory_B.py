"""EXPLORATORY analyses after the frozen confirmatory run (no confirmatory claims).
Inputs: <private_dir> <confirmatory_out_dir> <out_dir>. Uses walk_scores_*_PRIVATE.csv and deltas_PRIVATE.csv from run_B.py,
plus a re-training of per-seed MAGF heads and LOCO within-participant concordance on the labelled cohorts."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import scorers as S, endpoints as E

PRIV, CONF, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); res = {}
D = pd.read_csv(f'{CONF}/deltas_PRIVATE.csv'); w1 = pd.read_csv(f'{CONF}/walk_scores_BMCLab_PRIVATE.csv'); w2 = pd.read_csv(f'{CONF}/walk_scores_ELC_PRIVATE.csv')
sd = json.load(open(f'{CONF}/results_B.json'))['train_sd']
rng = np.random.default_rng(0)

# (a) SRM difference PAIR - MAGF and SPD - MAGF (participant bootstrap, site-stratified)
def srm(x): return x.mean() / x.std(ddof=1)
def boot_diff(Dx, a, b, B=5000):
    st = Dx.site.values; bs = []
    for _ in range(B):
        ix = np.concatenate([rng.choice(np.where(st == s)[0], (st == s).sum()) for s in np.unique(st)])
        bs.append(srm(Dx['d_' + a].values[ix]) - srm(Dx['d_' + b].values[ix]))
    return dict(diff=float(srm(Dx['d_' + a].values) - srm(Dx['d_' + b].values)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
res['srm_diff'] = {f'{site}:{a}-{b}': boot_diff(D if site == 'pooled' else D[D.site == site], a, b)
                   for site in ['pooled', 'BMCLab', 'E-LC'] for a, b in [('PAIR', 'MAGF'), ('SPD', 'MAGF'), ('PAIR', 'SPD')]}

# (d) share of participant-level delta variance explained by delta speed, per scorer and site
res['speed_R2'] = {}
for site in ['pooled', 'BMCLab', 'E-LC']:
    Dx = D if site == 'pooled' else D[D.site == site]
    for c in ['SPD', 'MAGF', 'PAIR']:
        r = np.corrcoef(Dx['d_' + c], Dx.d_speed_median)[0, 1]; res['speed_R2'][f'{site}:{c}'] = dict(r=float(r), R2=float(r * r))

# (c) responsiveness ratio: mean delta / pooled within-(participant,state) SD of walk scores (same units)
res['resp_ratio'] = {}
for site, w, key in [('BMCLab', w1, 'S1'), ('E-LC', w2[~w2.other.astype(str).str.startswith('NON-PD')], 'S2')]:
    w = w[w.groupby('pid').state.transform('nunique') == 2]
    for c in ['SPD', 'MAGF', 'PAIR', 'speed_median']:
        g = w.groupby(['pid', 'state'])[c]; within = np.sqrt((g.var(ddof=1) * (g.count() - 1)).sum() / (g.count() - 1).sum())
        d = (w[w.state == 'off'].groupby('pid')[c].mean() - w[w.state == 'on'].groupby('pid')[c].mean())
        res['resp_ratio'][f'{site}:{c}'] = dict(mean_delta_over_within_sd=float(d.mean() / within), within_sd=float(within))

# (f) E-LC standard-TUG-only
ws = w2[w2.walk.str.contains('TUG-standard') & ~w2.other.astype(str).str.startswith('NON-PD')]
ds = E.participant_deltas(ws, ['SPD', 'MAGF', 'PAIR', 'speed_median'], sd['S2'])
res['ELC_standardTUG_only'] = {c: dict(n=len(ds), srm=float(srm(ds['d_' + c])), p=E.signflip_p(ds['d_' + c].values, ds.site.values)) for c in ['SPD', 'MAGF', 'PAIR', 'speed_median']}

# (e) MAGF per-seed sensitivity and (b) LOCO within-participant label concordance on labelled cohorts
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[('E-LC/' + fe.subject.astype(str) + '/' + fe.walk).isin(ke.index)].reset_index(drop=True)
Xe = ze['X'][ke.reindex('E-LC/' + fe.subject.astype(str) + '/' + fe.walk).values.astype(int)].astype(np.float32)
pdm = ~fe.other.astype(str).str.startswith('NON-PD').values
res['MAGF_per_seed'] = {}
m1 = (df.cohort != 'BMCLab').values; b = df[~m1].reset_index(drop=True)
for seed in range(5):
    h1 = S.fit_magf(X[m1], df.y.values[m1], df.uid.values[m1], seeds=(seed,)); h2 = S.fit_magf(X, df.y.values, df.uid.values, seeds=(seed,))
    wa = pd.DataFrame(dict(site='BMCLab', pid=b.uid, state=b.medication, MAGF=h1['score'](X[~m1])))
    wb = pd.DataFrame(dict(site='E-LC', pid='E-LC/' + fe.subject.astype(str), state=fe.medication, MAGF=h2['score'](Xe)))[pdm]
    sdd = {'MAGF': float(np.std(h1['score'](X[m1])))}; da = E.participant_deltas(wa, ['MAGF'], sdd)
    sdd2 = {'MAGF': float(np.std(h2['score'](X)))}; db = E.participant_deltas(wb, ['MAGF'], sdd2)
    res['MAGF_per_seed'][seed] = dict(BMCLab_srm=float(srm(da.d_MAGF)), ELC_srm=float(srm(db.d_MAGF)), pooled_srm=float(srm(pd.concat([da, db]).d_MAGF)))
res['LOCO_within_label_concordance'] = {}
for c in ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD']:
    tr = (df.cohort != c).values; te = ~tr; t = df[te].reset_index(drop=True)
    sc = dict(SPD=S.fit_spd(df[tr])['score'](t), MAGF=S.fit_magf(X[tr], df.y.values[tr], df.uid.values[tr])['score'](X[te]),
              PAIR=S.fit_pair(X[tr], df.y.values[tr], df.uid.values[tr], df.cohort.values[tr])['score'](X[te]), speed=-t.speed_median.values)
    out = {}
    for k, s in sc.items():
        cw = S.within_concordance(np.asarray(s), t.y.values, t.uid.values); us = t.uid.unique(); bs = []
        for _ in range(500):
            pick = rng.choice(us, len(us)); m = np.concatenate([np.where(t.uid.values == u)[0] for u in pick])
            g = np.concatenate([[f'{i}_{u}'] * (t.uid.values == u).sum() for i, u in enumerate(pick)])
            bs.append(S.within_concordance(np.asarray(s)[m], t.y.values[m], g))
        out[k] = dict(Cw=float(cw), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)))
    res['LOCO_within_label_concordance'][c] = out
json.dump(res, open(f'{OUT}/exploratory_B.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)[:6000])
