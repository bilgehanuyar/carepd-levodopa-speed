"""Stage 05 EXPLORATORY: E-LC walking-only vs full-TUG OFF-ON responsiveness (addendum sha256 4059949c...).
Usage: python -I stage05_walkonly_analysis.py <private_dir> <walkonly_npz> <out_dir> <private_out_dir>
Scorers = Stage 03 S2 models (trained on the 4 labelled cohorts), re-instantiated deterministically (verified identical)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import scorers as S

PRIV, WNPZ, OUT, POUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
# full-TUG inputs (Stage 03)
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True); Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
# walking-only inputs (Stage 05)
wz = np.load(WNPZ, allow_pickle=True); wo = pd.DataFrame({k: wz[k] for k in wz.files if k != 'X'}); Xw_all = wz['X']
wo = wo.set_index('key').reindex(fe.key); Xw = Xw_all[pd.Series(np.arange(len(wz['key'])), index=wz['key']).reindex(fe.key).values]
R = {}
# equivalence check: canonical full-recording speed vs Stage 03 (original pickle)
rel = np.abs(wo.full_speed_median_canonical.values - fe.speed_median.values) / fe.speed_median.values
R['equivalence_canonical_vs_original_speed'] = dict(max_rel_diff=float(np.nanmax(rel)), median_rel_diff=float(np.nanmedian(rel)), pass_1pct=bool(np.nanmax(rel) <= 0.01))
R['segmentation_coverage'] = dict(recordings=int(len(wo)), with_segments=int((wo.n_segments > 0).sum()),
                                  walking_fraction_median=float((wo.walk_frames / wo['T']).median()),
                                  walking_seconds_median=float((wo.walk_frames / 30).median()), n_segments_median=float(wo.n_segments.median()))

T = df.reset_index(drop=True)
spd = S.fit_spd(T); mg = S.fit_magf(X, T.y.values, T.uid.values); pr = S.fit_pair(X, T.y.values, T.uid.values, T.cohort.values)
sd = {'SPD': float(np.std(spd['score'](T))), 'MAGF': float(np.std(mg['score'](X))), 'PAIR': float(np.std(pr['score'](X))), 'speed_median': float(T.speed_median.std())}
ref = pd.read_csv(sys.argv[5]) if len(sys.argv) > 5 else None
ok = wo.n_segments.values > 0
fw = fe.copy();
for c in S.SPEED_COLS: fw[c] = wo[c].values
walk = pd.DataFrame(dict(pid='E-LC/' + fe.subject.astype(str), walk=fe.walk, state=fe.medication, is_pd=~fe.other.astype(str).str.startswith('NON-PD'),
                         full_SPD=spd['score'](fe), full_MAGF=mg['score'](Xe), full_PAIR=pr['score'](Xe), full_speed=fe.speed_median.values,
                         walk_SPD=np.where(ok, spd['score'](fw.fillna(fw.median(numeric_only=True))), np.nan),
                         walk_MAGF=np.where(ok, mg['score'](np.nan_to_num(np.stack([x if x is not None else np.zeros(512) for x in Xw]).astype(np.float32))), np.nan),
                         walk_PAIR=np.where(ok, pr['score'](np.nan_to_num(np.stack([x if x is not None else np.zeros(512) for x in Xw]).astype(np.float32))), np.nan),
                         walk_speed=wo.speed_median.values, n_segments=wo.n_segments.values, walk_seconds=wo.walk_frames.values / 30))
walk.to_csv(f'{POUT}/predictions/walk_predictions_ELC_walkingonly_vs_fullTUG.csv', index=False)
w = walk[walk.is_pd & walk.n_segments.gt(0)]
rows = []
for pid, g in w.groupby('pid'):
    off, on = g[g.state == 'off'], g[g.state == 'on']
    if len(off) == 0 or len(on) == 0: continue
    r = dict(pid=pid, n_off=len(off), n_on=len(on))
    for p in ['full', 'walk']:
        for c in ['SPD', 'MAGF', 'PAIR']: r[f'{p}_{c}'] = (off[f'{p}_{c}'].mean() - on[f'{p}_{c}'].mean()) / sd[c]
        r[f'{p}_SPEEDneg'] = -(off[f'{p}_speed'].mean() - on[f'{p}_speed'].mean()) / sd['speed_median']
    rows.append(r)
P = pd.DataFrame(rows); P.to_csv(f'{POUT}/patient_level/patient_deltas_ELC_walkingonly_vs_full.csv', index=False)
R['QC4_paired_PD_retained'] = dict(n=int(len(P)), required=14, pass_=bool(len(P) >= 14))


def srm(x): x = np.asarray(x, float); return x.mean() / x.std(ddof=1)


def summ(x):
    bs = [srm(x[rng.integers(0, len(x), len(x))]) for _ in range(10000)]; f = rng.choice([-1., 1.], size=(100000, len(x)))
    return dict(n=len(x), mean=float(x.mean()), srm=float(srm(x)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_signflip=float((1 + ((f * x).mean(1) >= x.mean()).sum()) / 100001), share_pos=float((x > 0).mean()))


for p in ['full', 'walk']:
    for c in ['SPD', 'MAGF', 'PAIR', 'SPEEDneg']: R[f'{p}:{c}'] = summ(P[f'{p}_{c}'].values)
# walking-only minus full-TUG SRM, paired bootstrap on identical patients
for c in ['SPD', 'MAGF', 'PAIR', 'SPEEDneg']:
    a, b = P[f'walk_{c}'].values, P[f'full_{c}'].values; bs = []
    for _ in range(10000):
        ix = rng.integers(0, len(a), len(a)); bs.append(srm(a[ix]) - srm(b[ix]))
    R[f'walk_minus_full:{c}'] = dict(diff=float(srm(a) - srm(b)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
# learned minus raw speed (walking-only), paired
for c in ['SPD', 'MAGF', 'PAIR']:
    a, b = P[f'walk_{c}'].values, P['walk_SPEEDneg'].values; bs = []
    for _ in range(10000):
        ix = rng.integers(0, len(a), len(a)); bs.append(srm(a[ix]) - srm(b[ix]))
    R[f'walk_{c}_minus_speed'] = dict(diff=float(srm(a) - srm(b)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                      r=float(np.corrcoef(a, b)[0, 1]))
# speed-adjusted intercept (walking-only; E-LC only)
for c in ['MAGF', 'PAIR', 'SPD']:
    y = P[f'walk_{c}'].values; Xm = np.column_stack([np.ones(len(P)), -P.walk_SPEEDneg.values]); beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    res = y - Xm @ beta; se = np.sqrt(np.linalg.inv(Xm.T @ Xm)[0, 0] * res @ res / (len(y) - 2)); bs = []
    for _ in range(10000):
        ix = rng.integers(0, len(y), len(y))
        try: bs.append(np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0][0])
        except Exception: pass
    R[f'walk_beyond_speed:{c}'] = dict(a=float(beta[0]), b=float(beta[1]), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                       p_ols_one_sided=float(1 - stats.t.cdf(beta[0] / se, len(y) - 2)))
json.dump(R, open(f'{OUT}/walking_only_results.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
