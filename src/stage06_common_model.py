"""Stage 06 EXPLORATORY common-model robustness check.
ONE model set (S1: trained on 3DGait + PD-GaM + T-SDU-PD only; corrected fixed-axis speed features) is evaluated on BOTH
BMCLab and E-LC (neither contributed to S1 training). Compared with the original design (S1 for BMCLab, S2 = all four labelled
cohorts for E-LC), using identical code, seeds and patients. Primary Stage 03 results are NOT changed by this check.
Usage: python -I stage06_common_model.py <private_dir> <speed_fixed_csv> <walkonly_npz> <out_dir> <private_out_dir>"""
import sys, os, json, pickle, time, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, sklearn, torch
from scipy import stats
import scorers as S

PRIV, SFIX, WNPZ, OUT, POUT = sys.argv[1:6]
for d in (OUT, f'{POUT}/predictions', f'{POUT}/patient_level', f'{POUT}/checkpoints'): os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(20261023); R = {}; t0 = time.time(); SP = S.SPEED_COLS
# ---------------- data (identical loading to Stage 05 corrected analysis)
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
F = pd.read_csv(SFIX, dtype={'subject': str, 'walk': str})
fix = F[F.scope == 'labelled_full'].set_index(['cohort', 'subject', 'walk']).reindex(pd.MultiIndex.from_arrays([df.cohort, df.subject.astype(str), df.walk.astype(str)]))
assert fix.speed_median.notna().all()
for c in SP: df[c] = fix[c].values
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True); Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
for scope, tag in [('ELC_full', 'full'), ('ELC_walkonly', 'walk')]:
    t = F[F.scope == scope].set_index(['subject', 'walk']).reindex(pd.MultiIndex.from_arrays([fe.subject.astype(str), fe.walk.astype(str)]))
    for c in SP: fe[f'{tag}_{c}'] = t[c].values
wz = np.load(WNPZ, allow_pickle=True); Xw = wz['X'][pd.Series(np.arange(len(wz['key'])), index=wz['key']).reindex(fe.key).values].astype(np.float32)
fe['pid'] = 'E-LC/' + fe.subject.astype(str); fe['is_pd'] = ~fe.other.astype(str).str.startswith('NON-PD')
m1 = (df.cohort != 'BMCLab').values
R['training'] = dict(S1_cohorts=sorted(df[m1].cohort.unique()), S1_walks=int(m1.sum()), S1_participants=int(df[m1].uid.nunique()),
                     S2_cohorts=sorted(df.cohort.unique()), S2_walks=int(len(df)), S2_participants=int(df.uid.nunique()),
                     overlap_S1_BMCLab=int(len(set(df[m1].uid) & set(df[~m1].uid))), overlap_S1_ELC=int(len(set(df[m1].uid) & set(fe.pid))))


def train(mask):
    tr = df[mask].reset_index(drop=True); Xt = X[mask]
    spd = S.fit_spd(tr); mg = S.fit_magf(Xt, tr.y.values, tr.uid.values); pr = S.fit_pair(Xt, tr.y.values, tr.uid.values, tr.cohort.values)
    sd = {'SPD': float(np.std(spd['score'](tr))), 'MAGF': float(np.std(mg['score'](Xt))), 'PAIR': float(np.std(pr['score'](Xt))), 'speed': float(tr.speed_median.std())}
    return dict(spd=spd, magf=mg, pair=pr, sd=sd, sel=dict(SPD_C=spd['C'], MAGF_epochs=mg['epochs'], PAIR_C=pr['C'], PAIR_inner={str(k): v for k, v in pr['inner'].items()}))


S1, S2 = train(m1), train(np.ones(len(df), bool))
for tag, Tm in [('S1', S1), ('S2', S2)]:
    pickle.dump(dict(spd_pipeline=Tm['spd']['model'], pair_w=Tm['pair']['w'], sd=Tm['sd'], sel=Tm['sel']), open(f'{POUT}/checkpoints/{tag}_corrected_speed_scorers.pkl', 'wb'))
R['selection'] = dict(S1=S1['sel'], S2=S2['sel']); R['train_sd'] = dict(S1=S1['sd'], S2=S2['sd'])
b = df[~m1].reset_index(drop=True); Xb = X[~m1]


def score(Tm, model, frame, Xv, site, variant, pids, states):
    return pd.DataFrame(dict(model=model, site=site, variant=variant, pid=pids, state=states, SPD=Tm['spd']['score'](frame), MAGF=Tm['magf']['score'](Xv),
                             PAIR=Tm['pair']['score'](Xv), speed=frame.speed_median.values))


W = [score(S1, 'S1', b, Xb, 'BMCLab', 'full', b.uid.values, b.medication.values)]
for tag, Xv in [('full', Xe), ('walk', Xw)]:
    fv = fe.copy()
    for c in SP: fv[c] = fe[f'{tag}_{c}'].values
    fv = fv[fv.is_pd].reset_index(drop=True); Xv = Xv[fe.is_pd.values]
    for name, Tm in [('S1', S1), ('S2', S2)]:
        W.append(score(Tm, name, fv, Xv, 'E-LC', tag, fv.pid.values, fv.medication.values))
Wall = pd.concat(W, ignore_index=True); Wall.to_csv(f'{POUT}/predictions/stage06_walk_predictions_S1_S2.csv', index=False)
SDS = {'S1': S1['sd'], 'S2': S2['sd']}


def deltas(w):
    rows = []
    for (model, site, var, pid), g in w.groupby(['model', 'site', 'variant', 'pid']):
        off, on = g[g.state == 'off'], g[g.state == 'on']
        if len(off) == 0 or len(on) == 0: continue
        sd = SDS[model]; r = dict(model=model, site=site, variant=var, pid=pid, n_off=len(off), n_on=len(on))
        for c in ['SPD', 'MAGF', 'PAIR']: r[c] = (off[c].mean() - on[c].mean()) / sd[c]
        r['SPEED'] = -(off.speed.mean() - on.speed.mean()) / sd['speed']
        rows.append(r)
    return pd.DataFrame(rows)


D = deltas(Wall); D.to_csv(f'{POUT}/patient_level/stage06_patient_deltas_S1_S2.csv', index=False)
q = lambda model, site, var: D[(D.model == model) & (D.site == site) & (D.variant == var)]
SETS = {
    'common_S1:BMCLab': q('S1', 'BMCLab', 'full'), 'common_S1:ELC_full': q('S1', 'E-LC', 'full'),
    'common_S1:pooled_full': pd.concat([q('S1', 'BMCLab', 'full'), q('S1', 'E-LC', 'full')]),
    'common_S1:ELC_walk': q('S1', 'E-LC', 'walk'), 'common_S1:pooled_walk': pd.concat([q('S1', 'BMCLab', 'full'), q('S1', 'E-LC', 'walk')]),
    'original_S1S2:ELC_full': q('S2', 'E-LC', 'full'), 'original_S1S2:pooled_full': pd.concat([q('S1', 'BMCLab', 'full'), q('S2', 'E-LC', 'full')]),
    'original_S1S2:ELC_walk': q('S2', 'E-LC', 'walk'), 'original_S1S2:pooled_walk': pd.concat([q('S1', 'BMCLab', 'full'), q('S2', 'E-LC', 'walk')])}
R['n'] = {k: int(len(v)) for k, v in SETS.items()}


def srm(x): x = np.asarray(x, float); return x.mean() / x.std(ddof=1)


def sidx(site): return np.concatenate([rng.choice(np.where(site == s)[0], (site == s).sum()) for s in np.unique(site)])


def summ(P, c, B=10000):
    x = P[c].values; st = P.site.values; bs = [srm(x[sidx(st)]) for _ in range(B)]; f = rng.choice([-1., 1.], size=(100000, len(x)))
    return dict(n=len(x), mean=float(x.mean()), srm=float(srm(x)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_signflip=float((1 + ((f * x).mean(1) >= x.mean()).sum()) / 100001), share_pos=float((x > 0).mean()))


def paired(P, a, bcol='SPEED', B=10000):
    st = P.site.values; x, y = P[a].values, P[bcol].values; v = []
    for _ in range(B):
        ix = sidx(st); v.append(srm(x[ix]) - srm(y[ix]))
    return dict(diff=float(srm(x) - srm(y)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), r=float(np.corrcoef(x, y)[0, 1]),
                sign_agree=float((np.sign(x) == np.sign(y)).mean()))


def beyond(P, c):
    st = P.site.values; ds = -P.SPEED.values
    Xm = np.column_stack([np.ones(len(P)), ds] + ([np.where(st == 'BMCLab', 1., -1.)] if len(set(st)) == 2 else []))
    y = P[c].values; beta = np.linalg.lstsq(Xm, y, rcond=None)[0]; res = y - Xm @ beta; dof = len(y) - Xm.shape[1]
    se = np.sqrt(np.linalg.inv(Xm.T @ Xm)[0, 0] * res @ res / dof)
    X0 = Xm[:, 1:]; b0 = np.linalg.lstsq(X0, y, rcond=None)[0]; f0 = X0 @ b0; r0 = y - f0
    an = np.linalg.pinv(Xm)[0] @ (f0[None] + rng.choice([-1., 1.], size=(100000, len(y))) * r0[None]).T
    bs = [np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0][0] for ix in (sidx(st) for _ in range(10000))]
    return dict(a=float(beta[0]), b=float(beta[1]), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_signflip=float((1 + (an >= beta[0]).sum()) / 100001), mdes80=float((stats.t.ppf(.95, dof) + stats.t.ppf(.8, dof)) * se), share=float(beta[0] / y.mean()))


R['responsiveness'] = {k: {c: summ(P, c) for c in ['SPEED', 'SPD', 'MAGF', 'PAIR']} for k, P in SETS.items()}
R['ai_minus_speed'] = {k: {c: paired(P, c) for c in ['SPD', 'MAGF', 'PAIR']} for k, P in SETS.items()}
R['speed_adjusted'] = {k: {c: beyond(P, c) for c in ['MAGF', 'PAIR', 'SPD']} for k, P in SETS.items()}
# direct comparison S1 vs S2 on identical E-LC patients
R['ELC_S1_minus_S2'] = {}
for var in ['full', 'walk']:
    a, bb = q('S1', 'E-LC', var).set_index('pid'), q('S2', 'E-LC', var).set_index('pid'); bb = bb.loc[a.index]
    for c in ['SPD', 'MAGF', 'PAIR', 'SPEED']:
        x, y = a[c].values, bb[c].values; v = []
        for _ in range(10000):
            ix = rng.integers(0, len(x), len(x)); v.append(srm(x[ix]) - srm(y[ix]))
        R['ELC_S1_minus_S2'][f'{var}:{c}'] = dict(srm_S1=float(srm(x)), srm_S2=float(srm(y)), diff=float(srm(x) - srm(y)), lo=float(np.percentile(v, 2.5)),
                                                  hi=float(np.percentile(v, 97.5)), r_patient_deltas=float(np.corrcoef(x, y)[0, 1]))
R['env'] = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__, host=platform.platform(), sec=round(time.time() - t0, 1))
json.dump(R, open(f'{OUT}/stage06_common_model_results.json', 'w'), indent=1)
print('done', R['n'], R['env']['sec'])
