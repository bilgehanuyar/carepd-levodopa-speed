"""Stage 05 - CORRECTED re-analysis after the speed-axis audit finding.
The archived features.py picks the vertical axis as the smallest-range translation axis. Against the true vertical axis this is wrong
for part of the walks (e.g. ~half of the E-LC recordings), so the archived speed features are unreliable. Here every speed feature is
recomputed from the canonical pickles with the vertical axis FIXED to y (features_fixed.py; single-token change). MAGF/PAIR inputs
are unaffected. Everything else is identical to Stage 03 (frozen protocol) and Stage 05 walking-only addendum.
Usage: python -I stage05_corrected.py <private_dir> <speed_fixed_csv> <walkonly_npz> <out_dir> <private_out_dir>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import scorers as S

PRIV, SFIX, WNPZ, OUT, POUT = sys.argv[1:6]
for d in (OUT, f'{POUT}/predictions', f'{POUT}/patient_level'): os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(20261022); R = {}
SP = S.SPEED_COLS
# ---------------- data
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
F = pd.read_csv(SFIX, dtype={'subject': str, 'walk': str})
fl = F[F.scope == 'labelled_full'].set_index(['cohort', 'subject', 'walk'])
fix = fl.reindex(pd.MultiIndex.from_arrays([df.cohort, df.subject.astype(str), df.walk.astype(str)]))
assert fix.speed_median.notna().all(), 'missing fixed speed for labelled walks'
# discrepancy archived vs fixed
disc = {}
for c in df.cohort.unique():
    m = (df.cohort == c).values; a, f = df.speed_median.values[m], fix.speed_median.values[m]; rel = np.abs(a - f) / f
    disc[c] = dict(n=int(m.sum()), median_rel_diff=float(np.median(rel)), share_rel_diff_gt10pct=float((rel > .10).mean()),
                   spearman_archived_vs_fixed=float(stats.spearmanr(a, f).correlation), archived_axis_counts={str(k): int(v) for k, v in df.vert_axis[m].value_counts().items()})
dfa = df.copy()                       # archived (Stage 03) version kept for comparison
for c in SP: df[c] = fix[c].values   # corrected version
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True); Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
for scope, tag in [('ELC_full', 'full'), ('ELC_walkonly', 'walk')]:
    t = F[F.scope == scope].set_index(['subject', 'walk']).reindex(pd.MultiIndex.from_arrays([fe.subject.astype(str), fe.walk.astype(str)]))
    for c in SP: fe[f'{tag}_{c}'] = t[c].values
rel = np.abs(fe.speed_median - fe.full_speed_median) / fe.full_speed_median
disc['E-LC_full'] = dict(n=int(len(fe)), median_rel_diff=float(np.median(rel)), share_rel_diff_gt10pct=float((rel > .10).mean()),
                         spearman_archived_vs_fixed=float(stats.spearmanr(fe.speed_median, fe.full_speed_median).correlation),
                         archived_axis_counts={str(k): int(v) for k, v in fe.vert_axis.value_counts().items()})
R['speed_audit_archived_vs_fixed'] = disc
wz = np.load(WNPZ, allow_pickle=True); Xw = wz['X'][pd.Series(np.arange(len(wz['key'])), index=wz['key']).reindex(fe.key).values].astype(np.float32)
fe['pid'] = 'E-LC/' + fe.subject.astype(str); fe['is_pd'] = ~fe.other.astype(str).str.startswith('NON-PD')
m1 = (df.cohort != 'BMCLab').values


# ---------------- scorers (MAGF/PAIR identical to Stage 03; SPD retrained on corrected speed)
def train(mask, frame):
    tr = frame[mask].reset_index(drop=True); Xt = X[mask]
    spd = S.fit_spd(tr); mg = S.fit_magf(Xt, tr.y.values, tr.uid.values); pr = S.fit_pair(Xt, tr.y.values, tr.uid.values, tr.cohort.values)
    sd = {'SPD': float(np.std(spd['score'](tr))), 'MAGF': float(np.std(mg['score'](Xt))), 'PAIR': float(np.std(pr['score'](Xt))), 'speed': float(tr.speed_median.std())}
    return dict(spd=spd, magf=mg, pair=pr, sd=sd, tr=tr)


T1, T2 = train(m1, df), train(np.ones(len(df), bool), df)
b = df[~m1].reset_index(drop=True); Xb = X[~m1]
W = []
W.append(pd.DataFrame(dict(site='BMCLab', variant='full', pid=b.uid, walk=b.walk, state=b.medication, SPD=T1['spd']['score'](b), MAGF=T1['magf']['score'](Xb),
                           PAIR=T1['pair']['score'](Xb), speed=b.speed_median.values, y=b.y.values)))
for tag, Xv in [('full', Xe), ('walk', Xw)]:
    fv = fe.copy()
    for c in SP: fv[c] = fe[f'{tag}_{c}'].values
    W.append(pd.DataFrame(dict(site='E-LC', variant=tag, pid=fe.pid, walk=fe.walk, state=fe.medication, SPD=T2['spd']['score'](fv), MAGF=T2['magf']['score'](Xv),
                               PAIR=T2['pair']['score'](Xv), speed=fv.speed_median.values, is_pd=fe.is_pd.values)))
Wall = pd.concat(W, ignore_index=True); Wall.to_csv(f'{POUT}/predictions/walk_predictions_CORRECTED_speed.csv', index=False)
sds = {'BMCLab': T1['sd'], 'E-LC': T2['sd']}


def deltas(w):
    rows = []
    for (site, var, pid), g in w.groupby(['site', 'variant', 'pid']):
        off, on = g[g.state == 'off'], g[g.state == 'on']
        if len(off) == 0 or len(on) == 0: continue
        r = dict(site=site, variant=var, pid=pid, n_off=len(off), n_on=len(on), dspeed_mps=off.speed.mean() - on.speed.mean())
        for c in ['SPD', 'MAGF', 'PAIR']: r[c] = (off[c].mean() - on[c].mean()) / sds[site][c]
        r['SPEED'] = -(off.speed.mean() - on.speed.mean()) / sds[site]['speed']        # >0 = slower OFF
        rows.append(r)
    return pd.DataFrame(rows)


Wpd = Wall[(Wall.site == 'BMCLab') | Wall.is_pd.fillna(False).astype(bool)]
D = deltas(Wpd)
cl = b.groupby(['uid', 'medication']).y.first().unstack(); cl['d310'] = cl['off'] - cl['on']
D = D.merge(cl[['d310']], left_on='pid', right_index=True, how='left'); D.to_csv(f'{POUT}/patient_level/patient_deltas_CORRECTED.csv', index=False)
SETS = {'pooled_full': D[(D.site == 'BMCLab') | (D.variant == 'full')], 'BMCLab': D[D.site == 'BMCLab'], 'ELC_full': D[(D.site == 'E-LC') & (D.variant == 'full')],
        'ELC_walk': D[(D.site == 'E-LC') & (D.variant == 'walk')], 'pooled_walk': D[(D.site == 'BMCLab') | (D.variant == 'walk')]}


def srm(x): x = np.asarray(x, float); return x.mean() / x.std(ddof=1)


def sidx(site): return np.concatenate([rng.choice(np.where(site == s)[0], (site == s).sum()) for s in np.unique(site)])


def summ(P, c, B=10000):
    x = P[c].values; site = P.site.values; bs = [srm(x[sidx(site)]) for _ in range(B)]; f = rng.choice([-1., 1.], size=(100000, len(x)))
    return dict(n=len(x), mean=float(x.mean()), srm=float(srm(x)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_signflip=float((1 + ((f * x).mean(1) >= x.mean()).sum()) / 100001), share_pos=float((x > 0).mean()))


R['responsiveness'] = {k: {c: summ(P, c) for c in ['SPD', 'MAGF', 'PAIR', 'SPEED']} for k, P in SETS.items()}


def beyond(P, c):
    site = P.site.values; ds = -P.SPEED.values
    Xm = np.column_stack([np.ones(len(P)), ds] + ([np.where(site == 'BMCLab', 1., -1.)] if len(set(site)) == 2 else []))
    y = P[c].values; beta = np.linalg.lstsq(Xm, y, rcond=None)[0]; res = y - Xm @ beta; dof = len(y) - Xm.shape[1]
    se = np.sqrt(np.linalg.inv(Xm.T @ Xm)[0, 0] * res @ res / dof)
    X0 = Xm[:, 1:]; b0 = np.linalg.lstsq(X0, y, rcond=None)[0]; f0 = X0 @ b0; r0 = y - f0
    an = np.linalg.pinv(Xm)[0] @ (f0[None] + rng.choice([-1., 1.], size=(100000, len(y))) * r0[None]).T
    bs = [np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0][0] for ix in (sidx(site) for _ in range(10000))]
    return dict(a=float(beta[0]), b=float(beta[1]), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_signflip=float((1 + (an >= beta[0]).sum()) / 100001), p_ols=float(1 - stats.t.cdf(beta[0] / se, dof)),
                mdes80=float((stats.t.ppf(.95, dof) + stats.t.ppf(.8, dof)) * se), mean_delta=float(y.mean()), share=float(beta[0] / y.mean()))


R['beyond_speed'] = {k: {c: beyond(P, c) for c in ['MAGF', 'PAIR', 'SPD']} for k, P in SETS.items()}
ps = [R['responsiveness']['pooled_full']['MAGF']['p_signflip'], R['beyond_speed']['pooled_full']['MAGF']['p_signflip'], R['beyond_speed']['pooled_full']['PAIR']['p_signflip']]
o = np.argsort(ps); hol = np.empty(3); run = 0
for k, i in enumerate(o): run = max(run, (3 - k) * ps[i]); hol[i] = min(1, run)
R['protocol_H1_H2_H3_corrected_speed'] = dict(raw=ps, holm=hol.tolist())


def paired(P, a, bcol='SPEED', B=10000):
    site = P.site.values; x, y = P[a].values, P[bcol].values; v = []
    for _ in range(B):
        ix = sidx(site); v.append(srm(x[ix]) - srm(y[ix]))
    loo = [srm(np.delete(x, i)) - srm(np.delete(y, i)) for i in range(len(x))]
    return dict(srm_ai=float(srm(x)), srm_speed=float(srm(y)), diff=float(srm(x) - srm(y)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                r=float(np.corrcoef(x, y)[0, 1]), sign_agree=float((np.sign(x) == np.sign(y)).mean()), ai_only_pos=int(((x > 0) & (y <= 0)).sum()),
                speed_only_pos=int(((y > 0) & (x <= 0)).sum()), loo_min=float(min(loo)), loo_max=float(max(loo)))


R['ai_vs_speed'] = {k: {c: paired(P, c) for c in ['SPD', 'MAGF', 'PAIR']} for k, P in SETS.items()}
# walking-only minus full-TUG (E-LC, identical patients)
A = SETS['ELC_walk'].set_index('pid'); Bf = SETS['ELC_full'].set_index('pid').loc[A.index]
R['ELC_walk_minus_full'] = {}
for c in ['SPD', 'MAGF', 'PAIR', 'SPEED']:
    a, bb = A[c].values, Bf[c].values; v = []
    for _ in range(10000):
        ix = rng.integers(0, len(a), len(a)); v.append(srm(a[ix]) - srm(bb[ix]))
    R['ELC_walk_minus_full'][c] = dict(diff=float(srm(a) - srm(bb)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
pb = SETS['BMCLab']
R['bmclab_clinician'] = {c: float(stats.spearmanr(pb[c], pb.d310).correlation) for c in ['SPD', 'MAGF', 'PAIR', 'SPEED']}
R['speed_change_mps'] = {k: dict(median=float(P.dspeed_mps.median()), q25=float(P.dspeed_mps.quantile(.25)), q75=float(P.dspeed_mps.quantile(.75))) for k, P in SETS.items() if k in ('BMCLab', 'ELC_full', 'ELC_walk')}


# ---------------- training-only residualisation on corrected speed features (EXPLORATORY)
def resid(trf, Xtr):
    from sklearn.linear_model import LinearRegression
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy='median').fit(trf[SP]); lr = LinearRegression().fit(imp.transform(trf[SP]), Xtr)
    return (lambda fr, Xx: (Xx - lr.predict(imp.transform(fr[SP]))).astype(np.float32)), float(lr.score(imp.transform(trf[SP]), Xtr))


RES = []
for site, mask, tests in [('BMCLab', m1, [('full', b, Xb, b.uid.values, None)]),
                          ('E-LC', np.ones(len(df), bool), [(tag, fe.assign(**{c: fe[f'{tag}_{c}'] for c in SP}), Xv, fe.pid.values, fe.is_pd.values) for tag, Xv in [('full', Xe), ('walk', Xw)]])]:
    tr = df[mask].reset_index(drop=True); f, r2 = resid(tr, X[mask]); Xr = f(tr, X[mask])
    mg = S.fit_magf(Xr, tr.y.values, tr.uid.values); pr = S.fit_pair(Xr, tr.y.values, tr.uid.values, tr.cohort.values)
    s1, s2 = float(np.std(mg['score'](Xr))), float(np.std(pr['score'](Xr)))
    R.setdefault('residualised_info', {})[site] = dict(train_R2=r2, PAIR_C=pr['C'])
    for tag, frame, Xv, pids, keep in tests:
        Xt = f(frame, Xv); w = pd.DataFrame(dict(pid=pids, state=frame.medication.values, MAGFres=mg['score'](Xt) / s1, PAIRres=pr['score'](Xt) / s2))
        if keep is not None: w = w[keep]
        g = w.groupby(['pid', 'state'])[['MAGFres', 'PAIRres']].mean().unstack()
        d = pd.DataFrame({c: g[(c, 'off')] - g[(c, 'on')] for c in ['MAGFres', 'PAIRres']}).dropna().reset_index(); d['site'] = site; d['variant'] = tag; RES.append(d)
RS = pd.concat(RES, ignore_index=True).merge(D[['pid', 'variant', 'SPEED']], on=['pid', 'variant'])
RS.to_csv(f'{POUT}/patient_level/patient_deltas_residualised_CORRECTED.csv', index=False)
for k, sel in [('pooled_full', (RS.site == 'BMCLab') | (RS.variant == 'full')), ('ELC_walk', (RS.site == 'E-LC') & (RS.variant == 'walk'))]:
    P = RS[sel]
    R.setdefault('residualised', {})[k] = {c: dict(**summ(P, c), corr_with_speed_change=float(np.corrcoef(P[c], P.SPEED)[0, 1]), **{f'beyond_{kk}': v for kk, v in beyond(P, c).items() if kk in ('a', 'lo', 'hi', 'p_signflip')})
                                           for c in ['MAGFres', 'PAIRres']}

# ---------------- LOCO within-participant label concordance, corrected raw speed (EXPLORATORY; replaces Stage 03 Fig 3 speed bars)
R['LOCO_Cw'] = {}
for c in ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD']:
    tr = (df.cohort != c).values; t = df[~tr].reset_index(drop=True)
    sc = dict(speed=-t.speed_median.values, SPD=S.fit_spd(df[tr])['score'](t), MAGF=S.fit_magf(X[tr], df.y.values[tr], df.uid.values[tr])['score'](X[~tr]),
              PAIR=S.fit_pair(X[tr], df.y.values[tr], df.uid.values[tr], df.cohort.values[tr])['score'](X[~tr]), speed_ARCHIVED=-dfa[~tr].speed_median.values)
    out = {}
    for k2, s in sc.items():
        us = t.uid.unique(); bs = []
        for _ in range(500):
            pick = rng.choice(us, len(us)); m = np.concatenate([np.where(t.uid.values == u)[0] for u in pick])
            g = np.concatenate([[f'{i}_{u}'] * int((t.uid.values == u).sum()) for i, u in enumerate(pick)]); bs.append(S.within_concordance(np.asarray(s)[m], t.y.values[m], g))
        out[k2] = dict(Cw=float(S.within_concordance(np.asarray(s), t.y.values, t.uid.values)), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)))
    R['LOCO_Cw'][c] = out
json.dump(R, open(f'{OUT}/stage05_corrected_results.json', 'w'), indent=1)
print('done')
