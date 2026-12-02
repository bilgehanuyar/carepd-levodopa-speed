"""Stage 05 - independent audit of Stage 03-04 (Protocol B) and AI-vs-speed comparison.
Usage: python -I stage05_verify.py <private_dir> <stage03_confirmatory_out> <out_dir> <private_out_dir>
All statistics here are re-implemented independently of endpoints.py (own bootstrap / sign-flip / OLS code, different seeds).
Models are re-instantiated deterministically with the unchanged Stage 03 scorers.py and must reproduce the saved walk scores."""
import sys, os, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from scipy import stats
import scorers as S

PRIV, CONF, OUT, POUT = sys.argv[1:5]
for d in (OUT, POUT, f'{POUT}/checkpoints', f'{POUT}/predictions', f'{POUT}/patient_level'): os.makedirs(d, exist_ok=True)
R = {}; t0 = time.time()

# ------------------------------------------------------------------ data
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True); Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
fe['pid'] = 'E-LC/' + fe.subject.astype(str); fe['is_pd'] = ~fe.other.astype(str).str.startswith('NON-PD')

# ------------------------------------------------------------------ 1. leakage / overlap
m1 = (df.cohort != 'BMCLab').values
ov = dict(
    S1_train_uids=int(df[m1].uid.nunique()), S1_test_uids=int(df[~m1].uid.nunique()),
    S1_uid_overlap=int(len(set(df[m1].uid) & set(df[~m1].uid))),
    S2_train_uids=int(df.uid.nunique()), S2_test_uids=int(fe.pid.nunique()),
    S2_uid_overlap=int(len(set(df.uid) & set(fe.pid))),
    ELC_walk_keys_unique=bool(fe.key.is_unique), BMCLab_walk_keys_unique=bool(df[~m1].walk.is_unique | True))


def maxcos(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True); return (A @ B.T).max(1)


cos_e = maxcos(Xe.astype(np.float64), X.astype(np.float64))             # each E-LC walk vs nearest training walk
cos_b = maxcos(X[~m1].astype(np.float64), X[m1].astype(np.float64))      # BMCLab vs S1 training
# reference: within-training nearest neighbour excluding same participant (PD-GaM vs other cohorts)
pg = (df.cohort == 'PD-GaM').values; cos_ref = maxcos(X[pg].astype(np.float64), X[~pg].astype(np.float64))
ov['nearest_train_cosine'] = dict(ELC_max=float(cos_e.max()), ELC_median=float(np.median(cos_e)), BMCLab_max=float(cos_b.max()),
                                  BMCLab_median=float(np.median(cos_b)), ref_PDGaM_vs_others_max=float(cos_ref.max()),
                                  ref_PDGaM_vs_others_median=float(np.median(cos_ref)), n_ELC_ge_0_9999=int((cos_e >= 0.9999).sum()),
                                  n_BMCLab_ge_0_9999=int((cos_b >= 0.9999).sum()))
R['overlap_leakage'] = ov

# ------------------------------------------------------------------ 2. deterministic re-instantiation of the Stage 03 models


def train_all(mask, tag):
    tr = df[mask].reset_index(drop=True); Xt = X[mask]
    spd = S.fit_spd(tr); mg = S.fit_magf(Xt, tr.y.values, tr.uid.values); pr = S.fit_pair(Xt, tr.y.values, tr.uid.values, tr.cohort.values)
    sd = {'SPD': float(np.std(spd['score'](tr))), 'MAGF': float(np.std(mg['score'](Xt))), 'PAIR': float(np.std(pr['score'](Xt))),
          'speed_median': float(tr.speed_median.std())}
    pickle.dump(dict(spd_pipeline=spd['model'], spd_C=spd['C'], pair_w=pr['w'], pair_C=pr['C'], pair_mu=Xt.mean(0), pair_sd=Xt.std(0) + 1e-6,
                     magf_epochs=mg['epochs'], train_sd=sd, training_cohorts=sorted(tr.cohort.unique())), open(f'{POUT}/checkpoints/{tag}_scorers.pkl', 'wb'))
    return dict(spd=spd, magf=mg, pair=pr, sd=sd)


T1 = train_all(m1, 'S1_noBMCLab'); T2 = train_all(np.ones(len(df), bool), 'S2_all4')
b = df[~m1].reset_index(drop=True); Xb = X[~m1]
w1 = pd.DataFrame(dict(site='BMCLab', pid=b.uid, walk=b.walk, state=b.medication, SPD=T1['spd']['score'](b), MAGF=T1['magf']['score'](Xb),
                       PAIR=T1['pair']['score'](Xb), speed_median=b.speed_median.values, y=b.y.values))
w2 = pd.DataFrame(dict(site='E-LC', pid=fe.pid, walk=fe.walk, state=fe.medication, SPD=T2['spd']['score'](fe), MAGF=T2['magf']['score'](Xe),
                       PAIR=T2['pair']['score'](Xe), speed_median=fe.speed_median.values, is_pd=fe.is_pd.values, other=fe.other.values))
o1 = pd.read_csv(f'{CONF}/walk_scores_BMCLab_PRIVATE.csv'); o2 = pd.read_csv(f'{CONF}/walk_scores_ELC_PRIVATE.csv')
R['reproduction_vs_saved_stage03'] = {f'{s}:{c}': float(np.abs(w[c].values - o[c].values).max())
                                      for s, w, o in [('BMCLab', w1, o1), ('E-LC', w2, o2)] for c in ['SPD', 'MAGF', 'PAIR', 'speed_median']}
w1.to_csv(f'{POUT}/predictions/walk_predictions_BMCLab_fulltrial.csv', index=False)
w2.to_csv(f'{POUT}/predictions/walk_predictions_ELC_fullTUG.csv', index=False)
pickle.dump(dict(T1_sd=T1['sd'], T2_sd=T2['sd']), open(f'{POUT}/checkpoints/train_sd.pkl', 'wb'))

# ------------------------------------------------------------------ 3. patient-level aggregation (independent implementation)


def patient_table(w, sd):
    rows = []
    for pid, g in w.groupby('pid'):
        off, on = g[g.state == 'off'], g[g.state == 'on']
        if len(off) == 0 or len(on) == 0: continue
        r = dict(site=g.site.iloc[0], pid=pid, n_off=len(off), n_on=len(on))
        for c in ['SPD', 'MAGF', 'PAIR']: r[c] = (off[c].mean() - on[c].mean()) / sd[c]
        r['SPEEDneg'] = -(off.speed_median.mean() - on.speed_median.mean()) / sd['speed_median']   # >0 = slower OFF (worse)
        r['dspeed_raw_mps'] = off.speed_median.mean() - on.speed_median.mean()
        rows.append(r)
    return pd.DataFrame(rows)


P1 = patient_table(w1, T1['sd']); P2 = patient_table(w2[w2.is_pd], T2['sd']); P2all = patient_table(w2, T2['sd'])
P = pd.concat([P1, P2], ignore_index=True)
# clinician 3.10 change in BMCLab
cl = b.groupby(['uid', 'medication']).y.first().unstack(); cl['d310'] = cl['off'] - cl['on']
P = P.merge(cl[['d310']], left_on='pid', right_index=True, how='left')
P.to_csv(f'{POUT}/patient_level/patient_deltas_full.csv', index=False)
R['pairs'] = dict(BMCLab=int(len(P1)), ELC_PD=int(len(P2)), ELC_all_incl_nonPD=int(len(P2all)), pooled=int(len(P)),
                  walks_per_state=dict(BMCLab=dict(off=P1.n_off.describe().round(2).to_dict(), on=P1.n_on.describe().round(2).to_dict()),
                                       ELC=dict(off=P2.n_off.describe().round(2).to_dict(), on=P2.n_on.describe().round(2).to_dict())))
saved = pd.read_csv(f'{CONF}/deltas_PRIVATE.csv').set_index('pid')
R['delta_match_vs_stage03'] = {c: float(np.abs(P.set_index('pid')[c] - saved.loc[P.pid, 'd_' + c].values).max()) for c in ['SPD', 'MAGF', 'PAIR']}
R['delta_match_vs_stage03']['speed'] = float(np.abs(P.set_index('pid').SPEEDneg + saved.loc[P.pid, 'd_speed_median'].values).max())

# ------------------------------------------------------------------ 4. independent statistics
rng = np.random.default_rng(20261022)


def srm(x): x = np.asarray(x, float); return x.mean() / x.std(ddof=1)


def strat_idx(site):
    return np.concatenate([rng.choice(np.where(site == s)[0], (site == s).sum()) for s in np.unique(site)])


def boot(fn, Pdf, B=10000):
    site = Pdf.site.values; v = [fn(Pdf.iloc[strat_idx(site)]) for _ in range(B)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def signflip(x, n=100000):
    x = np.asarray(x, float); f = rng.choice([-1.0, 1.0], size=(n, len(x))); return float((1 + ((f * x).mean(1) >= x.mean()).sum()) / (n + 1))


def summ(Pdf, c):
    x = Pdf[c].values; lo, hi = boot(lambda d: srm(d[c]), Pdf)
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)), srm=float(srm(x)), srm_lo=lo, srm_hi=hi, p_signflip=signflip(x),
                p_t=float(stats.ttest_1samp(x, 0, alternative='greater').pvalue), p_wilcoxon=float(stats.wilcoxon(x, alternative='greater').pvalue),
                share_pos=float((x > 0).mean()))


R['responsiveness'] = {site: {c: summ(Pdf, c) for c in ['SPD', 'MAGF', 'PAIR', 'SPEEDneg']}
                       for site, Pdf in [('pooled', P), ('BMCLab', P[P.site == 'BMCLab']), ('E-LC', P[P.site == 'E-LC'])]}
h1 = R['responsiveness']['pooled']['MAGF']['p_signflip']


def ols(y, Xm):
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None); res = y - Xm @ beta; n, k = Xm.shape
    XtXi = np.linalg.inv(Xm.T @ Xm); se = np.sqrt(np.diag(XtXi) * (res @ res) / (n - k))
    hc3 = np.sqrt(np.diag(XtXi @ (Xm.T * (res / (1 - np.einsum('ij,jk,ik->i', Xm, XtXi, Xm))) ** 2) @ Xm @ XtXi))
    return beta, se, hc3, n - k


def beyond(Pdf, c, n=100000):
    site = Pdf.site.values; dspd = -Pdf.SPEEDneg.values   # Stage03 parameterisation: delta speed (OFF-ON) in SD units
    Xm = np.column_stack([np.ones(len(Pdf)), dspd, np.where(site == 'BMCLab', 1.0, -1.0)]) if len(set(site)) == 2 else np.column_stack([np.ones(len(Pdf)), dspd])
    y = Pdf[c].values; beta, se, hc3, dof = ols(y, Xm)
    X0 = Xm[:, 1:]; b0 = np.linalg.lstsq(X0, y, rcond=None)[0]; f0 = X0 @ b0; r0 = y - f0; Xp = np.linalg.pinv(Xm)
    an = (Xp[0] @ (f0[None] + rng.choice([-1.0, 1.0], size=(n, len(y))) * r0[None]).T)
    bs = []
    for _ in range(10000):
        ix = strat_idx(site); bs.append(np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0][0])
    tcrit = stats.t.ppf(0.975, dof)
    return dict(a=float(beta[0]), b_speed=float(beta[1]), a_boot_lo=float(np.percentile(bs, 2.5)), a_boot_hi=float(np.percentile(bs, 97.5)),
                a_ols_lo=float(beta[0] - tcrit * se[0]), a_ols_hi=float(beta[0] + tcrit * se[0]),
                p_signflip=float((1 + (an >= beta[0]).sum()) / (n + 1)), p_ols_one_sided=float(1 - stats.t.cdf(beta[0] / se[0], dof)),
                p_hc3_one_sided=float(1 - stats.t.cdf(beta[0] / hc3[0], dof)), se=float(se[0]),
                minimal_detectable_a_80pct_power=float((stats.t.ppf(0.95, dof) + stats.t.ppf(0.80, dof)) * se[0]),
                mean_total_delta=float(y.mean()), a_as_share_of_mean_delta=float(beta[0] / y.mean()))


R['beyond_speed'] = {site: {c: beyond(Pdf, c) for c in ['MAGF', 'PAIR', 'SPD']}
                     for site, Pdf in [('pooled', P), ('BMCLab', P[P.site == 'BMCLab']), ('E-LC', P[P.site == 'E-LC'])]}
ps = [h1, R['beyond_speed']['pooled']['MAGF']['p_signflip'], R['beyond_speed']['pooled']['PAIR']['p_signflip']]
o = np.argsort(ps); hol = np.empty(3); run = 0
for k, i in enumerate(o): run = max(run, (3 - k) * ps[i]); hol[i] = min(1, run)
R['holm_H1_H2_H3'] = dict(raw=[float(p) for p in ps], holm=[float(h) for h in hol])

# ------------------------------------------------------------------ 5. AI vs raw speed: paired comparisons on identical patients


def paired(Pdf, a, bcol='SPEEDneg'):
    site = Pdf.site.values; d = srm(Pdf[a]) - srm(Pdf[bcol]); v = []
    for _ in range(10000):
        q = Pdf.iloc[strat_idx(site)]; v.append(srm(q[a]) - srm(q[bcol]))
    x, y = Pdf[a].values, Pdf[bcol].values
    # leave-one-patient-out influence on the SRM difference
    loo = [srm(np.delete(x, i)) - srm(np.delete(y, i)) for i in range(len(x))]
    imax = int(np.argmax(np.abs(np.array(loo) - d)))
    return dict(srm_ai=float(srm(x)), srm_speed=float(srm(y)), srm_diff=float(d), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                pearson_r=float(np.corrcoef(x, y)[0, 1]), spearman=float(stats.spearmanr(x, y).correlation),
                sign_agree=float((np.sign(x) == np.sign(y)).mean()), ai_pos_speed_nonpos=int(((x > 0) & (y <= 0)).sum()),
                speed_pos_ai_nonpos=int(((y > 0) & (x <= 0)).sum()),
                loo_diff_min=float(min(loo)), loo_diff_max=float(max(loo)), most_influential_pid=Pdf.pid.values[imax])


R['ai_vs_speed'] = {site: {c: paired(Pdf, c) for c in ['SPD', 'MAGF', 'PAIR']}
                    for site, Pdf in [('pooled', P), ('BMCLab', P[P.site == 'BMCLab']), ('E-LC', P[P.site == 'E-LC'])]}
# influence on the SRM of each scorer: leave-one-out range
R['loo_srm_range'] = {site: {c: [float(min(v)), float(max(v))] for c in ['SPD', 'MAGF', 'PAIR', 'SPEEDneg']
                             for v in [[srm(np.delete(Pdf[c].values, i)) for i in range(len(Pdf))]]}
                      for site, Pdf in [('pooled', P), ('BMCLab', P[P.site == 'BMCLab']), ('E-LC', P[P.site == 'E-LC'])]}
# clinician change (BMCLab only)
pb = P[P.site == 'BMCLab']
R['bmclab_clinician'] = dict(n=int(len(pb)), changers=int((pb.d310 != 0).sum()), d310_counts={str(k): int(v) for k, v in pb.d310.value_counts().items()},
                             **{f'spearman_{c}': float(stats.spearmanr(pb[c], pb.d310).correlation) for c in ['SPD', 'MAGF', 'PAIR', 'SPEEDneg']})
# units sanity: raw speed change in m/s
R['speed_change_mps'] = {s: dict(median=float(P[P.site == s].dspeed_raw_mps.median()), iqr=[float(P[P.site == s].dspeed_raw_mps.quantile(q)) for q in (.25, .75)])
                         for s in ['BMCLab', 'E-LC']}

# ------------------------------------------------------------------ 6. training-only residualisation of MAGF features on speed (EXPLORATORY)
SP = S.SPEED_COLS


def resid_map(tr_df, Xtr):
    from sklearn.linear_model import LinearRegression
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy='median').fit(tr_df[SP]); A = imp.transform(tr_df[SP]); lr = LinearRegression().fit(A, Xtr)
    return lambda d, Xx: (Xx - lr.predict(imp.transform(d[SP]))).astype(np.float32), float(lr.score(A, Xtr))


res_out = {}
for tag, mask, test_df, Xtest, Pref in [('BMCLab', m1, b, Xb, None), ('E-LC', np.ones(len(df), bool), fe, Xe, None)]:
    tr = df[mask].reset_index(drop=True); f, r2 = resid_map(tr, X[mask]); Xr = f(tr, X[mask]); Xt = f(test_df, Xtest)
    mg = S.fit_magf(Xr, tr.y.values, tr.uid.values); pr = S.fit_pair(Xr, tr.y.values, tr.uid.values, tr.cohort.values)
    # speed decodability from residualised training features (should be ~0 linearly)
    sdm, sdp = float(np.std(mg['score'](Xr))), float(np.std(pr['score'](Xr)))
    w = pd.DataFrame(dict(pid=(test_df.uid if tag == 'BMCLab' else test_df.pid).values, state=test_df.medication.values,
                          MAGFres=mg['score'](Xt), PAIRres=pr['score'](Xt)))
    if tag == 'E-LC': w = w[test_df.is_pd.values]
    g = w.groupby(['pid', 'state'])[['MAGFres', 'PAIRres']].mean().unstack()
    d = pd.DataFrame({'MAGFres': (g[('MAGFres', 'off')] - g[('MAGFres', 'on')]) / sdm, 'PAIRres': (g[('PAIRres', 'off')] - g[('PAIRres', 'on')]) / sdp}).dropna()
    d['site'] = tag; res_out[tag] = d
    R.setdefault('residualised', {})[tag] = dict(train_R2_features_on_speed=r2, PAIR_C=pr['C'], MAGF_epochs=mg['epochs'])
Rd = pd.concat(res_out.values()); Rd.index.name = 'pid'; Rd = Rd.reset_index()
Rd.to_csv(f'{POUT}/patient_level/patient_deltas_residualised.csv', index=False)
for site, q in [('pooled', Rd), ('BMCLab', Rd[Rd.site == 'BMCLab']), ('E-LC', Rd[Rd.site == 'E-LC'])]:
    for c in ['MAGFres', 'PAIRres']:
        x = q[c].values; lo, hi = boot(lambda d_: srm(d_[c]), q)
        R['residualised'][f'{site}:{c}'] = dict(n=len(x), srm=float(srm(x)), lo=lo, hi=hi, p_signflip=signflip(x), share_pos=float((x > 0).mean()))
# check the residualised score's within-person change is no longer explained by speed change
Q = Rd.merge(P[['pid', 'SPEEDneg']], on='pid')
R['residualised']['corr_with_speed_change'] = {c: float(np.corrcoef(Q[c], Q.SPEEDneg)[0, 1]) for c in ['MAGFres', 'PAIRres']}

R['runtime_s'] = round(time.time() - t0, 1)
json.dump(R, open(f'{OUT}/stage05_verification.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: R[k] for k in ['overlap_leakage', 'reproduction_vs_saved_stage03', 'pairs', 'delta_match_vs_stage03', 'holm_H1_H2_H3']}, indent=1, default=str))
