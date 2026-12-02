"""Protocol B confirmatory run. Usage: python -I run_B.py <private_dir> <out_dir>
private_dir must contain: features_labeled.parquet, magf_jm.npz, magf_E-LC.npz, features_E-LC.parquet
Writes (out_dir): results_B.json (aggregate), deltas_PRIVATE.csv (per participant; NOT for redistribution),
inner_selection.json. Nothing here is tuned on E-LC or on BMCLab medication state."""
import sys, os, json, time, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, sklearn, torch
import scorers as S, endpoints as E

PRIV, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); t0 = time.time()

# ---------- labelled training data (archived) ----------
df = pd.read_parquet(f'{PRIV}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{PRIV}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
idx = key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)
assert (z['y'][idx] == df.y.values).all(); X = z['X'][idx].astype(np.float32)
assert len(df) == 2951

# ---------- E-LC test data ----------
ze = np.load(f'{PRIV}/magf_E-LC.npz', allow_pickle=True)
fe = pd.read_parquet(f'{PRIV}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True)
Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
paired = fe.groupby('subject').medication.transform('nunique') == 2
pd_only = ~fe.other.astype(str).str.startswith('NON-PD')
print('E-LC walks', len(fe), 'paired subjects', fe[paired].subject.nunique(), 'paired PD', fe[paired & pd_only].subject.nunique(), flush=True)


def train_all(mask):
    tr = df[mask].reset_index(drop=True); Xt = X[mask]
    spd = S.fit_spd(tr); mg = S.fit_magf(Xt, tr.y.values, tr.uid.values); pr = S.fit_pair(Xt, tr.y.values, tr.uid.values, tr.cohort.values)
    sd = {'SPD': float(np.std(spd['score'](tr))), 'MAGF': float(np.std(mg['score'](Xt))), 'PAIR': float(np.std(pr['score'](Xt))),
          'speed_median': float(tr.speed_median.std())}
    return dict(spd=spd, magf=mg, pair=pr, sd=sd, sel=dict(SPD_C=spd['C'], MAGF_epochs=mg['epochs'], PAIR_C=pr['C'], PAIR_inner={str(k): v for k, v in pr['inner'].items()}))


# S1: BMCLab under LOCO
m1 = df.cohort.values != 'BMCLab'; T1 = train_all(m1)
b = df[~m1].reset_index(drop=True); Xb = X[~m1]
w1 = pd.DataFrame(dict(site='BMCLab', pid=b.uid, state=b.medication, SPD=T1['spd']['score'](b), MAGF=T1['magf']['score'](Xb),
                       PAIR=T1['pair']['score'](Xb), speed_median=b.speed_median, y=b.y))
# S2: E-LC, trained on all 4 labelled cohorts
T2 = train_all(np.ones(len(df), bool))
w2 = pd.DataFrame(dict(site='E-LC', pid='E-LC/' + fe.subject.astype(str), state=fe.medication, SPD=T2['spd']['score'](fe), MAGF=T2['magf']['score'](Xe),
                       PAIR=T2['pair']['score'](Xe), speed_median=fe.speed_median, other=fe.other, walk=fe.walk))
cols = ['SPD', 'MAGF', 'PAIR', 'speed_median']
if os.environ.get('DRYRUN'):   # code test only: medication state randomly permuted within participant -> no real contrast seen
    rng = np.random.default_rng(123)
    for w in (w1, w2):
        w['state'] = w.groupby('pid').state.transform(lambda s: rng.permutation(s.values))
    OUT = OUT + '_DRYRUN'; os.makedirs(OUT, exist_ok=True)
d1 = E.participant_deltas(w1, cols, T1['sd']); d2 = E.participant_deltas(w2[pd_only.values], cols, T2['sd'])
d2_all = E.participant_deltas(w2, cols, T2['sd'])
D = pd.concat([d1, d2], ignore_index=True); D.to_csv(f'{OUT}/deltas_PRIVATE.csv', index=False)
print('n participants', len(D), D.site.value_counts().to_dict(), flush=True)


def summary(Dx):
    r = {}
    for c in ['SPD', 'MAGF', 'PAIR', 'speed_median']:
        dd = Dx['d_' + c].values; srm, lo, hi = E.srm_ci(dd, Dx.site.values)
        r[c] = dict(n=len(dd), mean=float(dd.mean()), srm=srm, srm_lo=lo, srm_hi=hi, p_signflip=E.signflip_p(dd, Dx.site.values),
                    p_wilcoxon=E.wilcoxon_p(dd), share_pos=float((dd > 0).mean()))
    return r


res = dict(pooled=summary(D), BMCLab=summary(d1), ELC=summary(d2), ELC_incl_nonPD=summary(d2_all))
h1 = res['pooled']['MAGF']['p_signflip']
h2 = E.beyond_speed(D.d_MAGF.values, D.d_speed_median.values, D.site.values)
h3 = E.beyond_speed(D.d_PAIR.values, D.d_speed_median.values, D.site.values)
adj = E.holm([h1, h2['p_one_sided'], h3['p_one_sided']])
res['confirmatory'] = dict(H1=dict(p=h1, p_holm=float(adj[0]), **res['pooled']['MAGF']), H2=dict(**h2, p_holm=float(adj[1])), H3=dict(**h3, p_holm=float(adj[2])))
# exploratory: correlation of MAGF/PAIR delta with clinician 3.10 change (BMCLab)
cl = b.groupby(['uid', 'medication']).y.first().unstack(); cl['d310'] = cl['off'] - cl['on']
dd = d1.set_index('pid').join(cl['d310'])
from scipy.stats import spearmanr
res['exploratory_BMCLab_clinician'] = {c: dict(rho=float(spearmanr(dd['d_' + c], dd.d310).correlation), n=int(dd.d310.notna().sum()),
                                               changers=int((dd.d310 != 0).sum())) for c in ['SPD', 'MAGF', 'PAIR', 'speed_median']}
res['selection'] = dict(S1=T1['sel'], S2=T2['sel']); res['train_sd'] = dict(S1=T1['sd'], S2=T2['sd'])
res['env'] = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                  host=platform.platform(), sec=round(time.time() - t0, 1))
json.dump(res, open(f'{OUT}/results_B.json', 'w'), indent=1, default=float)
w1.drop(columns=['y']).to_csv(f'{OUT}/walk_scores_BMCLab_PRIVATE.csv', index=False); w2.to_csv(f'{OUT}/walk_scores_ELC_PRIVATE.csv', index=False)
print(json.dumps(res['confirmatory'], indent=1, default=float))
