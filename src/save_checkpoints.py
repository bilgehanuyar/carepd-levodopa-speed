"""Stage 07: deterministic re-instantiation of every trained scorer and SAVING of the actual weights.
The MAGF head weights (and the SPD/PAIR parameters) were never saved in Stages 03-06; only predictions were.
This script re-trains them with the unchanged Stage 03 code (scorers.py) and seeds, saves them, reloads them from disk, and checks
that predictions from the reloaded weights reproduce the archived Stage 03 / 05 / 06 predictions.
Usage: python -I save_checkpoints.py --data <private_inputs_dir> --refs <private_reference_predictions_dir> --out <checkpoint_dir>
  refs must contain: stage03_walk_scores_BMCLab.csv, stage03_walk_scores_ELC.csv (Stage 03 as-run),
                     stage05_walk_predictions_CORRECTED_speed.csv, stage06_walk_predictions_S1_S2.csv"""
import sys, os, json, argparse, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupShuffleSplit
import scorers as S

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--refs', required=True); ap.add_argument('--out', required=True)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); t0 = time.time(); REP = {}
D = A.data
df = pd.read_parquet(f'{D}/features_labeled.parquet'); df = df[df.updrs.notna()].copy(); df['y'] = df.updrs.astype(int)
df = df[~df.walk.str.lower().str.startswith('trimmed')].sort_values(['cohort', 'subject', 'walk']).reset_index(drop=True)
z = np.load(f'{D}/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s, w in zip(z['subject'], z['walk'])])
X = z['X'][key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)].astype(np.float32)
F = pd.read_csv(f'{D}/speed_features_fixedaxis.csv', dtype={'subject': str, 'walk': str})
fix = F[F.scope == 'labelled_full'].set_index(['cohort', 'subject', 'walk']).reindex(pd.MultiIndex.from_arrays([df.cohort, df.subject.astype(str), df.walk.astype(str)]))
dfc = df.copy()
for c in S.SPEED_COLS: dfc[c] = fix[c].values
ze = np.load(f'{D}/magf_E-LC.npz', allow_pickle=True); fe = pd.read_parquet(f'{D}/features_E-LC.parquet')
fe['key'] = 'E-LC/' + fe.subject.astype(str) + '/' + fe.walk.astype(str)
ke = pd.Series(np.arange(len(ze['walk'])), index=[f'{s}/{w}' for s, w in zip(ze['subject'], ze['walk'])])
fe = fe[fe.key.isin(ke.index)].reset_index(drop=True); Xe = ze['X'][ke.reindex(fe.key).values.astype(int)].astype(np.float32)
wz = np.load(f'{D}/elc_walkonly_features.npz', allow_pickle=True); Xw = wz['X'][pd.Series(np.arange(len(wz['key'])), index=wz['key']).reindex(fe.key).values].astype(np.float32)
for scope, tag in [('ELC_full', 'full'), ('ELC_walkonly', 'walk')]:
    t = F[F.scope == scope].set_index(['subject', 'walk']).reindex(pd.MultiIndex.from_arrays([fe.subject.astype(str), fe.walk.astype(str)]))
    for c in S.SPEED_COLS: fe[f'{tag}_{c}'] = t[c].values
m1 = (df.cohort != 'BMCLab').values


def fit_magf_saving(Xtr, ytr, gtr, seeds=(0, 1, 2, 3, 4)):
    """Line-by-line identical to scorers.fit_magf, but returns the trained heads."""
    heads = []
    for seed in seeds:
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(Xtr, groups=gtr))
        Za, Zb = S._z(Xtr[a], Xtr[a], Xtr[b]); _, ep = S._fit_head(Za, ytr[a], 80, seed, Zb, ytr[b])
        (Ztr,) = S._z(Xtr, Xtr); m, _ = S._fit_head(Ztr, ytr, ep, seed); heads.append((m, ep))
    return heads, Xtr.mean(0), Xtr.std(0) + 1e-6


def magf_score_from_files(path, X):
    ck = torch.load(path, weights_only=False); mu, sd = ck['mu'], ck['sd']; Z = ((X - mu) / sd).astype(np.float32); P = []
    for st in ck['state_dicts']:
        m = torch.nn.Linear(512, 4); m.load_state_dict(st)
        with torch.no_grad(): P.append(torch.softmax(m(torch.tensor(Z)), 1).numpy())
    return np.mean(P, 0) @ np.arange(4)


saved = {}
for tag, mask in [('S1', m1), ('S2', np.ones(len(df), bool))]:
    tr = df[mask].reset_index(drop=True); Xt = X[mask]
    heads, mu, sd = fit_magf_saving(Xt, tr.y.values, tr.uid.values)
    torch.save(dict(state_dicts=[m.state_dict() for m, _ in heads], epochs=[e for _, e in heads], seeds=[0, 1, 2, 3, 4], mu=mu, sd=sd,
                    training_cohorts=sorted(tr.cohort.unique()), n_train_walks=int(len(tr)), recipe='scorers.py (Stage 03, unchanged): Linear(512,4), focal g=1, AdamW 1e-3/1e-3, bs64, StepLR 0.99'),
               f'{A.out}/{tag}_MAGF_heads.pt')
    ref_magf = S.fit_magf(Xt, tr.y.values, tr.uid.values)          # original code path
    pr = S.fit_pair(Xt, tr.y.values, tr.uid.values, tr.cohort.values)
    np.savez(f'{A.out}/{tag}_PAIR.npz', w=pr['w'], mu=Xt.mean(0), sd=Xt.std(0) + 1e-6, C=pr['C'], inner=json.dumps({str(k): v for k, v in pr['inner'].items()}))
    spd_arch = S.fit_spd(tr); spd_corr = S.fit_spd(dfc[mask].reset_index(drop=True))
    pickle.dump(dict(pipeline=spd_arch['model'], C=spd_arch['C'], speed_features='ARCHIVED (smallest-range vertical axis; Stage 03 as-run)'), open(f'{A.out}/{tag}_SPD_archived_speed.pkl', 'wb'))
    pickle.dump(dict(pipeline=spd_corr['model'], C=spd_corr['C'], speed_features='CORRECTED (vertical axis fixed; Stage 05/06)'), open(f'{A.out}/{tag}_SPD_corrected_speed.pkl', 'wb'))
    saved[tag] = dict(ref_magf=ref_magf, pair=pr, spd_arch=spd_arch, spd_corr=spd_corr, tr=tr, trc=dfc[mask].reset_index(drop=True), Xt=Xt)
    REP[f'{tag}_magf_file_vs_codepath_maxdiff_on_training'] = float(np.abs(magf_score_from_files(f'{A.out}/{tag}_MAGF_heads.pt', Xt) - ref_magf['score'](Xt)).max())


def load_pair(path, X): p = np.load(path); return (((X - p['mu']) / p['sd']).astype(np.float32)) @ p['w']
def load_spd(path, frame): p = pickle.load(open(path, 'rb')); m = p['pipeline']; pp = m.predict_proba(frame[S.SPEED_COLS]); o = np.zeros((len(frame), 4)); o[:, m.classes_.astype(int)] = pp; return o @ np.arange(4)


b = df[~m1].reset_index(drop=True); bc = dfc[~m1].reset_index(drop=True); Xb = X[~m1]
# ---- 1. Stage 03 as-run (archived speed)
r1 = pd.read_csv(f'{A.refs}/stage03_walk_scores_BMCLab.csv'); r2 = pd.read_csv(f'{A.refs}/stage03_walk_scores_ELC.csv')
REP['stage03_BMCLab'] = dict(SPD=float(np.abs(load_spd(f'{A.out}/S1_SPD_archived_speed.pkl', b) - r1.SPD).max()), MAGF=float(np.abs(magf_score_from_files(f'{A.out}/S1_MAGF_heads.pt', Xb) - r1.MAGF).max()),
                             PAIR=float(np.abs(load_pair(f'{A.out}/S1_PAIR.npz', Xb) - r1.PAIR).max()))
REP['stage03_ELC'] = dict(SPD=float(np.abs(load_spd(f'{A.out}/S2_SPD_archived_speed.pkl', fe) - r2.SPD).max()), MAGF=float(np.abs(magf_score_from_files(f'{A.out}/S2_MAGF_heads.pt', Xe) - r2.MAGF).max()),
                          PAIR=float(np.abs(load_pair(f'{A.out}/S2_PAIR.npz', Xe) - r2.PAIR).max()))
# ---- 2. Stage 05 corrected (S1 for BMCLab; S2 for E-LC full and walking-only)
w5 = pd.read_csv(f'{A.refs}/stage05_walk_predictions_CORRECTED_speed.csv')
REP['stage05_BMCLab'] = {c: float(np.abs(v - w5[w5.site == 'BMCLab'][c].values).max()) for c, v in
                         dict(SPD=load_spd(f'{A.out}/S1_SPD_corrected_speed.pkl', bc), MAGF=magf_score_from_files(f'{A.out}/S1_MAGF_heads.pt', Xb), PAIR=load_pair(f'{A.out}/S1_PAIR.npz', Xb)).items()}
for tag, Xv in [('full', Xe), ('walk', Xw)]:
    fv = fe.copy()
    for c in S.SPEED_COLS: fv[c] = fe[f'{tag}_{c}'].values
    ref = w5[(w5.site == 'E-LC') & (w5.variant == tag)]
    REP[f'stage05_ELC_{tag}'] = {c: float(np.abs(v - ref[c].values).max()) for c, v in
                                 dict(SPD=load_spd(f'{A.out}/S2_SPD_corrected_speed.pkl', fv), MAGF=magf_score_from_files(f'{A.out}/S2_MAGF_heads.pt', Xv), PAIR=load_pair(f'{A.out}/S2_PAIR.npz', Xv)).items()}
# ---- 3. Stage 06 (S1 and S2 on E-LC PD; S1 on BMCLab)
w6 = pd.read_csv(f'{A.refs}/stage06_walk_predictions_S1_S2.csv'); pdm = ~fe.other.astype(str).str.startswith('NON-PD').values
for model in ['S1', 'S2']:
    for tag, Xv in [('full', Xe), ('walk', Xw)]:
        fv = fe.copy()
        for c in S.SPEED_COLS: fv[c] = fe[f'{tag}_{c}'].values
        fv = fv[pdm].reset_index(drop=True); ref = w6[(w6.model == model) & (w6.site == 'E-LC') & (w6.variant == tag)]
        REP[f'stage06_{model}_ELC_{tag}'] = {c: float(np.abs(v - ref[c].values).max()) for c, v in
                                             dict(SPD=load_spd(f'{A.out}/{model}_SPD_corrected_speed.pkl', fv), MAGF=magf_score_from_files(f'{A.out}/{model}_MAGF_heads.pt', Xv[pdm]),
                                                  PAIR=load_pair(f'{A.out}/{model}_PAIR.npz', Xv[pdm])).items()}
REP['max_abs_diff_overall'] = max(v for k, d in REP.items() if isinstance(d, dict) for v in d.values())
REP['tolerance'] = 1e-5; REP['all_within_tolerance'] = bool(REP['max_abs_diff_overall'] <= 1e-5)
REP['env'] = dict(numpy=np.__version__, torch=torch.__version__, pandas=pd.__version__, sklearn=__import__('sklearn').__version__, python=sys.version.split()[0], sec=round(time.time() - t0, 1))
json.dump(REP, open(f'{A.out}/checkpoint_verification.json', 'w'), indent=1)
print(json.dumps(REP, indent=1))
