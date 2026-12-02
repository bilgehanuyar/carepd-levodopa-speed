"""Protocol B scorers (frozen in PROTOCOL_B_PREREGISTRATION.md, sha256 in PLAN_FREEZE.txt).

SPD  : speed_LR, archived recipe (baselines_v2.py), inner leave-cohort-out C in {0.01,0.1,1}.
MAGF : magf_focal linear head, archived recipe (magf_v2.py, leak-fixed), seeds 0-4, posteriors averaged.
PAIR : within-participant pairwise L2-logistic ranker on z-scored MAGF features; C in {1e-3,1e-2,1e-1,1}
       by inner leave-cohort-out maximising pooled within-participant concordance.
All scorers output a scalar per walk: expected class sum_k k*p_k (SPD, MAGF) or w.x (PAIR).
Training data never include a test site."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

SPEED_COLS = ['speed_median', 'cadence_spm', 'step_len_proxy', 'stride_freq']
K = 4
torch.set_num_threads(1)


def mf1_present(y, P):
    pres = sorted(set(np.asarray(y).tolist()))
    return f1_score(y, P.argmax(1), labels=pres, average='macro', zero_division=0)


# ---------------- SPD ----------------
def _lr(C):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=C, class_weight='balanced', max_iter=3000))


def _proba(m, X):
    p = m.predict_proba(X); o = np.zeros((len(X), K)); o[:, m.classes_.astype(int)] = p; return o


def fit_spd(tr: pd.DataFrame):
    tr = tr.reset_index(drop=True); best = None
    for C in [0.01, 0.1, 1.0]:
        P = np.zeros((len(tr), K))
        for c in tr.cohort.unique():
            a, b = np.where(tr.cohort != c)[0], np.where(tr.cohort == c)[0]
            P[b] = _proba(_lr(C).fit(tr.loc[a, SPEED_COLS], tr.y[a]), tr.loc[b, SPEED_COLS])
        s = mf1_present(tr.y.values, P)
        if best is None or s > best[1]: best = (C, s)
    m = _lr(best[0]).fit(tr[SPEED_COLS], tr.y)
    return dict(model=m, C=best[0], score=lambda d: _proba(m, d[SPEED_COLS]) @ np.arange(K))


# ---------------- MAGF ----------------
def _focal(lg, t, g=1.0):
    ce = nn.functional.cross_entropy(lg, t, reduction='none'); return ((1 - torch.exp(-ce)) ** g * ce).mean()


def _fit_head(X, y, ep, seed, Xva=None, yva=None):
    torch.manual_seed(seed); m = nn.Linear(X.shape[1], 4)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, 1, 0.99); xt = torch.tensor(X); yt = torch.tensor(y); best = (-1, ep)
    for e in range(1, ep + 1):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            ix = perm[i:i + 64]; opt.zero_grad(); _focal(m(xt[ix]), yt[ix]).backward(); opt.step()
        sch.step()
        if Xva is not None:
            with torch.no_grad():
                s = mf1_present(yva, torch.softmax(m(torch.tensor(Xva)), 1).numpy())
            if s > best[0]: best = (s, e)
    return m, best[1]


def _z(Xfit, *Xs):
    mu, sd = Xfit.mean(0), Xfit.std(0) + 1e-6; return [((x - mu) / sd).astype(np.float32) for x in Xs]


def fit_magf(Xtr, ytr, gtr, seeds=(0, 1, 2, 3, 4)):
    heads = []
    for seed in seeds:
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(Xtr, groups=gtr))
        Za, Zb = _z(Xtr[a], Xtr[a], Xtr[b]); _, ep = _fit_head(Za, ytr[a], 80, seed, Zb, ytr[b])
        (Ztr,) = _z(Xtr, Xtr); m, _ = _fit_head(Ztr, ytr, ep, seed); heads.append((m, ep))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6

    def score(X):
        Z = ((X - mu) / sd).astype(np.float32)
        with torch.no_grad():
            P = np.mean([torch.softmax(m(torch.tensor(Z)), 1).numpy() for m, _ in heads], 0)
        return P @ np.arange(K)
    return dict(epochs=[e for _, e in heads], score=score)


# ---------------- PAIR ----------------
def _pairs(Z, y, g, rng, cap=200):
    D, T = [], []
    for u in np.unique(g):
        ix = np.where(g == u)[0]
        if len(np.unique(y[ix])) < 2: continue
        P = [(i, j) for i in ix for j in ix if y[i] > y[j]]
        if len(P) > cap: P = [P[k] for k in rng.choice(len(P), cap, replace=False)]
        for i, j in P: D.append(Z[i] - Z[j]); T.append(1); D.append(Z[j] - Z[i]); T.append(0)
    return np.asarray(D, np.float32), np.asarray(T)


def within_concordance(s, y, g):
    """Pooled within-participant concordance over label-discordant pairs (ties in s count 0.5)."""
    num = den = 0.0
    for u in np.unique(g):
        ix = np.where(g == u)[0]
        for a in ix:
            for b in ix:
                if y[a] > y[b]:
                    den += 1; num += 1.0 if s[a] > s[b] else (0.5 if s[a] == s[b] else 0.0)
    return num / den if den else np.nan


def _fit_pair(Z, y, g, C):
    D, T = _pairs(Z, y, g, np.random.default_rng(0))
    return LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(D, T).coef_.ravel()


def fit_pair(Xtr, ytr, gtr, ctr):
    (Z,) = _z(Xtr, Xtr); res = {}
    for C in [1e-3, 1e-2, 1e-1, 1.0]:
        sc = np.full(len(Z), np.nan)
        for c in np.unique(ctr):
            a, b = ctr != c, ctr == c
            sc[b] = Z[b] @ _fit_pair(Z[a], ytr[a], gtr[a], C)
        res[C] = within_concordance(sc, ytr, gtr)
    Cb = max(res, key=res.get); w = _fit_pair(Z, ytr, gtr, Cb); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return dict(C=Cb, inner=res, w=w, score=lambda X: (((X - mu) / sd).astype(np.float32)) @ w)
