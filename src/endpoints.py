"""Protocol B endpoints (participant-level only). See PROTOCOL_B_PREREGISTRATION.md section 4."""
import numpy as np, pandas as pd
from scipy import stats


def participant_deltas(w: pd.DataFrame, score_cols, sd_train: dict):
    """w: one row per walk with columns site, pid, state ('off'/'on') + score columns.
    Returns one row per participant with Delta = mean(off) - mean(on), standardised by training SD."""
    rows = []
    for (site, pid), g in w.groupby(['site', 'pid']):
        if set(g.state) != {'off', 'on'}: continue
        r = dict(site=site, pid=pid, n_off=int((g.state == 'off').sum()), n_on=int((g.state == 'on').sum()))
        for c in score_cols:
            r['d_' + c] = (g.loc[g.state == 'off', c].mean() - g.loc[g.state == 'on', c].mean()) / sd_train[c]
        rows.append(r)
    return pd.DataFrame(rows)


def signflip_p(d, site, n=20000, seed=0):
    """One-sided p for mean(d) > 0 by random sign flips (site-stratified; flips are per participant)."""
    rng = np.random.default_rng(seed); d = np.asarray(d, float); obs = d.mean()
    flips = rng.choice([-1, 1], size=(n, len(d)))
    null = (flips * d).mean(1)
    return float((1 + (null >= obs).sum()) / (n + 1))


def wilcoxon_p(d):
    return float(stats.wilcoxon(d, alternative='greater').pvalue) if np.any(d != 0) else 1.0


def srm_ci(d, site, B=5000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); site = np.asarray(site)
    srm = d.mean() / d.std(ddof=1); bs = []
    for _ in range(B):
        ix = np.concatenate([rng.choice(np.where(site == s)[0], (site == s).sum()) for s in np.unique(site)])
        x = d[ix]; bs.append(x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return float(srm), float(lo), float(hi)


def beyond_speed(dy, dspeed, site, B=5000, n_perm=20000, seed=0):
    """OLS dy = a + b*dspeed + site(sum-to-zero). Returns a, participant-bootstrap 95% CI, and the one-sided
    p for a > 0 from a sign-flip test on residuals of the restricted model (a = 0), as in the protocol."""
    dy, dspeed, site = map(np.asarray, (dy, dspeed, site)); sites = np.unique(site)

    def design(sp, st):
        X = [np.ones(len(sp)), sp]
        if len(sites) == 2: X.append(np.where(st == sites[0], 1.0, -1.0))
        return np.column_stack(X)
    X = design(dspeed, site); beta = np.linalg.lstsq(X, dy, rcond=None)[0]
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ix = np.concatenate([rng.choice(np.where(site == s)[0], (site == s).sum()) for s in sites])
        bs.append(np.linalg.lstsq(design(dspeed[ix], site[ix]), dy[ix], rcond=None)[0][0])
    bs = np.asarray(bs); lo, hi = np.percentile(bs, [2.5, 97.5])
    # protocol p-value: sign-flip of residuals from the restricted (a = 0) model, refit a* each time
    X0 = X[:, 1:]; b0 = np.linalg.lstsq(X0, dy, rcond=None)[0]; fit0 = X0 @ b0; r0 = dy - fit0
    flips = rng.choice([-1, 1], size=(n_perm, len(dy)))
    Xp = np.linalg.pinv(X)
    a_null = (Xp[0] @ (fit0[None, :] + flips * r0[None, :]).T)
    p = float((1 + (a_null >= beta[0]).sum()) / (n_perm + 1))
    return dict(a=float(beta[0]), b=float(beta[1]), a_lo=float(lo), a_hi=float(hi), p_one_sided=p)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj
