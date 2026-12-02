"""Stage 07: compare a fresh re-run of the analysis with the archived results, leaf by leaf.
Usage: python -I compare_runs.py <pairs.json> <out.json>
pairs.json: [{"name": ..., "new": path, "archived": path}, ...]  (JSON results files)
For every pair it reports the number of shared numeric leaves, the number that are bit-identical,
the maximum absolute difference, and the maximum absolute difference restricted to leaves whose path
does NOT involve the PAIR ranker (so a PAIR-only numerical difference can be distinguished from a general one).
It also lists every leaf whose |difference| exceeds 1e-3 and checks that every inferential decision
(p < 0.05, CI excluding 0) is unchanged."""
import json, sys, re


def leaves(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from leaves(v, f'{p}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from leaves(v, f'{p}[{i}]')
    elif isinstance(o, (int, float)) and not isinstance(o, bool): yield p, float(o)


PAIRISH = re.compile(r'PAIR|H3|pair', re.I)
pairs = json.load(open(sys.argv[1])); REP = {}
for q in pairs:
    A = dict(leaves(json.load(open(q['new'])))); B = dict(leaves(json.load(open(q['archived']))))
    sh = [k for k in A if k in B and not re.search(r'^/(env|runtime)|/sec$|seconds|elapsed|time', k)]
    fin = [k for k in sh if A[k] == A[k] and B[k] == B[k]]
    d = {k: abs(A[k] - B[k]) for k in fin}
    nonpair = {k: v for k, v in d.items() if not PAIRISH.search(k)}
    flips = []
    for k in fin:   # decision flips: p-values crossing 0.05
        if re.search(r'(^|/)p(_|$)|p_holm|p_one|p_sign|p_wil|/p$', k) and ((A[k] < 0.05) != (B[k] < 0.05)): flips.append(k)
    for k in fin:   # CI bounds changing sign
        if re.search(r'(lo|hi)$', k) and (A[k] > 0) != (B[k] > 0) and abs(A[k]) + abs(B[k]) > 0: flips.append(k)
    REP[q['name']] = dict(n_shared_numeric=len(sh), n_only_new=len([k for k in A if k not in B]), n_only_archived=len([k for k in B if k not in A]),
                          n_nan_mismatch=len([k for k in sh if (A[k] == A[k]) != (B[k] == B[k])]),
                          n_bit_identical=sum(1 for v in d.values() if v == 0), max_abs_diff=max(d.values()) if d else None,
                          max_abs_diff_excluding_PAIR_leaves=max(nonpair.values()) if nonpair else None,
                          n_nonPAIR_leaves_differing=sum(1 for v in nonpair.values() if v > 0),
                          leaves_diff_gt_1e3={k: [A[k], B[k]] for k, v in d.items() if v > 1e-3},
                          decision_flips=flips)
json.dump(REP, open(sys.argv[2], 'w'), indent=1); print(json.dumps(REP, indent=1))
