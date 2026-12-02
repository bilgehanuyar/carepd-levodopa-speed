"""Compare two result JSONs numerically. Usage: python compare_json.py new.json archived.json [tol]
Prints max absolute difference over all shared numeric leaves and lists leaves above tol."""
import json, sys
def leaves(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from leaves(v, f'{p}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from leaves(v, f'{p}[{i}]')
    elif isinstance(o, (int, float)) and not isinstance(o, bool): yield p, float(o)
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9
A, B = dict(leaves(a)), dict(leaves(b)); shared = [k for k in A if k in B and not k.startswith(('/env', '/runtime'))]
d = {k: abs(A[k] - B[k]) for k in shared if A[k] == A[k] and B[k] == B[k]}
big = {k: (A[k], B[k]) for k, v in d.items() if v > tol}
print(json.dumps(dict(n_shared=len(shared), only_in_new=len([k for k in A if k not in B]), only_in_archived=len([k for k in B if k not in A]),
                      max_abs_diff=max(d.values()) if d else None, n_above_tol=len(big), tol=tol, examples_above_tol=dict(list(big.items())[:8])), indent=1))
