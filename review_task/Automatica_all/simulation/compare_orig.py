"""Compares the rule of the earlier draft ('orig': prior normalization; 'orig_cand': normalization by the maximum over the candidates)
with the rules of the paper, run by run (same seeds). Reads results_<b>.pkl and results_orig_<b>.pkl."""
import pickle, numpy as np
from scipy import stats

def load(b):
    R = pickle.load(open('results_%s.pkl' % b, 'rb')) + pickle.load(open('results_orig_%s.pkl' % b, 'rb'))
    return [r for r in R if r['method'] != 'oracle' and not r['extra'].get('pbar')]
def get(R, m, M, k): return {r['seed']: r['metrics'][k] for r in R if r['method'] == m and r['M'] == M}
def ms(R, m, M, k):
    v = np.array(list(get(R, m, M, k).values()), float); return v.mean(), v.std(ddof=1)
def paired(R, a, c, M, k):
    A, C = get(R, a, M, k), get(R, c, M, k); s = sorted(set(A) & set(C)); d = np.array([A[i] - C[i] for i in s]); n = len(d)
    hw = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() - hw, d.mean() + hw, n, 100 * d.mean() / np.mean([C[i] for i in s]), int((d < 0).sum())

order = ['proposed', 'orig', 'orig_cand', 'nocurv', 'static', 'gibo', 'value', 'random', 'passive']
for b in ('rkhs', 'sdf'):
    R = load(b)
    for M in ((1, 2, 4) if b == 'rkhs' else (2,)):
        n = len(get(R, 'proposed', M, 'dev'))
        print("\n=== %s, M=%d (%d seeds)  mean +- std over runs" % (b, M, n))
        print("%-10s %14s %14s %9s %12s %12s %12s %10s %8s" % ('rule', 'deviation', 'active %', 'infeas %', 'e_grad', 'e_h', 'e_Q', 'speed', 'min h'))
        for m in order:
            if not get(R, m, M, 'dev'): continue
            f = lambda k: "%.3g +- %.2g" % ms(R, m, M, k)
            print("%-10s %14s %14s %9.2f %12s %12s %12s %10.2f %8.3f" % (m, f('dev'), f('active'), ms(R, m, M, 'infeas')[0], f('eg'), f('eh'), f('eH'), ms(R, m, M, 'speed')[0], min(get(R, m, M, 'min_h').values())))
        for a in ('orig', 'orig_cand'):
            for c in ('proposed', 'gibo', 'static'):
                for k, lab in (('dev', 'deviation'), ('active', 'active %')):
                    d = paired(R, a, c, M, k)
                    print("  paired %-9s - %-8s %-9s: %+8.3f [%+.3f, %+.3f]  (%+.1f%%)  lower in %d of %d runs" % (a, c, lab, d[0], d[1], d[2], d[4], d[5], d[3]))
