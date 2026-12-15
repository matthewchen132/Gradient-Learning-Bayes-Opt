"""Fixed-motion comparison (tightening p = e_grad * ||w|| + c0 e_h + e_Q) of the rule of the earlier draft with the rules of the paper."""
import pickle, numpy as np
from scipy import stats
for b in ('rkhs', 'sdf'):
    P = pickle.load(open('replay_%s.pkl' % b, 'rb')) + pickle.load(open('replay_orig_%s.pkl' % b, 'rb'))
    for M in ((1, 2, 4) if b == 'rkhs' else (2,)):
        g = lambda m, k: {r[1]: r[3][k] for r in P if r[0] == m and r[2] == M}
        print("\n=== %s fixed motion, M=%d (10 seeds), mean +- std" % (b, M))
        print("%-10s %14s %14s %14s %14s %14s" % ('rule', 'p', 'sqrt(J)', 'e_grad', 'e_h', 'e_Q'))
        for m in ('proposed', 'orig', 'orig_cand', 'nocurv', 'static', 'gibo', 'value', 'random', 'passive'):
            if not g(m, 'p'): continue
            f = lambda k: "%7.3g+-%-5.2g" % (np.mean(list(g(m, k).values())), np.std(list(g(m, k).values()), ddof=1))
            print("%-10s %14s %14s %14s %14s %14s" % (m, f('p'), f('sqrtJ'), f('eg'), f('eh'), f('eH')))
        for a in ('orig', 'orig_cand'):
            for c in ('proposed', 'gibo'):
                A, C = g(a, 'p'), g(c, 'p'); s = sorted(set(A) & set(C)); d = np.array([A[i] - C[i] for i in s]); n = len(d)
                hw = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                print("  paired p, %-9s - %-8s: %+7.1f [%+.1f, %+.1f]  (%+.1f%%)" % (a, c, d.mean(), d.mean() - hw, d.mean() + hw, 100 * d.mean() / np.mean([C[i] for i in s])))
