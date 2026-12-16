import pickle, numpy as np
res = pickle.load(open('results.pkl', 'rb'))
names = ['oracle', 'proposed', 'nocurv', 'gibo', 'static', 'random', 'value', 'passive']
keys = ['min_s', 'infeas', 'active', 'active_far', 'dev', 'dev_max', 'eg', 'eh', 'eH', 'p', 'speed', 'inform_near', 'beta', 'hold_h', 'hold_g', 'min_psi2']
def collect(M):
    out = {}
    for m in names:
        rs = [r['metrics'] for r in res if r['method'] == m and r['M'] == M]
        if rs: out[m] = {k: np.array([x[k] for x in rs]) for k in keys}
    return out
for M in (2, 1, 4):
    T = collect(M)
    print("\n==== M = %d ====  (mean +- std over %s runs)" % (M, {m: len(v['dev']) for m, v in T.items()}))
    print("%-9s" % "method" + "".join("%16s" % k for k in ['min_s(min)', 'infeas%', 'active%', 'act_far%', 'dev', 'e_grad', 'e_h', 'p', 'speed', 'inform%', 'beta']))
    for m, v in T.items():
        f = lambda k: "%8.3g+-%-6.2g" % (np.nanmean(v[k]), np.nanstd(v[k], ddof=1) if len(v[k]) > 1 else 0)
        print("%-9s" % m + "%16.3f" % v['min_s'].min() + "".join("%16s" % f(k) for k in ['infeas', 'active', 'active_far', 'dev', 'eg', 'eh', 'p', 'speed', 'inform_near', 'beta']))
    print("bounds hold (min over runs): value %.4f grad %.4f | min psi2 over runs %.3f | max dev_max %.0f" % (
        min(v['hold_h'].min() for m, v in T.items()), min(v['hold_g'].min() for m, v in T.items()),
        min(v['min_psi2'].min() for m, v in T.items()), max(v['dev_max'].max() for v in T.values())))
# paired comparison proposed vs others at M = 2 (same seeds)
T = collect(2)
def by_seed(m, k):
    d = {r['seed']: r['metrics'][k] for r in res if r['method'] == m and r['M'] == 2}
    return np.array([d[s] for s in sorted(d)])
print("\npaired: number of seeds (of 20) in which proposed has lower mean deviation than")
for m in ['nocurv', 'gibo', 'static', 'random', 'value', 'passive']:
    a, b = by_seed('proposed', 'dev'), by_seed(m, 'dev')
    print("  %-8s %2d   (mean diff %.3f, std of diff %.3f)" % (m, (a < b).sum(), (b - a).mean(), (b - a).std(ddof=1)))
