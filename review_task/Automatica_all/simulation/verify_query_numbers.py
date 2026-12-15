"""Size of the sufficient numbers of queries (tightening bound (54) and the feasibility corollary) in the example of Section 7.2."""
import sys; sys.path.insert(0, ".")
import pickle, numpy as np, sim
c = dict(sim.CFG); c0 = c['a1'] * c['a2']; sf, ell, son, n, rs = c['sf'], c['ell'], c['son'], 2, c['rs']
R = pickle.load(open('results_rkhs.pkl', 'rb'))
r = next(x for x in R if x['method'] == 'proposed' and x['seed'] == 0 and x['M'] == 2 and 'log' in x); L = r['log']; beta = float(L['beta'][-1])
qi, qii, qp = [], [], []
for th, om, wg in zip(L['th'][::10], L['om'][::10], L['wg'][::10]):
    h, g, Q = sim.hstar_all(th, om, c); m = Q + c0 * h; v2 = om @ om
    A = sf * np.sqrt(5 * n * wg ** 2 / (12 * ell ** 6) + 35 * v2 ** 2 / (48 * ell ** 8))        # tau_bar <= A * eta^2 (SE kernel)
    Theta = lambda eta: (sf ** 2 + son ** 2) * (c0 + n * wg / eta + 4 * v2 / eta ** 2) ** 2
    if m > 0:
        eta = min(rs, np.sqrt(m / (4 * np.sqrt(3) * beta * A))); qi.append(48 * beta ** 2 * Theta(eta) / m ** 2)
    gn = np.linalg.norm(g)
    if wg * gn > 0:
        eta = min(rs, 0.999 * np.sqrt(wg * gn / (4 * beta * A))); qii.append(16 * beta ** 2 * Theta(eta) / (wg * gn) ** 2)
    pbar = 300.0; eta = min(rs, np.sqrt(pbar / (2 * np.sqrt(3) * beta * A))); qp.append(12 * beta ** 2 * Theta(eta) / pbar ** 2)
f = lambda a: "median %.2e, min %.2e, max %.2e (n=%d)" % (np.median(a), np.min(a), np.max(a), len(a))
print("beta_bar = %.1f" % beta)
print("case (i), through the value margin m(x):", f(qi))
print("case (ii), through the gradient:        ", f(qii))
print("tightening below 300, eq. (54):          ", f(qp))
print("queries actually used: 2 per sampling instant, %d in total over the run" % (r['metrics']['N'] - 40))
