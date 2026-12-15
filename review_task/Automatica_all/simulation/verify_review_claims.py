"""Checks of the referee's technical claims against the simulation of the submitted version."""
import sys; sys.path.insert(0, '.')
import numpy as np
from sim import CFG, sdf, h_true, ref, oracle, sdf_grad, dpsibar
c = CFG; sf, ell = c['sf'], c['ell']
k = lambda A, B: sf ** 2 * np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / (2 * ell ** 2))
# --- comment 2, second argument: norm bound from four function values
Z = np.array([[-3, 0], [-1, 0], [1, 0], [3, 0.]]); s = sdf(Z, c); h = h_true(Z, c); K = k(Z, Z)
print("signed distances", np.round(s, 5), " h", np.round(h, 5), " Lemma 1(iii) lower bound", np.round(c['rho'] * np.tanh(s / c['rho']) - np.sqrt(2 / np.pi) * c['son'], 4))
print("1^T K 1 = %.5f ; B >= sum(h)/sqrt(1K1) = %.4f ; minimum interpolation norm sqrt(h^T K^-1 h) = %.4f" % (K.sum(), h.sum() / np.sqrt(K.sum()), np.sqrt(h @ np.linalg.solve(K, h))))
# the same lower bound with more points of the workspace (it can only grow)
for d in (1.2, 0.9, 0.6):
    g1, g2 = np.arange(-3.6, 3.61, d), np.arange(-2.4, 2.41, d); G = np.array([[a, b] for a in g1 for b in g2]); hg = h_true(G, c)
    Kg = k(G, G) + 1e-10 * np.eye(len(G)); print("  grid spacing %.1f (%d points): interpolation norm >= %.2f" % (d, len(G), np.sqrt(hg @ np.linalg.solve(Kg, hg))))
# --- comment 2, first argument: kink at the origin along v = c/|c|
cc = np.array(c['obstacles'][0][:2]); v = cc / np.linalg.norm(cc); eps = 1e-4
hp, h0, hm = h_true(eps * v[None, :], c)[0], h_true(np.zeros((1, 2)), c)[0], h_true(-eps * v[None, :], c)[0]
print("one-sided derivatives of h at the origin along v: right %.3e, left %.3e (s at origin %.4f, m'(s) = %.3e)" % ((hp - h0) / eps, (h0 - hm) / eps, sdf(np.zeros((1, 2)), c)[0], dpsibar(sdf(np.zeros((1, 2)), c)[0], c)))
# largest kink of h along the trajectory region: jump of the gradient across the ties, |m'(s)| * |n1 - n2|
g1, g2 = np.linspace(-3.6, 3.6, 721), np.linspace(-2.4, 2.4, 481); best = 0
for a in g1[::4]:
    for b in g2[::4]:
        th = np.array([a, b]); d = sorted([(np.linalg.norm(th - np.array(o[:2])) - o[2], i) for i, o in enumerate(c['obstacles'])])
        if d[1][0] - d[0][0] < 0.02:
            n = [(th - np.array(c['obstacles'][i][:2])) / np.linalg.norm(th - np.array(c['obstacles'][i][:2])) for _, i in d[:2]]
            best = max(best, dpsibar(d[0][0], c) * np.linalg.norm(n[0] - n[1]))
print("largest gradient jump of h across a tie between nearest discs (grid search): %.3f" % best)
# --- initial state and higher-order margins of the simulated run
r0, rd0, _ = ref(0.0); hv, gv, Hv = oracle(r0, rd0, c)
print("initial position", r0, "velocity", np.round(rd0, 4), " h = %.4f, psi_2 = grad h . v + a1 h = %.3f" % (hv, gv @ rd0 + c['a1'] * hv))
