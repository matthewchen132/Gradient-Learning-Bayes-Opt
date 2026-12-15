import numpy as np, sympy as sp
from gp_se import GPSE
rng = np.random.default_rng(1)

# ---- A. structure of the HOCBF condition for linear class-K functions (r = 2, 3), n = 1 -------
x1, x2, x3, x4, a1, a2, a3 = sp.symbols('x1 x2 x3 x4 a1 a2 a3')
h = sp.Function('h')
def ddt(e, chain):                      # time derivative along x1' = x2, x2' = x3, ...
    return sum(sp.diff(e, s) * ds for s, ds in chain)
# r = 2
ch = [(x1, x2), (x2, x3)]
psi1 = h(x1); psi2 = ddt(psi1, ch) + a1 * psi1; lhs = ddt(psi2, ch) + a2 * psi2
c0, c1 = a1 * a2, a1 + a2
rhs = sp.diff(h(x1), x1) * (x3 + c1 * x2) + sp.diff(h(x1), x1, 2) * x2 ** 2 + c0 * h(x1)
print("A. r=2 identity:", sp.simplify(sp.expand(lhs - rhs)) == 0)
# r = 3
ch = [(x1, x2), (x2, x3), (x3, x4)]
psi2 = ddt(psi1, ch) + a1 * psi1; psi3 = ddt(psi2, ch) + a2 * psi2; lhs = ddt(psi3, ch) + a3 * psi3
c0, c1, c2 = a1 * a2 * a3, a1 * a2 + a1 * a3 + a2 * a3, a1 + a2 + a3
H = c2 * sp.diff(h(x1), x1, 2) * x2 ** 2 + sp.diff(h(x1), x1, 3) * x2 ** 3 + 3 * sp.diff(h(x1), x1, 2) * x2 * x3
rhs = sp.diff(h(x1), x1) * (x4 + c2 * x3 + c1 * x2) + H + c0 * h(x1)
print("A. r=3 identity:", sp.simplify(sp.expand(lhs - rhs)) == 0)

# ---- B. SE-kernel formulas for the second directional derivative ------------------------------
gp = GPSE(2, 1.3, 0.7, 0.2)
x = rng.normal(size=2); z = rng.normal(size=2); v = rng.normal(size=2)
kf = lambda t: gp.k((x + t * v)[None], z[None])[0, 0]
e = 1e-3
fd2 = (kf(e) - 2 * kf(0) + kf(-e)) / e ** 2
print("B. D_v^2 k: formula %.8f  finite diff %.8f" % (gp.feats(x, v, z[None])[2][0], fd2))
# prior variance of v^T hess h v = 3 sf^2 |v|^4 / ell^4: mixed 4th derivative by finite differences
kk = lambda s, t: gp.k((x + s * v)[None], (x + t * v)[None])[0, 0]
e = 2e-2
D = lambda s: (kk(s, e) - 2 * kk(s, 0) + kk(s, -e)) / e ** 2
fd4 = (D(e) - 2 * D(0) + D(-e)) / e ** 2
print("B. prior var: formula %.5f  finite diff %.5f" % (3 * gp.sf ** 2 * (v @ v) ** 2 / gp.ell ** 4, fd4))

# posterior / look-ahead consistency: posterior after adding z equals rank-one formula
errs = []
for trial in range(30):
    gp = GPSE(2, 1.1, 0.6, 0.15)
    for _ in range(rng.integers(0, 12)):
        gp.add(rng.uniform(-1, 1, 2), rng.normal())
    x = rng.uniform(-1, 1, 2); v = rng.normal(size=2); z = rng.uniform(-1, 1, 2)
    mu, gmu, hmu, var, Sg, vh = gp.posterior(x, v)
    kxz, gkxz, hkxz, vz = gp.cross(x, v, z[None])
    den = vz[0] + gp.son ** 2
    gp.add(z, 0.0)
    _, _, _, var1, Sg1, vh1 = gp.posterior(x, v)
    errs += [abs(var1 - (var - kxz[0] ** 2 / den)), abs(np.trace(Sg1) - (np.trace(Sg) - gkxz[:, 0] @ gkxz[:, 0] / den)),
             abs(vh1 - (vh - hkxz[0] ** 2 / den))]
print("B. look-ahead errors (value, gradient, curvature): max %.2e" % max(errs))

# ---- C. query bound for r = 2 (three targets) --------------------------------------------------
def tau_grad2(eta, sf, ell, n):
    s = eta ** 2 / ell ** 2
    return n * sf ** 2 / ell ** 2 * (1 - 2 * np.exp(-s / 2) + (1 - np.exp(-2 * s)) / (2 * s))
def tau_curv2(eta, sf, ell):            # truncation of the second central difference, unit direction
    kap = lambda t: sf ** 2 * np.exp(-t ** 2 / (2 * ell ** 2))
    kap2 = lambda t: kap(t) * (t ** 2 / ell ** 4 - 1 / ell ** 2)
    return 3 * sf ** 2 / ell ** 4 - 2 * (2 * kap2(eta) - 2 * kap2(0)) / eta ** 2 + (6 * kap(0) - 8 * kap(eta) + 2 * kap(2 * eta)) / eta ** 4

worst = 0; ratios = []
for trial in range(10):
    n = 2; sf = rng.uniform(0.3, 1.5); ell = rng.uniform(0.4, 1.2); son = rng.uniform(0.02, 0.3)
    gp = GPSE(n, sf, ell, son)
    for _ in range(rng.integers(0, 10)):
        gp.add(rng.uniform(-1.5, 1.5, n), rng.normal())
    x = rng.uniform(-0.5, 0.5, n); v = rng.normal(size=n) * rng.uniform(0.2, 3); vhat = v / np.linalg.norm(v)
    wh = rng.uniform(0, 30); wg = rng.uniform(0.1, 10)
    etas = [0.2 * ell, 0.5 * ell]
    cand = [x.copy()]
    for eta in etas:
        for a in range(n):
            ea = np.zeros(n); ea[a] = eta; cand += [x + ea, x - ea]
        cand += [x + eta * vhat, x - eta * vhat]
    cand += list(x + rng.uniform(-ell, ell, size=(20, n)))
    Z = np.array(cand); Q = 60; Js = []
    for q in range(Q):
        kxz, gkxz, hkxz, vz = gp.cross(x, v, Z)
        a = (wh ** 2 * kxz ** 2 + wg ** 2 * (gkxz ** 2).sum(0) + hkxz ** 2) / (vz + son ** 2)
        gp.add(Z[a.argmax()], 0.0)
        _, _, _, var, Sg, vh = gp.posterior(x, v)
        Js.append(wh ** 2 * var + wg ** 2 * np.trace(Sg) + vh)
    Js = np.array(Js); qs = np.arange(1, Q + 1); vv = v @ v
    for eta in etas:
        T2 = wg ** 2 * tau_grad2(eta, sf, ell, n) + vv ** 2 * tau_curv2(eta, sf, ell)
        theta = (sf ** 2 + son ** 2) * (wh + n * wg / eta + 4 * vv / eta ** 2) ** 2
        r = (Js / (4 * np.maximum(T2, theta / qs))).max(); worst = max(worst, r); ratios.append(r)
print("C. r=2 greedy: max J/bound = %.3f (must be <= 1); samples:" % worst, np.round(ratios[:6], 3))
eta = 0.05; print("C. curvature truncation tau_2^2/eta^4 at small eta: %.4f (expected 105/144 = %.4f, sf=ell=1)" % (tau_curv2(eta, 1, 1) / eta ** 4, 105 / 144))

# ---- D. smoothed measurements: odd map, Gaussian noise ---------------------------------------
rho, son = 0.4, 0.05
psi = lambda t: rho * np.tanh(t / rho)
g, wq = np.polynomial.hermite_e.hermegauss(200); wq = wq / wq.sum()
psibar = lambda t: (psi(t + son * g) * wq).sum()
ts = np.linspace(-1.5, 1.5, 301)
pb = np.array([psibar(t) for t in ts])
print("D. psibar odd: %.2e | increasing: %s | max |psibar - psi| = %.5f <= sqrt(2/pi)*son*L = %.5f"
      % (abs(pb + pb[::-1]).max(), bool((np.diff(pb) > 0).all()), abs(pb - psi(ts)).max(), np.sqrt(2 / np.pi) * son))
# sub-Gaussian MGF bound for eta = psi(t + eps) - psibar(t), constant L*son with L = 1
worst = -np.inf
for t in [-1, -0.3, 0, 0.1, 0.5, 1.2]:
    for s in np.linspace(-200, 200, 81):
        mgf = (np.exp(s * (psi(t + son * g) - psibar(t))) * wq).sum()
        worst = max(worst, np.log(mgf) - s ** 2 * son ** 2 / 2)
print("D. max over (t,s) of log MGF - s^2 son^2/2 = %.2e (must be <= 0)" % worst)
