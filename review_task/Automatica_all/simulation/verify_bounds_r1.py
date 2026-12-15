import numpy as np
rng = np.random.default_rng(0)

# ---------- 1. Theorem 1: deterministic inequality, finite-dim feature kernel ----------
def feat(x, W, b):            # x: (n,), returns phi (D,), dphi (n, D)
    z = W @ x + b
    D = len(b)
    phi = np.sqrt(2.0 / D) * np.cos(z)
    dphi = (-np.sqrt(2.0 / D) * np.sin(z))[None, :] * W.T   # (n, D)
    return phi, dphi

worst_val, worst_grad, worst_id = 0.0, 0.0, 0.0
for trial in range(300):
    n, D, N = 2, 60, rng.integers(1, 40)
    W = rng.normal(size=(D, n)) * 1.5; b = rng.uniform(0, 2*np.pi, D)
    B = 2.0
    theta = rng.normal(size=D); theta *= B / np.linalg.norm(theta)
    X = rng.uniform(-1, 1, size=(N, n))
    if trial % 3 == 0 and N > 3:  X[1] = X[0]; X[2] = X[0]   # repeated points -> singular K
    Phi = np.array([feat(x, W, b)[0] for x in X])            # (N, D)
    son = 0.05 + rng.uniform(0, 0.5)
    eps = rng.normal(size=N) * rng.uniform(0.01, 1.0)
    y = Phi @ theta + eps
    K = Phi @ Phi.T; Ks = K + son**2 * np.eye(N)
    V = Phi.T @ Phi + son**2 * np.eye(D); Vi = np.linalg.inv(V)
    S = Phi.T @ eps; Snorm = np.sqrt(S @ Vi @ S)
    for _ in range(5):
        x = rng.uniform(-1.5, 1.5, size=n)
        phi, dphi = feat(x, W, b)
        kx = Phi @ phi; dk = dphi @ Phi.T                    # (n, N)
        mu = kx @ np.linalg.solve(Ks, y); dmu = dk @ np.linalg.solve(Ks, y)
        var = phi @ phi - kx @ np.linalg.solve(Ks, kx)
        Sig = dphi @ dphi.T - dk @ np.linalg.solve(Ks, dk.T)
        # identity: Sigma = son^2 dphi V^-1 dphi^T
        worst_id = max(worst_id, np.abs(Sig - son**2 * dphi @ Vi @ dphi.T).max(),
                       abs(var - son**2 * phi @ Vi @ phi))
        beta = B + Snorm / son
        worst_val = max(worst_val, abs(theta @ phi - mu) / (beta * np.sqrt(var)))
        worst_grad = max(worst_grad, np.linalg.norm(dphi @ theta - dmu) / (beta * np.sqrt(np.trace(Sig))))
print("1. identity error:", worst_id, "| max ratio value:", worst_val, "| max ratio grad:", worst_grad, "(both must be <= 1)")

# ---------- 2. SE kernel truncation term ----------
s = np.logspace(-6, 3, 20000)
g = 1 - 2*np.exp(-s/2) + (1 - np.exp(-2*s)) / (2*s)
print("2. min g:", g.min(), "| max g/((5/12)s^2):", (g / (5/12*s**2)).max(), "| sup g:", g.max())

# ---------- SE-kernel GP utilities ----------
def k_se(A, Bm, sf, ell):
    d2 = ((A[:, None, :] - Bm[None, :, :])**2).sum(-1)
    return sf**2 * np.exp(-d2 / (2*ell**2))
def dk_se(x, Z, sf, ell):     # gradient wrt x of k(x, z_i): (n, N)
    kz = k_se(x[None], Z, sf, ell)[0]
    return (-(x[None, :] - Z) / ell**2 * kz[:, None]).T
def post(x, Z, sf, ell, son):
    n = len(x)
    if len(Z) == 0:
        return sf**2, sf**2 / ell**2 * np.eye(n)
    Ks = k_se(Z, Z, sf, ell) + son**2 * np.eye(len(Z))
    kx = k_se(x[None], Z, sf, ell)[0]; dk = dk_se(x, Z, sf, ell)
    return sf**2 - kx @ np.linalg.solve(Ks, kx), sf**2/ell**2*np.eye(n) - dk @ np.linalg.solve(Ks, dk.T)
def post_cross(x, z, Z, sf, ell, son):   # posterior cov of (h(x), grad h(x)) with h(z), and var at z
    kxz = k_se(x[None], z[None], sf, ell)[0, 0]; dkxz = dk_se(x, z[None], sf, ell)[:, 0]
    vz = sf**2
    if len(Z):
        Ks = k_se(Z, Z, sf, ell) + son**2 * np.eye(len(Z))
        kx = k_se(x[None], Z, sf, ell)[0]; kz = k_se(z[None], Z, sf, ell)[0]; dk = dk_se(x, Z, sf, ell)
        sol = np.linalg.solve(Ks, kz)
        kxz -= kx @ sol; dkxz = dkxz - dk @ sol; vz -= kz @ sol
    return kxz, dkxz, vz

def tau2_se(eta, sf, ell, n):
    s_ = eta**2 / ell**2
    return n * sf**2/ell**2 * (1 - 2*np.exp(-s_/2) + (1 - np.exp(-2*s_)) / (2*s_))

# ---------- 3. rank-one look-ahead formulas ----------
err = 0.0
for trial in range(50):
    n = 2; sf, ell, son = 1.3, 0.7, 0.2
    Z = rng.uniform(-1, 1, size=(rng.integers(0, 15), n)); x = rng.uniform(-1, 1, n); z = rng.uniform(-1, 1, n)
    v0, S0 = post(x, Z, sf, ell, son)
    kxz, dkxz, vz = post_cross(x, z, Z, sf, ell, son)
    v1, S1 = post(x, np.vstack([Z, z[None]]) if len(Z) else z[None], sf, ell, son)
    err = max(err, abs(v1 - (v0 - kxz**2/(vz+son**2))), np.abs(S1 - (S0 - np.outer(dkxz, dkxz)/(vz+son**2))).max())
print("3. look-ahead formula error:", err)

# ---------- 4. greedy acquisition bound ----------
def run_greedy(n, sf, ell, son, wh, wg, Z0, x, cand, K):
    Z = Z0.copy(); Js = []
    for k in range(K):
        best, bz = -1, None
        for z in cand:
            kxz, dkxz, vz = post_cross(x, z, Z, sf, ell, son)
            a = (wh**2 * kxz**2 + wg**2 * dkxz @ dkxz) / (vz + son**2)
            if a > best: best, bz = a, z
        Z = np.vstack([Z, bz[None]]) if len(Z) else bz[None]
        v, S = post(x, Z, sf, ell, son)
        Js.append(wh**2 * v + wg**2 * np.trace(S))
    return np.array(Js)

viol = 0.0; ratios = []
for trial in range(12):
    n = 2; sf = rng.uniform(0.5, 2); ell = rng.uniform(0.3, 1.5); son = rng.uniform(0.02, 0.5)
    wh = rng.uniform(0, 2); wg = rng.uniform(0.05, 3)
    x = rng.uniform(-0.5, 0.5, n); Z0 = rng.uniform(-1.5, 1.5, size=(rng.integers(0, 12), n))
    etas = [0.15*ell, 0.4*ell, 0.8*ell]
    cand = [x.copy()]
    for eta in etas:
        for a in range(n):
            e = np.zeros(n); e[a] = eta; cand += [x + e, x - e]
    cand += list(x + rng.uniform(-ell, ell, size=(15, n)))   # extra candidates
    K = 60
    Js = run_greedy(n, sf, ell, son, wh, wg, Z0, x, cand, K)
    ks = np.arange(1, K+1)
    for eta in etas:
        bound = 4*np.maximum(wg**2 * tau2_se(eta, sf, ell, n), (sf**2+son**2)*(wh + n*wg/eta)**2/ks)
        viol = max(viol, (Js / bound).max()); ratios.append((Js / bound).max())
print("4. greedy: max J_k / bound over trials:", viol, "(must be <= 1); typical:", np.round(ratios[:6], 3))

# ---------- 5. first query location for SE kernel (N = 0) ----------
sf, ell, son = 1.0, 0.8, 0.1
for wh, wg in [(1.0, 0.3), (1.0, 0.8), (1.0, 2.0), (0.2, 3.0)]:
    d = np.linspace(0, 3*ell, 200001)
    a = sf**4*np.exp(-d**2/ell**2)*(wh**2 + wg**2*d**2/ell**4)/(sf**2+son**2)
    dstar = ell*np.sqrt(max(0.0, 1 - (wh*ell/wg)**2))
    print("5. wh=%.1f wg=%.1f  numeric argmax d=%.4f  formula d*=%.4f" % (wh, wg, d[a.argmax()], dstar))

# ---------- 6. feasibility proposition ----------
bad = 0
for trial in range(20000):
    n = 2; m = rng.normal(size=n)*rng.uniform(0, 2); e = rng.uniform(0, 2); al = rng.normal()
    # sup over v of F(v) = m.v - e|v| + al  via sampling directions & radii
    th = np.linspace(0, 2*np.pi, 181); r = np.concatenate([[0], np.logspace(-3, 4, 60)])
    Vv = np.stack([np.outer(r, np.cos(th)).ravel(), np.outer(r, np.sin(th)).ravel()], 1)
    F = Vv @ m - e*np.linalg.norm(Vv, axis=1) + al
    feas_num = F.max() >= 0
    feas_thm = (np.linalg.norm(m) > e) or (al >= 0)
    if feas_num != feas_thm and abs(np.linalg.norm(m) - e) > 1e-2 and abs(al) > 1e-6: bad += 1
    if np.linalg.norm(m) < e and al >= 0:   # speed bound in case (ii)
        vmax = np.linalg.norm(Vv[F >= 0], axis=1).max()
        if vmax > al/(e - np.linalg.norm(m)) * (1 + 1e-6) + 1e-9: bad += 1
print("6. feasibility mismatches:", bad)
