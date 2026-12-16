"""Two-link planar arm (no gravity) with an online-learned HOCBF (relative degree two).
Reference and nominal controller follow Alyaseen, Atanasov and Cortes (2025).

Two barriers (cfg['barrier']):
  'rkhs': a finite kernel expansion with known coefficients, hence a known RKHS norm; measurements y = h(z) + Gaussian noise.
  'sdf' : the expected smoothed distance to four discs; measurements are smoothed noisy distances (not in the RKHS: model mismatch)."""
import numpy as np, time
from gp_se import GPSE
from socp2d import solve

CFG = dict(
    m1=1.0, m2=1.0, l1=1.0, l2=1.0,                 # link masses and lengths (uniform links)
    obstacles=[(1.20, 1.85, 0.45), (2.90, -1.85, 0.45), (-2.90, 1.85, 0.45), (-1.20, -1.85, 0.45)],   # (c1, c2, radius) in joint space
    rho=0.4, sf=0.3, ell=0.6, son=0.01, B=2.0, delta=0.01,
    a1=40.0, a2=40.0, kp=25.0, kd=10.0, T=2 * np.pi, dt=1e-3, dts=0.02, M=2, rs=0.5, n0=40,
    barrier='rkhs', bar_dc=0.45, bar_lam=1e-3, bar_box=(4.05, 3.15),   # kernel expansion: centers on a grid, ridge fit of the smoothed distance
    pbar=None,                                                          # tolerance of Algorithm 1 (None: exactly M queries per sampling instant)
    # [MC] Monte Carlo additions; the defaults reproduce the advisor's runs exactly
    th0_offset=(0.0, 0.0),    # [MC] initial joint position = r(0) + th0_offset (velocity stays r'(0)); initial data drawn around it
    lam=None,                 # [MC] method 'lam': fixed lambda in [0, 1], or 'adaptive' (eq. 48; then identical to 'proposed')
    hybrid_alpha=0.5,         # [MC] method 'hybrid' (user's lambda-hybrid, manipulator.py:235-276): lam = |theta_dot| / (|theta_dot| + hybrid_alpha)
)

def arm_MC(th, om, c):
    m1, m2, l1, l2 = c['m1'], c['m2'], c['l1'], c['l2']
    lc1, lc2, I1, I2 = l1 / 2, l2 / 2, m1 * l1 ** 2 / 12, m2 * l2 ** 2 / 12
    c2, s2 = np.cos(th[1]), np.sin(th[1])
    M11 = m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * c2) + I1 + I2
    M12 = m2 * (lc2 ** 2 + l1 * lc2 * c2) + I2
    M22 = m2 * lc2 ** 2 + I2
    hh = -m2 * l1 * lc2 * s2
    M = np.array([[M11, M12], [M12, M22]])
    C = np.array([[hh * om[1], hh * (om[0] + om[1])], [-hh * om[0], 0.0]])
    return M, C

def ref(t):
    r = np.array([np.pi * np.sin(t), np.pi / 2 * np.sin(4 * t)])
    rd = np.array([np.pi * np.cos(t), 2 * np.pi * np.cos(4 * t)])
    rdd = np.array([-np.pi * np.sin(t), -8 * np.pi * np.sin(4 * t)])
    return r, rd, rdd

def sdf(th, c):
    th = np.atleast_2d(th)
    d = [np.linalg.norm(th - np.array(o[:2])[None, :], axis=1) - o[2] for o in c['obstacles']]
    return np.min(d, axis=0)

def sdf_grad(th, c):
    best, g = np.inf, None
    for o in c['obstacles']:
        dv = th - np.array(o[:2]); dn = np.linalg.norm(dv)
        if dn - o[2] < best:
            best, g = dn - o[2], dv / max(dn, 1e-12)
    return g

_GH, _GW = np.polynomial.hermite_e.hermegauss(80); _GW = _GW / _GW.sum()
def psi(t, rho):
    return rho * np.tanh(t / rho)
def h_true(th, c):          # expected smoothed measurement: the function the GP learns
    s = sdf(th, c)
    return (psi(s[:, None] + c['son'] * _GH[None, :], c['rho']) * _GW[None, :]).sum(1)
def dpsibar(s, c):          # derivative of the smoothed map
    t = (s + c['son'] * _GH) / c['rho']
    return ((1 - np.tanh(t) ** 2) * _GW).sum()

def oracle(th, om, c):
    s = sdf(th, c)[0]
    t = (s + c['son'] * _GH) / c['rho']
    d1 = ((1 - np.tanh(t) ** 2) * _GW).sum()
    d2 = ((-2 / c['rho']) * np.tanh(t) * (1 - np.tanh(t) ** 2) * _GW).sum()
    best, n, dist = np.inf, None, None
    for o in c['obstacles']:
        dv = th - np.array(o[:2]); dn = np.linalg.norm(dv)
        if dn - o[2] < best:
            best, n, dist = dn - o[2], dv / dn, dn
    hv = d2 * (om @ n) ** 2 + d1 * ((om @ om) - (om @ n) ** 2) / dist
    return h_true(th, c)[0], d1 * n, hv

# ---- barrier in the RKHS: h*(z) = sum_j a_j k(z, c_j) -------------------------------------------------------------
_RK = {}
def rkhs_barrier(c):
    """Centers, coefficients and RKHS norm sqrt(a^T K a) of the kernel expansion."""
    key = (c['sf'], c['ell'], c['bar_dc'], c['bar_lam'], tuple(c['bar_box']), c['rho'], c['son'], tuple(map(tuple, c['obstacles'])))
    if key not in _RK:
        dc = c['bar_dc']; n1, n2 = int(round(c['bar_box'][0] / dc)), int(round(c['bar_box'][1] / dc))
        C = np.array([[i * dc, j * dc] for i in range(-n1, n1 + 1) for j in range(-n2, n2 + 1)])
        K = c['sf'] ** 2 * np.exp(-((C[:, None, :] - C[None, :, :]) ** 2).sum(-1) / (2 * c['ell'] ** 2))
        a = np.linalg.solve(K + c['bar_lam'] * np.eye(len(C)), h_true(C, c))
        _RK[key] = (C, a, float(np.sqrt(a @ K @ a)))
    return _RK[key]
def hstar(Z, c):
    C, a, _ = rkhs_barrier(c); Z = np.atleast_2d(Z)
    return (c['sf'] ** 2 * np.exp(-((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1) / (2 * c['ell'] ** 2))) @ a
def hstar_all(th, om, c):
    """Value, gradient and om^T Hessian om of the kernel expansion at th (exact)."""
    C, a, _ = rkhs_barrier(c); d = th[None, :] - C; ell = c['ell']
    ka = c['sf'] ** 2 * np.exp(-(d ** 2).sum(1) / (2 * ell ** 2)) * a; vd = d @ om
    return ka.sum(), -(d * ka[:, None]).sum(0) / ell ** 2, (ka * (vd ** 2 / ell ** 4 - (om @ om) / ell ** 2)).sum()
def norm_bound(c):
    """B of Assumption 1: the exact norm rounded up for the kernel expansion, the assumed value otherwise."""
    return np.ceil(10 * rkhs_barrier(c)[2]) / 10 if c['barrier'] == 'rkhs' else c['B']
def truth(th, om, c):
    """True barrier value, gradient and second directional derivative used by the known-barrier filter and the error checks."""
    if c['barrier'] == 'rkhs':
        return hstar_all(th, om, c)
    return oracle(th, om, c)

def candidates(th, om, c, rng):
    rs = c['rs']; Z = [th.copy()]
    for rad in rs * np.array([0.15, 0.3, 0.5, 0.75, 1.0]):
        for a in np.arange(12) * (2 * np.pi / 12):
            Z.append(th + rad * np.array([np.cos(a), np.sin(a)]))
        vn = np.linalg.norm(om)
        if vn > 1e-6:
            Z.append(th + rad * om / vn); Z.append(th - rad * om / vn)
    return np.array(Z)

def run(method, seed, cfg=None, log_every=1, verbose=False):
    c = dict(CFG); c.update(cfg or {})
    rng = np.random.default_rng(seed)
    gp = GPSE(2, c['sf'], c['ell'], c['son'], cap=c['n0'] + (int(c['T'] / c['dts']) + 2) * max(c['M'], 1) + 8)
    c0, c1 = c['a1'] * c['a2'], c['a1'] + c['a2']
    gprior = 2 * c['sf'] ** 2 / c['ell'] ** 2
    Bn = norm_bound(c)
    last = dict(w=None)                                         # input w applied by the filter at the previous step (used by the rule of the earlier draft)
    if c['barrier'] == 'rkhs': measure = lambda z: hstar(z, c)[0] + c['son'] * rng.normal()
    else:                      measure = lambda z: psi(sdf(z, c)[0] + c['son'] * rng.normal(), c['rho'])
    def select(th, om, wg):
        if method == 'passive': return th.copy()
        if method == 'random':
            ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
            return th + rad * np.array([np.cos(ang), np.sin(ang)])
        Z = candidates(th, om, c, rng)
        kxz, gkxz, hkxz, vz = gp.cross(th, om, Z)
        g2 = (gkxz ** 2).sum(0)
        if method in ('orig', 'orig_cand'):
            # Rule of the earlier draft (eqs. 13-19): (1 - lam) var_h(z)/var_max + lam I_grad(z)/I_max,
            # I_grad(z) = tr(H) - tr(Sigma_{N+1}(x; z)) is the gradient information at the current position of the data set D + {z},
            # lam = V_grad / (V_grad + V_h) with V_grad = ||w applied by the filter||, V_h = c0 (coefficient of h in the HOCBF condition).
            Sg_now = gp.posterior(th, om)[4]
            Igrad = gprior - np.trace(Sg_now) + g2 / (vz + c['son'] ** 2)
            ws = last['w'] if last['w'] is not None else wg * np.ones(1)
            Vg = float(np.linalg.norm(ws)); lam = Vg / (Vg + c0)
            if method == 'orig': vmax, Imax = c['sf'] ** 2, gprior                  # prior (largest possible) values
            else:                vmax, Imax = vz.max(), Igrad.max()                 # largest value over the candidates
            return Z[int(np.argmax((1 - lam) * vz / vmax + lam * Igrad / Imax))]
        if method == 'hybrid':
            # [MC] user's lambda-hybrid (research/src/core/manipulator.py:256-271): (1 - lam) var(z)/max var + lam minmax(I_grad),
            # I_grad = tr(G^T K^-1 G) with the candidate added = const + g2/(vz + son^2); min-max removes the constant.
            vn = float(np.linalg.norm(om)); lam = vn / (vn + c['hybrid_alpha'])
            I = g2 / (vz + c['son'] ** 2); Inorm = (I - I.min()) / max(I.max() - I.min(), 1e-12)
            return Z[int(np.argmax((1 - lam) * vz / max(vz.max(), 1e-12) + lam * Inorm))]
        if method == 'lam':
            # [MC] paper eq. (47) with a lambda dial, curvature term kept. S = c0^2 sf^2 + |w|^2 tr(H) is the common scale.
            # lam = 'adaptive' gives lam = |w|^2 tr(H) / S (eq. 48), and then S(1-lam)/sf^2 = c0^2, S lam/tr(H) = |w|^2: identical to 'proposed'.
            S = c0 ** 2 * c['sf'] ** 2 + wg ** 2 * gprior
            lam = wg ** 2 * gprior / S if c['lam'] == 'adaptive' else float(c['lam'])
            num = S * ((1 - lam) * kxz ** 2 / c['sf'] ** 2 + lam * g2 / gprior) + hkxz ** 2
        elif method == 'proposed': num = c0 ** 2 * kxz ** 2 + wg ** 2 * g2 + hkxz ** 2
        elif method == 'nocurv':   num = c0 ** 2 * kxz ** 2 + wg ** 2 * g2
        elif method == 'value':    num = kxz ** 2
        elif method == 'gibo':     num = g2
        elif method == 'static':   num = 0.5 * kxz ** 2 / c['sf'] ** 2 + 0.5 * g2 / gprior
        else: raise ValueError(method)
        return Z[int(np.argmax(num / (vz + c['son'] ** 2)))]
    def bounds(th, om):
        mu, gmu, hmu, var, Sg, vh = gp.posterior(th, om); beta = gp.beta(Bn, 1.0, c['delta'])
        return mu, gmu, hmu, beta, beta * np.sqrt(var), beta * np.sqrt(max(np.trace(Sg), 0.0)), beta * np.sqrt(vh)
    r0, rd0, _ = ref(0.0)
    th, om = r0 + np.asarray(c['th0_offset'], float), rd0.copy()   # [MC] start offset (advisor: r0.copy())
    for _ in range(c['n0']):                                    # initial data around the initial state
        ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
        z = th + rad * np.array([np.cos(ang), np.sin(ang)]); gp.add(z, measure(z))
    nsteps = int(round(c['T'] / c['dt'])); ks = int(round(c['dts'] / c['dt']))
    L = {k: [] for k in ['t', 'th', 'om', 'r', 'u', 'unom', 'status', 'p', 'eh', 'eg', 'eH', 'inform', 'omega_c',
                         'h', 's', 'psi2', 'beta', 'N', 'wg', 'mu', 'gnorm', 'gtrue', 'herr', 'gerr', 'Herr']}
    nq, tim = [], []                                            # queries per sampling instant; (N, update time, solve time)
    picks = []                                                  # [MC] query points chosen by the sampling rule, in order
    # certificate of the initial condition x(0) in R from the initial data: lower bounds of psi_1 = h and psi_2 = grad h . v + a1 h
    init = None
    if method != 'oracle':
        mu, gmu, hmu, beta, eh, eg, eH = bounds(th, om); m4, P4 = gp.joint(th, om); av = np.array([c['a1'], om[0], om[1], 0.0])
        h0, g0, _ = truth(th, om, c)
        init = dict(h=h0, psi2=g0 @ om + c['a1'] * h0, lcb_h=mu - eh, lcb_psi2_sep=gmu @ om - eg * np.linalg.norm(om) + c['a1'] * (mu - eh),
                    lcb_psi2_joint=av @ m4 - beta * np.sqrt(max(av @ P4 @ av, 0.0)), beta=beta)
    t0 = time.time()
    for k in range(nsteps):
        t = k * c['dt']
        r, rd, rdd = ref(t)
        M, C = arm_MC(th, om, c)
        acc_nom = rdd - c['kd'] * (om - rd) - c['kp'] * (th - r)   # computed-torque nominal controller
        w_nom = acc_nom + c1 * om
        wg = np.linalg.norm(w_nom)
        if k % ks == 0 and c['M'] > 0 and method != 'oracle':   # sampling instant
            j = 0
            while j < c['M']:
                if c['pbar'] is not None:                       # Algorithm 1: stop when the filter is feasible and the tightening is small
                    mu, gmu, hmu, beta, eh, eg, eH = bounds(th, om)
                    feas = (hmu - eH + c0 * (mu - eh) >= 0) or (np.linalg.norm(gmu) > eg)
                    if feas and wg * eg + c0 * eh + eH <= c['pbar']: break
                z = select(th, om, wg); tu = time.perf_counter(); gp.add(z, measure(z)); tu = time.perf_counter() - tu; j += 1
                picks.append(z.copy())                          # [MC] log of the query points
                if len(tim) < 20000: tim.append((gp.N, tu, np.nan))
            nq.append(j)
        ts = time.perf_counter()                                # time of one filter evaluation: posterior and SOCP
        if method == 'oracle':
            mu, gmu, hmu = truth(th, om, c); beta = eh = eg = eH = 0.0
        else:
            mu, gmu, hmu, beta, eh, eg, eH = bounds(th, om)
        omega_c = hmu - eH + c0 * (mu - eh)
        w, status = solve(w_nom, M.T @ M, gmu, eg, omega_c); ts = time.perf_counter() - ts
        if k % 50 == 0 and method != 'oracle': tim.append((gp.N, np.nan, ts))
        if status == 2:
            w = np.zeros(2)                                     # no certified input: brake
        last['w'] = w.copy()
        acc = w - c1 * om
        u = M @ acc + C @ om; unom = M @ acc_nom + C @ om
        if k % log_every == 0:
            s = sdf(th, c)[0]; ht, gt, Ht = truth(th, om, c)
            L['t'].append(t); L['th'].append(th.copy()); L['om'].append(om.copy()); L['r'].append(r)
            L['u'].append(u); L['unom'].append(unom); L['status'].append(status)
            L['p'].append(wg * eg + c0 * eh + eH); L['eh'].append(eh); L['eg'].append(eg); L['eH'].append(eH)
            L['inform'].append(np.linalg.norm(gmu) > eg); L['omega_c'].append(omega_c)
            L['h'].append(ht); L['s'].append(s); L['psi2'].append(gt @ om + c['a1'] * ht)
            L['beta'].append(beta); L['N'].append(gp.N); L['wg'].append(wg); L['mu'].append(mu)
            L['gnorm'].append(np.linalg.norm(gmu)); L['gtrue'].append(np.linalg.norm(gt))
            L['herr'].append(abs(ht - mu)); L['gerr'].append(np.linalg.norm(gt - gmu)); L['Herr'].append(abs(Ht - hmu))
        # integrate with zero-order hold on u (RK4)
        def f(th_, om_):
            M_, C_ = arm_MC(th_, om_, c)
            return om_, np.linalg.solve(M_, u - C_ @ om_)
        h_ = c['dt']
        k1 = f(th, om); k2 = f(th + h_ / 2 * k1[0], om + h_ / 2 * k1[1])
        k3 = f(th + h_ / 2 * k2[0], om + h_ / 2 * k2[1]); k4 = f(th + h_ * k3[0], om + h_ * k3[1])
        th = th + h_ / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); om = om + h_ / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    L = {k: np.array(v) for k, v in L.items()}
    L['X'] = gp.X[:gp.N].copy(); L['runtime'] = time.time() - t0; L['cfg'] = c; L['gp'] = gp; L['B'] = Bn
    L['picks'] = np.array(picks).reshape(-1, 2)                 # [MC]
    L['nq'] = np.array(nq); L['tim'] = np.array(tim) if tim else np.zeros((0, 3)); L['init'] = init
    if verbose:
        print("%-9s seed %d: N=%d beta=%.1f  min h=%.3f  infeas=%.1f%%  active=%.1f%%  mean p=%.1f  mean eg=%.3f  dev=%.2f  (%.0fs)" % (
            method, seed, gp.N, L['beta'][-1], L['h'].min(), 100 * (L['status'] == 2).mean(), 100 * (L['status'] == 1).mean(),
            L['p'].mean(), L['eg'].mean(), np.linalg.norm(L['u'] - L['unom'], axis=1).mean(), L['runtime']))
    return L

if __name__ == '__main__':
    import sys
    for m in sys.argv[1:]:
        run(m, 0, verbose=True)
