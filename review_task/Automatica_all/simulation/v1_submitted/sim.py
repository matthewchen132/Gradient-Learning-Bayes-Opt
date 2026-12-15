"""Two-link planar arm (no gravity) with an online-learned HOCBF (relative degree two).
Reference and nominal controller follow Alyaseen, Atanasov and Cortes (2025)."""
import numpy as np, time
from gp_se import GPSE
from socp2d import solve

CFG = dict(
    m1=1.0, m2=1.0, l1=1.0, l2=1.0,                 # link masses and lengths (uniform links)
    obstacles=[(1.20, 1.85, 0.45), (2.90, -1.85, 0.45), (-2.90, 1.85, 0.45), (-1.20, -1.85, 0.45)],   # (c1, c2, radius) in joint space
    rho=0.4, sf=0.3, ell=0.6, son=0.01, B=2.0, delta=0.01,
    a1=40.0, a2=40.0, kp=25.0, kd=10.0, T=2 * np.pi, dt=1e-3, dts=0.02, M=2, rs=0.5, n0=10,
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
    measure = lambda z: psi(sdf(z, c)[0] + c['son'] * rng.normal(), c['rho'])
    r0, rd0, _ = ref(0.0)
    th, om = r0.copy(), rd0.copy()
    for _ in range(c['n0']):                                    # initial data around the initial state
        ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
        z = th + rad * np.array([np.cos(ang), np.sin(ang)]); gp.add(z, measure(z))
    nsteps = int(round(c['T'] / c['dt'])); ks = int(round(c['dts'] / c['dt']))
    L = {k: [] for k in ['t', 'th', 'om', 'r', 'u', 'unom', 'status', 'p', 'eh', 'eg', 'eH', 'inform', 'omega_c',
                         'h', 's', 'psi2', 'beta', 'N', 'wg', 'mu', 'gnorm', 'gtrue', 'herr', 'gerr']}
    t0 = time.time()
    for k in range(nsteps):
        t = k * c['dt']
        r, rd, rdd = ref(t)
        M, C = arm_MC(th, om, c)
        acc_nom = rdd - c['kd'] * (om - rd) - c['kp'] * (th - r)   # computed-torque nominal controller
        w_nom = acc_nom + c1 * om
        wg = np.linalg.norm(w_nom)
        if k % ks == 0 and c['M'] > 0 and method != 'oracle':   # sampling instant
            for q in range(c['M']):
                if method == 'passive':
                    z = th.copy()
                elif method == 'random':
                    ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
                    z = th + rad * np.array([np.cos(ang), np.sin(ang)])
                else:
                    Z = candidates(th, om, c, rng)
                    kxz, gkxz, hkxz, vz = gp.cross(th, om, Z)
                    g2 = (gkxz ** 2).sum(0)
                    if method == 'proposed':   num = c0 ** 2 * kxz ** 2 + wg ** 2 * g2 + hkxz ** 2
                    elif method == 'nocurv':   num = c0 ** 2 * kxz ** 2 + wg ** 2 * g2
                    elif method == 'value':    num = kxz ** 2
                    elif method == 'gibo':     num = g2
                    elif method == 'static':   num = 0.5 * kxz ** 2 / c['sf'] ** 2 + 0.5 * g2 / gprior
                    else: raise ValueError(method)
                    z = Z[int(np.argmax(num / (vz + c['son'] ** 2)))]
                gp.add(z, measure(z))
        if method == 'oracle':
            mu, gmu, hmu = oracle(th, om, c); beta = eh = eg = eH = 0.0
        else:
            mu, gmu, hmu, var, Sg, vh = gp.posterior(th, om)
            beta = gp.beta(c['B'], 1.0, c['delta'])
            eh, eg, eH = beta * np.sqrt(var), beta * np.sqrt(max(np.trace(Sg), 0.0)), beta * np.sqrt(vh)
        omega_c = hmu - eH + c0 * (mu - eh)
        w, status = solve(w_nom, M.T @ M, gmu, eg, omega_c)
        if status == 2:
            w = np.zeros(2)                                     # no certified input: brake
        acc = w - c1 * om
        u = M @ acc + C @ om; unom = M @ acc_nom + C @ om
        if k % log_every == 0:
            s = sdf(th, c)[0]; ht = h_true(th, c)[0]; gt = dpsibar(s, c) * sdf_grad(th, c)
            L['t'].append(t); L['th'].append(th.copy()); L['om'].append(om.copy()); L['r'].append(r)
            L['u'].append(u); L['unom'].append(unom); L['status'].append(status)
            L['p'].append(wg * eg + c0 * eh + eH); L['eh'].append(eh); L['eg'].append(eg); L['eH'].append(eH)
            L['inform'].append(np.linalg.norm(gmu) > eg); L['omega_c'].append(omega_c)
            L['h'].append(ht); L['s'].append(s); L['psi2'].append(gt @ om + c['a1'] * ht)
            L['beta'].append(beta); L['N'].append(gp.N); L['wg'].append(wg); L['mu'].append(mu)
            L['gnorm'].append(np.linalg.norm(gmu)); L['gtrue'].append(np.linalg.norm(gt))
            L['herr'].append(abs(ht - mu)); L['gerr'].append(np.linalg.norm(gt - gmu))
        # integrate with zero-order hold on u (RK4)
        def f(th_, om_):
            M_, C_ = arm_MC(th_, om_, c)
            return om_, np.linalg.solve(M_, u - C_ @ om_)
        h_ = c['dt']
        k1 = f(th, om); k2 = f(th + h_ / 2 * k1[0], om + h_ / 2 * k1[1])
        k3 = f(th + h_ / 2 * k2[0], om + h_ / 2 * k2[1]); k4 = f(th + h_ * k3[0], om + h_ * k3[1])
        th = th + h_ / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); om = om + h_ / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    L = {k: np.array(v) for k, v in L.items()}
    L['X'] = gp.X[:gp.N].copy(); L['runtime'] = time.time() - t0; L['cfg'] = c; L['gp'] = gp
    if verbose:
        print("%-9s seed %d: N=%d beta=%.1f  min s=%.3f  infeas=%.1f%%  active=%.1f%%  mean p=%.1f  mean eg=%.3f  dev=%.2f  (%.0fs)" % (
            method, seed, gp.N, L['beta'][-1], L['s'].min(), 100 * (L['status'] == 2).mean(), 100 * (L['status'] == 1).mean(),
            L['p'].mean(), L['eg'].mean(), np.linalg.norm(L['u'] - L['unom'], axis=1).mean(), L['runtime']))
    return L

if __name__ == '__main__':
    import sys
    for m in sys.argv[1:]:
        run(m, 0, verbose=True)
