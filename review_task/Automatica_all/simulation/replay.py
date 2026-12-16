"""Sampling rules compared along one fixed motion (the closed loop of the filter with the known barrier).
Also evaluates, for the same data, the joint tightening beta * sigma_L of the complete functional
L h = w^T grad h + Q h + c0 h at the nominal input.  usage: python3 replay.py rkhs|sdf"""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim import CFG, ref, sdf, psi, hstar, candidates, run, norm_bound
from gp_se import GPSE

def replay(args):
    method, seed, M, traj, barrier = args
    c = dict(CFG); c['M'] = M; c['barrier'] = barrier
    rng = np.random.default_rng(seed); Bn = norm_bound(c)
    gp = GPSE(2, c['sf'], c['ell'], c['son'], cap=c['n0'] + (int(c['T'] / c['dts']) + 2) * M + 8)
    c0, c1 = c['a1'] * c['a2'], c['a1'] + c['a2']; gprior = 2 * c['sf'] ** 2 / c['ell'] ** 2
    if barrier == 'rkhs': measure = lambda z: hstar(z, c)[0] + c['son'] * rng.normal()
    else:                 measure = lambda z: psi(sdf(z, c)[0] + c['son'] * rng.normal(), c['rho'])
    TH, OM = traj
    th = TH[0]
    for _ in range(c['n0']):
        ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
        z = th + rad * np.array([np.cos(ang), np.sin(ang)]); gp.add(z, measure(z))
    ks = int(round(c['dts'] / c['dt'])); out = {k: [] for k in ['p', 'eh', 'eg', 'eH', 'J', 'wg', 'pj']}
    for k in range(0, len(TH), 2):                       # evaluate every 2 ms
        t = k * c['dt']; th, om = TH[k], OM[k]
        r, rd, rdd = ref(t); w_nom = rdd - c['kd'] * (om - rd) - c['kp'] * (th - r) + c1 * om; wg = np.linalg.norm(w_nom)
        if k % ks == 0:
            for q in range(M):
                if method == 'passive': z = th.copy()
                elif method == 'random':
                    ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform()); z = th + rad * np.array([np.cos(ang), np.sin(ang)])
                else:
                    Z = candidates(th, om, c, rng); kxz, gkxz, hkxz, vz = gp.cross(th, om, Z); g2 = (gkxz ** 2).sum(0)
                    num = {'proposed': c0 ** 2 * kxz ** 2 + wg ** 2 * g2 + hkxz ** 2, 'nocurv': c0 ** 2 * kxz ** 2 + wg ** 2 * g2,
                           'value': kxz ** 2, 'gibo': g2, 'static': 0.5 * kxz ** 2 / c['sf'] ** 2 + 0.5 * g2 / gprior}[method]
                    z = Z[int(np.argmax(num / (vz + c['son'] ** 2)))]
                gp.add(z, measure(z))
        mu, gmu, hmu, var, Sg, vh = gp.posterior(th, om); beta = gp.beta(Bn, 1.0, c['delta'])
        sg = np.sqrt(max(np.trace(Sg), 0))
        _, P4 = gp.joint(th, om); a = np.array([c0, w_nom[0], w_nom[1], 1.0])
        out['eh'].append(beta * np.sqrt(var)); out['eg'].append(beta * sg); out['eH'].append(beta * np.sqrt(vh))
        out['p'].append(beta * (wg * sg + c0 * np.sqrt(var) + np.sqrt(vh))); out['J'].append(c0 ** 2 * var + wg ** 2 * sg ** 2 + vh); out['wg'].append(wg)
        out['pj'].append(beta * np.sqrt(max(a @ P4 @ a, 0.0)))
    ratio = float(np.mean(np.array(out['pj']) / np.array(out['p'])))
    return method, seed, M, {k: float(np.mean(v)) for k, v in out.items()} | {'beta': beta, 'sqrtJ': float(np.mean(np.sqrt(out['J']))), 'ratio': ratio}

if __name__ == '__main__':
    barrier = sys.argv[1]
    L = run('oracle', 0, dict(barrier=barrier)); traj = (L['th'], L['om'])
    methods = ['proposed', 'nocurv', 'gibo', 'static', 'random', 'value', 'passive']
    jobs = [(m, s, M, traj, barrier) for M in ((1, 2, 4) if barrier == 'rkhs' else (2,)) for s in range(10) for m in methods]
    t0 = time.time()
    with Pool(2) as pool: res = pool.map(replay, jobs)
    pickle.dump(res, open('replay_%s.pkl' % barrier, 'wb'))
    for M in sorted(set(j[2] for j in jobs)):
        print("\nM = %d (fixed motion; mean +- std over 10 runs)" % M)
        print("%-9s %14s %14s %14s %14s %14s %14s %7s %6s" % ('rule', 'p', 'p joint', 'sqrt(J)', 'e_grad', 'e_h', 'e_Q', 'ratio', 'beta'))
        for m in methods:
            rs = [r[3] for r in res if r[0] == m and r[2] == M]
            f = lambda k: "%7.3g+-%-5.2g" % (np.mean([x[k] for x in rs]), np.std([x[k] for x in rs], ddof=1))
            print("%-9s %14s %14s %14s %14s %14s %14s %7.3f %6.1f" % (m, f('p'), f('pj'), f('sqrtJ'), f('eg'), f('eh'), f('eH'), np.mean([x['ratio'] for x in rs]), np.mean([x['beta'] for x in rs])))
    print("%.0fs" % (time.time() - t0))
