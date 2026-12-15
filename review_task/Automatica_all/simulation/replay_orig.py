"""Rule of the earlier draft along the same fixed motion as replay.py (closed loop of the filter with the known barrier).
V_grad uses the input w applied by that filter along the motion.  usage: python3 replay_orig.py rkhs|sdf  ->  replay_orig_<barrier>.pkl"""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim import CFG, ref, sdf, psi, hstar, candidates, run, norm_bound, arm_MC
from gp_se import GPSE

def replay(args):
    method, seed, M, traj, barrier = args
    c = dict(CFG); c['M'] = M; c['barrier'] = barrier
    rng = np.random.default_rng(seed); Bn = norm_bound(c)
    gp = GPSE(2, c['sf'], c['ell'], c['son'], cap=c['n0'] + (int(c['T'] / c['dts']) + 2) * M + 8)
    c0, c1 = c['a1'] * c['a2'], c['a1'] + c['a2']; gprior = 2 * c['sf'] ** 2 / c['ell'] ** 2
    if barrier == 'rkhs': measure = lambda z: hstar(z, c)[0] + c['son'] * rng.normal()
    else:                 measure = lambda z: psi(sdf(z, c)[0] + c['son'] * rng.normal(), c['rho'])
    TH, OM, WS = traj
    th = TH[0]
    for _ in range(c['n0']):
        ang, rad = rng.uniform(0, 2 * np.pi), c['rs'] * np.sqrt(rng.uniform())
        z = th + rad * np.array([np.cos(ang), np.sin(ang)]); gp.add(z, measure(z))
    ks = int(round(c['dts'] / c['dt'])); out = {k: [] for k in ['p', 'eh', 'eg', 'eH', 'J', 'wg', 'pj']}
    for k in range(0, len(TH), 2):
        t = k * c['dt']; th, om = TH[k], OM[k]
        r, rd, rdd = ref(t); w_nom = rdd - c['kd'] * (om - rd) - c['kp'] * (th - r) + c1 * om; wg = np.linalg.norm(w_nom)
        if k % ks == 0:
            for q in range(M):
                Z = candidates(th, om, c, rng); kxz, gkxz, hkxz, vz = gp.cross(th, om, Z); g2 = (gkxz ** 2).sum(0)
                Sg_now = gp.posterior(th, om)[4]
                Igrad = gprior - np.trace(Sg_now) + g2 / (vz + c['son'] ** 2)
                Vg = float(np.linalg.norm(WS[max(k - 1, 0)])); lam = Vg / (Vg + c0)
                vmax, Imax = (c['sf'] ** 2, gprior) if method == 'orig' else (vz.max(), Igrad.max())
                z = Z[int(np.argmax((1 - lam) * vz / vmax + lam * Igrad / Imax))]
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
    L = run('oracle', 0, dict(barrier=barrier)); c = L['cfg']; c1 = c['a1'] + c['a2']
    WS = np.array([np.linalg.solve(arm_MC(th, om, c)[0], u - arm_MC(th, om, c)[1] @ om) + c1 * om for th, om, u in zip(L['th'], L['om'], L['u'])])
    traj = (L['th'], L['om'], WS)
    methods = ['orig', 'orig_cand']
    jobs = [(m, s, M, traj, barrier) for M in ((1, 2, 4) if barrier == 'rkhs' else (2,)) for s in range(10) for m in methods]
    t0 = time.time()
    with Pool(2) as pool: res = pool.map(replay, jobs)
    pickle.dump(res, open('replay_orig_%s.pkl' % barrier, 'wb'))
    print("%.0fs" % (time.time() - t0))
