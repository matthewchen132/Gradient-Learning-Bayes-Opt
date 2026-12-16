"""Closed-loop runs of all sampling rules. usage: python3 batch.py rkhs|sdf"""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim import run, CFG, norm_bound

def metrics(L):
    st, h = L['status'], L['h']; far = h > 0.35; near = (h >= 0) & (h <= 0.3)
    dev = np.linalg.norm(L['u'] - L['unom'], axis=1); om_ok = L['omega_c'] >= 0; inf = L['inform'].astype(bool); tim = L['tim']
    tu = tim[~np.isnan(tim[:, 1])] if len(tim) else np.zeros((0, 3)); ts = tim[~np.isnan(tim[:, 2])] if len(tim) else np.zeros((0, 3))
    mm = lambda a, lo, hi, col: float(a[(a[:, 0] >= lo) & (a[:, 0] < hi), col].mean()) if len(a) and ((a[:, 0] >= lo) & (a[:, 0] < hi)).any() else np.nan
    return dict(min_h=h.min(), min_s=L['s'].min(), infeas=100 * (st == 2).mean(), active=100 * (st > 0).mean(),
                active_far=100 * (st[far] > 0).mean(), dev=dev.mean(), dev_max=dev.max(), torque_max=np.linalg.norm(L['u'], axis=1).max(),
                eg=L['eg'].mean(), eh=L['eh'].mean(), eH=L['eH'].mean(), p=L['p'].mean(),
                speed=np.linalg.norm(L['om'], axis=1).mean(),
                hold_h=(L['herr'] <= L['eh'] + 1e-12).mean(), hold_g=(L['gerr'] <= L['eg'] + 1e-12).mean(), hold_H=(L['Herr'] <= L['eH'] + 1e-9).mean(),
                inform_near=100 * inf[near].mean() if near.any() else np.nan,
                br_omega=100 * om_ok.mean(), br_grad=100 * (~om_ok & inf).mean(), br_none=100 * (~om_ok & ~inf).mean(),
                beta=L['beta'][-1], N=int(L['N'][-1]), min_psi2=L['psi2'].min(), runtime=L['runtime'], B=L['B'],
                nq=float(L['nq'].mean()) if len(L['nq']) else 0.0, init=L['init'],
                t_upd_lo=mm(tu, 0, 150, 1), t_upd_hi=mm(tu, 500, 1e9, 1), t_fil_lo=mm(ts, 0, 150, 2), t_fil_hi=mm(ts, 500, 1e9, 2))

def job(args):
    method, seed, M, keep, extra = args
    cfg = dict(M=M); cfg.update(extra)
    L = run(method, seed, cfg)
    out = dict(method=method, seed=seed, M=M, extra=extra, metrics=metrics(L))
    if keep:
        ds = 5
        out['log'] = {k: L[k][::ds] for k in ['t', 'th', 'om', 'r', 'status', 'p', 'eh', 'eg', 'eH', 's', 'h', 'beta', 'wg', 'inform', 'omega_c']}
        out['log']['dev'] = np.linalg.norm(L['u'] - L['unom'], axis=1)[::ds]
        out['X'] = L['X']
        gp = L['gp']                                   # learned lower confidence bound on a grid (for the figure)
        g1, g2 = np.linspace(-3.9, 3.9, 196), np.linspace(-2.6, 2.6, 131)
        G = np.array([[a, b] for b in g2 for a in g1])
        N = gp.N; KZ = gp.k(gp.X[:N], G); S = gp.Kinv[:N, :N] @ KZ
        mu = gp.alpha[:N] @ KZ; var = np.maximum(gp.sf ** 2 - (KZ * S).sum(0), 0)
        out['grid'] = (g1, g2, (mu - gp.beta(L['B'], 1.0, L['cfg']['delta']) * np.sqrt(var)).reshape(len(g2), len(g1)))
    return out

if __name__ == '__main__':
    barrier = sys.argv[1]; ex = dict(barrier=barrier)
    methods = ['proposed', 'nocurv', 'gibo', 'value', 'static', 'passive', 'random']
    jobs = [('oracle', 0, 2, True, ex)]
    jobs += [(m, s, 2, s == 0, ex) for s in range(20) for m in methods]
    if barrier == 'rkhs':
        jobs += [(m, s, M, False, ex) for M in (1, 4) for s in range(10) for m in methods]
        jobs += [('proposed', s, 4, False, dict(barrier=barrier, pbar=pb)) for pb in (300.0, 450.0) for s in range(10)]   # Algorithm 1 with early stopping
    t0 = time.time(); res = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            res.append(r)
            if i % 20 == 0:
                print("%d/%d done, %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
                pickle.dump(res, open('results_%s_partial.pkl' % barrier, 'wb'))
    pickle.dump(res, open('results_%s.pkl' % barrier, 'wb'))
    print("all done in %.0fs" % (time.time() - t0), flush=True)
