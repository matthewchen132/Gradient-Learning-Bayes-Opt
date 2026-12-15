import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim import run, CFG

def metrics(L):
    st, s = L['status'], L['s']; far = s > 0.8; near = (s >= 0) & (s <= CFG['rho'])
    dev = np.linalg.norm(L['u'] - L['unom'], axis=1)
    return dict(min_s=s.min(), infeas=100 * (st == 2).mean(), active=100 * (st > 0).mean(),
                active_far=100 * (st[far] > 0).mean(), dev=dev.mean(), dev_max=dev.max(),
                eg=L['eg'].mean(), eh=L['eh'].mean(), eH=L['eH'].mean(), p=L['p'].mean(),
                speed=np.linalg.norm(L['om'], axis=1).mean(),
                hold_h=(L['herr'] <= L['eh'] + 1e-12).mean(), hold_g=(L['gerr'] <= L['eg'] + 1e-12).mean(),
                inform_near=100 * L['inform'][near].mean() if near.any() else np.nan,
                beta=L['beta'][-1], N=int(L['N'][-1]), min_psi2=L['psi2'].min(), runtime=L['runtime'])

def job(args):
    method, seed, M, keep = args
    L = run(method, seed, dict(M=M))
    out = dict(method=method, seed=seed, M=M, metrics=metrics(L))
    if keep:
        ds = 5
        out['log'] = {k: L[k][::ds] for k in ['t', 'th', 'om', 'r', 'status', 'p', 'eh', 'eg', 'eH', 's', 'beta', 'wg', 'inform']}
        out['log']['dev'] = np.linalg.norm(L['u'] - L['unom'], axis=1)[::ds]
        out['X'] = L['X']
        gp = L['gp']                                   # learned lower confidence bound on a grid (for the figure)
        g1, g2 = np.linspace(-3.9, 3.9, 196), np.linspace(-2.6, 2.6, 131)
        G = np.array([[a, b] for b in g2 for a in g1])
        N = gp.N; KZ = gp.k(gp.X[:N], G); S = gp.Kinv[:N, :N] @ KZ
        mu = gp.alpha[:N] @ KZ; var = np.maximum(gp.sf ** 2 - (KZ * S).sum(0), 0)
        out['grid'] = (g1, g2, (mu - gp.beta(CFG['B'], 1.0, CFG['delta']) * np.sqrt(var)).reshape(len(g2), len(g1)))
    return out

if __name__ == '__main__':
    methods = ['proposed', 'nocurv', 'gibo', 'value', 'static', 'passive', 'random']
    jobs = [('oracle', 0, 2, True)]
    jobs += [(m, s, 2, s == 0) for s in range(20) for m in methods]
    jobs += [(m, s, M, False) for M in (1, 4) for s in range(10) for m in methods]
    t0 = time.time(); res = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            res.append(r)
            if i % 20 == 0:
                print("%d/%d done, %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
                pickle.dump(res, open('results_partial.pkl', 'wb'))
    pickle.dump(res, open('results.pkl', 'wb'))
    print("all done in %.0fs" % (time.time() - t0), flush=True)
