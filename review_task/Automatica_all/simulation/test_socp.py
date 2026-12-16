import numpy as np, clarabel, time
from scipy import sparse
from socp2d import solve
rng = np.random.default_rng(0)
def ref(wn, Q, m, e, c):
    P = sparse.csc_matrix(2 * Q); q = -2 * Q @ wn
    A = sparse.csc_matrix(-np.vstack([m[None, :], e * np.eye(2)])); b = np.array([c, 0.0, 0.0])
    st = clarabel.DefaultSettings(); st.verbose = False
    s = clarabel.DefaultSolver(P, q, A, b, [clarabel.SecondOrderConeT(3)], st).solve()
    return np.array(s.x), str(s.status)
worst = 0; nact = 0; ninf = 0; t0 = time.time(); tt = 0
for i in range(3000):
    Mm = rng.normal(size=(2, 2)); Q = Mm.T @ Mm + 0.05 * np.eye(2)
    wn = rng.normal(size=2) * rng.uniform(0.1, 30); m = rng.normal(size=2) * rng.uniform(0, 2); e = rng.uniform(0, 2); c = rng.normal() * 20
    t1 = time.time(); w, s = solve(wn, Q, m, e, c); tt += time.time() - t1
    if s == 2:
        ninf += 1; _, st = ref(wn, Q, m, e, c); assert 'Infeasible' in st, st; continue
    if s == 1:
        nact += 1; wr, st = ref(wn, Q, m, e, c)
        if 'Solved' not in st: continue
        Jm = (w - wn) @ Q @ (w - wn); Jr = (wr - wn) @ Q @ (wr - wn)
        worst = max(worst, (Jm - Jr) / max(Jr, 1e-9))
        assert m @ w - e * np.linalg.norm(w) + c > -1e-7
print("active %d, infeasible %d, worst relative cost gap vs Clarabel: %.2e, mean time %.0f us" % (nact, ninf, worst, 1e6 * tt / 3000))
