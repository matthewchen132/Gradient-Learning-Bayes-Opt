"""Minimum-deviation filter in the plane:  min (w-wn)^T Q (w-wn)  s.t.  m^T w - e |w| + c >= 0."""
import numpy as np

_PHI = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
_D = np.stack([np.cos(_PHI), np.sin(_PHI)], 1)


def solve(wn, Q, m, e, c):
    """Returns (w, status): status 0 = nominal kept, 1 = filter active, 2 = infeasible (w is None)."""
    if m @ wn - e * np.linalg.norm(wn) + c >= 0.0:
        return wn, 0
    if not (np.linalg.norm(m) > e or c >= 0.0):
        return None, 2
    if c == 0.0:
        c = -1e-12
    def cost_on(phi):
        d = np.stack([np.cos(phi), np.sin(phi)], 1)
        den = d @ m - e
        with np.errstate(divide='ignore', invalid='ignore'):
            t = -c / den
        ok = np.isfinite(t) & (t > 0)
        w = d * np.where(ok, t, 0.0)[:, None]
        r = w - wn[None, :]
        J = np.einsum('ij,jk,ik->i', r, Q, r)
        return np.where(ok, J, np.inf), w
    J, w = cost_on(_PHI)
    i = int(np.argmin(J)); best, wbest, phib = J[i], w[i], _PHI[i]
    h = _PHI[1] - _PHI[0]
    for _ in range(5):
        phi = phib + np.linspace(-h, h, 41)
        J, w = cost_on(phi)
        i = int(np.argmin(J))
        if J[i] < best:
            best, wbest, phib = J[i], w[i], phi[i]
        h /= 20.0
    if not np.isfinite(best):
        return None, 2
    return wbest, 1
