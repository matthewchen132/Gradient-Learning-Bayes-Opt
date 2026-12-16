"""GP regression with a squared-exponential kernel: posterior of the value, the gradient and the
second directional derivative, with rank-one updates and look-ahead covariances."""
import numpy as np


class GPSE:
    def __init__(self, n, sf, ell, son, cap=4096):
        self.n, self.sf, self.ell, self.son = n, sf, ell, son
        self.X = np.zeros((cap, n)); self.y = np.zeros(cap)
        self.Kinv = np.zeros((cap, cap)); self.N = 0
        self.alpha = np.zeros(cap); self.two_gamma = 0.0   # two_gamma = log det(I + K/son^2)

    # ---- kernel and its derivatives with respect to the first argument -------------------------
    def k(self, A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return self.sf ** 2 * np.exp(-d2 / (2 * self.ell ** 2))

    def feats(self, x, v, Z):
        """k(x,Z) (m,), grad_x k(x,Z) (n,m), v^T hess_x k(x,Z) v (m,) for points Z (m,n)."""
        d = x[None, :] - Z
        kz = self.sf ** 2 * np.exp(-(d ** 2).sum(1) / (2 * self.ell ** 2))
        gk = (-d / self.ell ** 2 * kz[:, None]).T
        vd = d @ v
        hk = kz * (vd ** 2 / self.ell ** 4 - (v @ v) / self.ell ** 2)
        return kz, gk, hk

    # ---- data ---------------------------------------------------------------------------------
    def add(self, z, y):
        N = self.N
        if N == 0:
            s = self.sf ** 2 + self.son ** 2
            self.Kinv[0, 0] = 1.0 / s
        else:
            kz = self.k(z[None, :], self.X[:N])[0]
            b = self.Kinv[:N, :N] @ kz
            s = self.sf ** 2 + self.son ** 2 - kz @ b
            self.Kinv[:N, :N] += np.outer(b, b) / s
            self.Kinv[:N, N] = -b / s; self.Kinv[N, :N] = -b / s; self.Kinv[N, N] = 1.0 / s
        self.two_gamma += np.log(s / self.son ** 2)
        self.X[N] = z; self.y[N] = y; self.N = N + 1
        self.alpha[:self.N] = self.Kinv[:self.N, :self.N] @ self.y[:self.N]

    def beta(self, B, R_over_son, delta):
        return B + R_over_son * np.sqrt(self.two_gamma + 2 * np.log(1 / delta))

    # ---- posterior at x (value, gradient, second directional derivative along v) ----------------
    def posterior(self, x, v):
        n, N, sf, ell = self.n, self.N, self.sf, self.ell
        pv, pg, ph = sf ** 2, sf ** 2 / ell ** 2 * np.eye(n), 3 * sf ** 2 * (v @ v) ** 2 / ell ** 4
        if N == 0:
            return 0.0, np.zeros(n), 0.0, pv, pg, ph
        kx, gk, hk = self.feats(x, v, self.X[:N])
        F = np.vstack([kx[None, :], gk, hk[None, :]])           # (n+2, N)
        a = self.alpha[:N]
        W = F @ self.Kinv[:N, :N]                               # (n+2, N)
        mu, gmu, hmu = F[0] @ a, F[1:n + 1] @ a, F[n + 1] @ a
        var = pv - W[0] @ F[0]
        Sg = pg - W[1:n + 1] @ F[1:n + 1].T
        vh = ph - W[n + 1] @ F[n + 1]
        return mu, gmu, hmu, max(var, 0.0), Sg, max(vh, 0.0)

    # ---- joint posterior of xi = (h(x), grad h(x), v^T hess h(x) v): mean (n+2,) and covariance (n+2, n+2) ----
    def joint(self, x, v):
        n, N, sf, ell = self.n, self.N, self.sf, self.ell
        P = np.zeros((n + 2, n + 2)); vv = v @ v
        P[0, 0] = sf ** 2; P[1:n + 1, 1:n + 1] = sf ** 2 / ell ** 2 * np.eye(n); P[n + 1, n + 1] = 3 * sf ** 2 * vv ** 2 / ell ** 4
        P[0, n + 1] = P[n + 1, 0] = -sf ** 2 * vv / ell ** 2
        if N == 0:
            return np.zeros(n + 2), P
        kx, gk, hk = self.feats(x, v, self.X[:N])
        F = np.vstack([kx[None, :], gk, hk[None, :]])
        return F @ self.alpha[:N], P - F @ self.Kinv[:N, :N] @ F.T

    # ---- look-ahead: posterior covariances of the targets at x with h(z), z in Z -----------------
    def cross(self, x, v, Z):
        n, N = self.n, self.N
        kxz, gkxz, hkxz = self.feats(x, v, Z)                   # prior cross-covariances
        vz = np.full(len(Z), self.sf ** 2)
        if N > 0:
            kx, gk, hk = self.feats(x, v, self.X[:N])
            KZ = self.k(self.X[:N], Z)                          # (N, m)
            S = self.Kinv[:N, :N] @ KZ                          # (N, m)
            kxz = kxz - kx @ S; gkxz = gkxz - gk @ S; hkxz = hkxz - hk @ S
            vz = vz - (KZ * S).sum(0)
        return kxz, gkxz, hkxz, np.maximum(vz, 0.0)
