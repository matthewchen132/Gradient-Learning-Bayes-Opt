"""Truncation error of the second central difference in the RKHS of the SE kernel: exact value against the bound 35 sf^2 |v|^4 eta^4 / (48 ell^8)."""
from mpmath import mp, mpf, exp
mp.dps = 40
def tauQ2(eta, sf=mpf(1), ell=mpf(1)):
    k = lambda d: sf ** 2 * exp(-d ** 2 / (2 * ell ** 2))
    k2 = lambda d: k(d) * (d ** 2 / ell ** 4 - 1 / ell ** 2)            # second derivative of k
    varD = 3 * sf ** 2 / ell ** 4                                        # Var f''(0)
    varS = (6 * k(0) - 8 * k(eta) + 2 * k(2 * eta)) / eta ** 4
    cov = (2 * k2(eta) - 2 * k2(mpf(0))) / eta ** 2                      # Cov(f''(0), second difference)
    return varD - 2 * cov + varS
worst = 0
for sf, ell in [(1, 1), (0.3, 0.6), (2, 0.25)]:
    for eta in [mpf(x) / 100 for x in (1, 5, 10, 30, 60, 100, 200, 400)]:
        e = eta * ell; ex = tauQ2(e, mpf(sf), mpf(ell)); bd = 35 * mpf(sf) ** 2 * e ** 4 / (48 * mpf(ell) ** 8); worst = max(worst, ex / bd)
        if (sf, ell) == (0.3, 0.6): print("sf 0.3 ell 0.6 eta/ell %5.2f: exact %.6e  bound %.6e  ratio %.4f" % (float(eta), float(ex), float(bd), float(ex / bd)))
print("largest ratio exact/bound over all cases: %.6f (must be <= 1)" % float(worst))
