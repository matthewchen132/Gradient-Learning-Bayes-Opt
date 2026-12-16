"""Builds the tables and prints every number quoted in Section 7 from the raw run data.
Closed loop: results_rkhs.pkl, results_sdf.pkl; fixed motion: replay_rkhs.pkl, replay_sdf.pkl."""
import pickle, numpy as np
from scipy import stats
R = {b: pickle.load(open('results_%s.pkl' % b, 'rb')) for b in ('rkhs', 'sdf')}
P = {b: pickle.load(open('replay_%s.pkl' % b, 'rb')) for b in ('rkhs', 'sdf')}
rows = [('proposed', r'Proposed \eqref{eq:acq}'), ('nocurv', 'Without higher-order term'), ('gibo', r'Gradient only~\cite{Mueller2021}'),
        ('static', r'Static weights ($\lambda = 1/2$)'), ('random', 'Random'), ('value', 'Value only'), ('passive', 'Passive')]
def sel(b, m, M, pbar=None): return sorted([r for r in R[b] if r['method'] == m and r['M'] == M and r['extra'].get('pbar') == pbar], key=lambda r: r['seed'])
def cl(b, m, M, k, pbar=None):
    v = np.array([r['metrics'][k] for r in sel(b, m, M, pbar)], float); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)
def fm(b, m, M, k):
    v = np.array([r[3][k] for r in P[b] if r[0] == m and r[2] == M]); return v.mean(), v.std(ddof=1), len(v)
def sig3(mean, std):
    if mean >= 100: return r"$%.0f \pm %.0f$" % (mean, std)
    if mean >= 10:  return r"$%.1f \pm %.1f$" % (mean, std)
    if mean >= 1:   return r"$%.2f \pm %.2f$" % (mean, std)
    return r"$%.3f \pm %.3f$" % (mean, std)
def paired(b, k, M, a='proposed', c='gibo', src='cl'):
    if src == 'cl':
        A = {r['seed']: r['metrics'][k] for r in sel(b, a, M)}; C = {r['seed']: r['metrics'][k] for r in sel(b, c, M)}
    else:
        A = {r[1]: r[3][k] for r in P[b] if r[0] == a and r[2] == M}; C = {r[1]: r[3][k] for r in P[b] if r[0] == c and r[2] == M}
    s = sorted(set(A) & set(C)); d = np.array([A[i] - C[i] for i in s]); n = len(d); hw = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() - hw, d.mean() + hw, n, 100 * d.mean() / np.mean([C[i] for i in s])
# ------------------------------------------------ Table 1: barrier in the RKHS
b = 'rkhs'; orc = next(r for r in R[b] if r['method'] == 'oracle')['metrics']
lines = [r"Known $h$, filter \eqref{eq:qp} & $%.1f$ & \multicolumn{3}{c}{$%.3f$} & \multicolumn{3}{c}{$0$} \\" % (orc['active'], orc['dev']), r"\midrule"]
for m, name in rows:
    cells = [r"$%.1f \pm %.1f$" % cl(b, m, 2, 'active')[:2]] + [sig3(*cl(b, m, M, 'dev')[:2]) for M in (1, 2, 4)] + [r"$%.0f \pm %.0f$" % fm(b, m, M, 'p')[:2] for M in (1, 2, 4)]
    lines.append(name + " & " + " & ".join(cells) + r" \\")
open('table_body.tex', 'w').write("\n".join(lines) + "\n"); print("\n".join(lines))
# ------------------------------------------------ Table 2: smoothed distance, M = 2
b = 'sdf'; orc2 = next(r for r in R[b] if r['method'] == 'oracle')['metrics']
l2 = [r"Known $h$ & $%.1f$ & $%.3f$ \\" % (orc2['active'], orc2['dev']), r"\midrule"]
for m, name in rows:
    l2.append(name.replace(r' \eqref{eq:acq}', '').replace(r'~\cite{Mueller2021}', '').replace(r' ($\lambda = 1/2$)', '') + " & " + r"$%.1f \pm %.1f$" % cl(b, m, 2, 'active')[:2] + " & " + sig3(*cl(b, m, 2, 'dev')[:2]) + r" \\")
open('table2_body.tex', 'w').write("\n".join(l2) + "\n"); print("\n" + "\n".join(l2))
# ------------------------------------------------ numbers quoted in the text
for b in ('rkhs', 'sdf'):
    g = lambda m, M, k: cl(b, m, M, k)[0]; allm = [r['metrics'] for r in R[b]]; Ms = (1, 2, 4) if b == 'rkhs' else (2,)
    print("\n================ %s: %d runs (M=2: %d per rule%s)" % (b, len(allm), cl(b, 'proposed', 2, 'dev')[2], ", M=1,4: %d" % cl(b, 'proposed', 1, 'dev')[2] if b == 'rkhs' else ''))
    print("B = %.1f | all runs: min true h %.4f, min signed distance to the discs %.3f | max infeasible %.2f%% | bounds hold (min share): value %.4f grad %.4f curvature %.4f"
          % (allm[1]['B'], min(x['min_h'] for x in allm), min(x['min_s'] for x in allm), max(x['infeas'] for x in allm), min(x['hold_h'] for x in allm), min(x['hold_g'] for x in allm), min(x['hold_H'] for x in allm)))
    lm = [x for r in R[b] if r['method'] != 'oracle' for x in [r['metrics']]]
    print("learned filters only: min true h %.4f, min signed distance to the discs %.3f" % (min(x['min_h'] for x in lm), min(x['min_s'] for x in lm)))
    print("feasibility branches over all learned runs: omega>=0 %.2f%%..%.2f%%, omega<0 & informative max %.3f%%, neither max %.3f%%" % (min(x['br_omega'] for x in lm), max(x['br_omega'] for x in lm), max(x['br_grad'] for x in lm), max(x['br_none'] for x in lm)))
    ini = [x['init'] for x in lm if x['init']]; f = lambda k: (min(i[k] for i in ini), np.mean([i[k] for i in ini]), sum(i[k] < 0 for i in ini))
    print("initial state: h %.4f psi2 %.2f | lower bounds from the initial measurements over %d runs (min, mean, #negative): h %s | psi2 functional %s | psi2 separate %s" % (ini[0]['h'], ini[0]['psi2'], len(ini), np.round(f('lcb_h'), 3), np.round(f('lcb_psi2_joint'), 2), np.round(f('lcb_psi2_sep'), 2)))
    print("known barrier: active %.1f%% dev %.3f peak torque %.1f speed %.2f min h %.4f" % (next(r for r in R[b] if r['method'] == 'oracle')['metrics'][k] if False else 0 for k in range(0)) if False else
          "known barrier: active %.1f%% dev %.3f peak torque %.1f speed %.2f min h %.4f" % tuple(next(r for r in R[b] if r['method'] == 'oracle')['metrics'][k] for k in ('active', 'dev', 'torque_max', 'speed', 'min_h')))
    for m, _ in rows:
        print("  %-9s M=2: active %.1f dev %.2f | peak torque mean %.0f max %.0f | speed %.2f | e_grad %.2f e_h %.3f e_Q %.1f | inform near %.0f%% | min h %.3f | final beta %.1f (%.1f..%.1f) N %d"
              % (m, g(m, 2, 'active'), g(m, 2, 'dev'), g(m, 2, 'torque_max'), max(r['metrics']['torque_max'] for r in sel(b, m, 2)), g(m, 2, 'speed'), g(m, 2, 'eg'), g(m, 2, 'eh'), g(m, 2, 'eH'),
                 np.nanmean([r['metrics']['inform_near'] for r in sel(b, m, 2)]), min(r['metrics']['min_h'] for r in sel(b, m, 2)), g(m, 2, 'beta'), min(r['metrics']['beta'] for r in sel(b, m, 2)), max(r['metrics']['beta'] for r in sel(b, m, 2)), sel(b, m, 2)[0]['metrics']['N']))
    print("final beta over all learned runs: %.1f .. %.1f" % (min(x['beta'] for x in lm), max(x['beta'] for x in lm)))
    for M in Ms:
        print("M=%d: deviation ratio value/proposed %.1f passive/proposed %.1f random/proposed %.1f | proposed vs gibo: dev %.1f%% lower | nocurv dev %.3f, proposed %.3f gibo %.3f | active proposed %.1f nocurv %.1f gibo %.1f"
              % (M, g('value', M, 'dev') / g('proposed', M, 'dev'), g('passive', M, 'dev') / g('proposed', M, 'dev'), g('random', M, 'dev') / g('proposed', M, 'dev'), 100 * (1 - g('proposed', M, 'dev') / g('gibo', M, 'dev')),
                 g('nocurv', M, 'dev'), g('proposed', M, 'dev'), g('gibo', M, 'dev'), g('proposed', M, 'active'), g('nocurv', M, 'active'), g('gibo', M, 'active')))
        d = paired(b, 'dev', M); print("      paired difference proposed - gibo, deviation: %.3f [%.3f, %.3f] N m (n=%d, %.1f%%)" % d)
        d = paired(b, 'active', M); print("      paired difference proposed - gibo, active: %.2f [%.2f, %.2f] points (n=%d)" % d[:4])
        d = paired(b, 'dev', M, c='nocurv'); print("      paired difference proposed - nocurv, deviation: %.3f [%.3f, %.3f] N m (n=%d, %.1f%%)" % d)
        if any(r[2] == M for r in P[b]):
            d = paired(b, 'p', M, src='fm'); print("      fixed motion: tightening proposed %.0f gibo %.0f value %.0f passive %.0f | paired proposed - gibo: %.1f [%.1f, %.1f] (n=%d, %.1f%%) | ratios value %.1f passive %.1f"
                  % ((fm(b, 'proposed', M, 'p')[0], fm(b, 'gibo', M, 'p')[0], fm(b, 'value', M, 'p')[0], fm(b, 'passive', M, 'p')[0]) + d + (fm(b, 'value', M, 'p')[0] / fm(b, 'proposed', M, 'p')[0], fm(b, 'passive', M, 'p')[0] / fm(b, 'proposed', M, 'p')[0])))
            print("      joint tightening (data of each rule, nominal input): " + ", ".join("%s %.0f vs %.0f (mean ratio %.2f)" % (m, fm(b, m, M, 'pj')[0], fm(b, m, M, 'p')[0], fm(b, m, M, 'ratio')[0]) for m in ('proposed', 'gibo', 'value', 'passive')))
    tm = [r['metrics'] for r in sel(b, 'proposed', 2)]
    print("timing (proposed, M=2), mean over runs: GP update %.2f ms (N<150) -> %.2f ms (N>=500); filter evaluation %.2f ms -> %.2f ms; runtime per run %.1f s"
          % (tuple(1e3 * np.nanmean([x[k] for x in tm]) for k in ('t_upd_lo', 't_upd_hi', 't_fil_lo', 't_fil_hi')) + (np.mean([x['runtime'] for x in tm]),)))
b = 'rkhs'
for pb in (300.0, 450.0):
    print("Algorithm 1 with budget M=4, tolerance %.0f: queries per instant %.2f +- %.2f | N %.0f | active %.1f | deviation %.2f +- %.2f | infeasible %.2f%% (n=%d)"
          % ((pb,) + cl(b, 'proposed', 4, 'nq', pb)[:2] + (cl(b, 'proposed', 4, 'N', pb)[0], cl(b, 'proposed', 4, 'active', pb)[0]) + cl(b, 'proposed', 4, 'dev', pb)[:2] + (cl(b, 'proposed', 4, 'infeas', pb)[0], cl(b, 'proposed', 4, 'dev', pb)[2])))
print("fixed M=4: deviation %.3f, N %.0f | fixed M=2: deviation %.3f, N %.0f" % (cl(b, 'proposed', 4, 'dev')[0], cl(b, 'proposed', 4, 'N')[0], cl(b, 'proposed', 2, 'dev')[0], cl(b, 'proposed', 2, 'N')[0]))
