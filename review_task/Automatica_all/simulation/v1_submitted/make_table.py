"""Builds the results table from the raw run data (closed loop: results.pkl, fixed motion: replay.pkl)."""
import pickle, numpy as np
res = pickle.load(open('results.pkl', 'rb')); rep = pickle.load(open('replay.pkl', 'rb'))
rows = [('proposed', r'Proposed \eqref{eq:acq}'), ('nocurv', 'Without higher-order term'), ('gibo', r'Gradient only~\cite{Mueller2021}'),
        ('static', r'Static weights ($\lambda = 1/2$)'), ('random', 'Random'), ('value', 'Value only'), ('passive', 'Passive')]
def cl(m, M, k):
    v = np.array([r['metrics'][k] for r in res if r['method'] == m and r['M'] == M]); return v.mean(), v.std(ddof=1), len(v)
def fm(m, M, k):
    v = np.array([r[3][k] for r in rep if r[0] == m and r[2] == M]); return v.mean(), v.std(ddof=1), len(v)
def sig3(mean, std):
    if mean >= 100: return r"$%.0f \pm %.0f$" % (mean, std)
    if mean >= 10:  return r"$%.1f \pm %.1f$" % (mean, std)
    if mean >= 1:   return r"$%.2f \pm %.2f$" % (mean, std)
    return r"$%.3f \pm %.3f$" % (mean, std)
orc = next(r for r in res if r['method'] == 'oracle')['metrics']
lines = [r"Known $h$, filter \eqref{eq:qp} & $%.1f$ & \multicolumn{3}{c}{$%.3f$} & \multicolumn{3}{c}{$0$} \\" % (orc['active'], orc['dev']), r"\midrule"]
for m, name in rows:
    a = cl(m, 2, 'active')
    cells = [r"$%.1f \pm %.1f$" % a[:2]] + [sig3(*cl(m, M, 'dev')[:2]) for M in (1, 2, 4)] + [r"$%.0f \pm %.0f$" % fm(m, M, 'p')[:2] for M in (1, 2, 4)]
    lines.append(name + " & " + " & ".join(cells) + r" \\")
open('table_body.tex', 'w').write("\n".join(lines) + "\n")
print("\n".join(lines))
print("runs: closed loop M=2: %d, M=1: %d, M=4: %d; fixed motion: %d" % (cl('proposed', 2, 'dev')[2], cl('proposed', 1, 'dev')[2], cl('proposed', 4, 'dev')[2], fm('proposed', 2, 'p')[2]))
# numbers quoted in the text
g = lambda m, M, k: cl(m, M, k)[0]
print("speed: known h %.2f, proposed %.2f, passive %.2f | e_grad: proposed %.2f gibo %.2f value %.2f passive %.2f | active far: proposed %.1f" % (
    orc['speed'], g('proposed', 2, 'speed'), g('passive', 2, 'speed'), g('proposed', 2, 'eg'), g('gibo', 2, 'eg'), g('value', 2, 'eg'), g('passive', 2, 'eg'), g('proposed', 2, 'active_far')))
for M in (1, 2, 4):
    print("M=%d: dev ratio value/proposed %.1f passive/proposed %.1f | dev proposed vs gibo %.1f%% lower | p proposed vs gibo %.1f%% lower | p ratio value %.1f passive %.1f" % (
        M, g('value', M, 'dev') / g('proposed', M, 'dev'), g('passive', M, 'dev') / g('proposed', M, 'dev'), 100 * (1 - g('proposed', M, 'dev') / g('gibo', M, 'dev')),
        100 * (1 - fm('proposed', M, 'p')[0] / fm('gibo', M, 'p')[0]), fm('value', M, 'p')[0] / fm('proposed', M, 'p')[0], fm('passive', M, 'p')[0] / fm('proposed', M, 'p')[0]))
allm = [r['metrics'] for r in res]
print("all runs: min s %.3f | max infeasible %.2f%% | bounds hold min: value %.4f grad %.4f | total runs %d" % (
    min(x['min_s'] for x in allm), max(x['infeas'] for x in allm), min(x['hold_h'] for x in allm), min(x['hold_g'] for x in allm), len(allm)))
print("N at M=2: %d, final beta proposed %.1f" % (next(r for r in res if r['method'] == 'proposed' and r['M'] == 2)['metrics']['N'], g('proposed', 2, 'beta')))
