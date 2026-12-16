import numpy as np, sys
from sim import run
methods = ['oracle', 'proposed', 'gibo', 'value', 'passive']
for m in methods:
    L = run(m, 0)
    st = L['status']; s = L['s']; far = s > 0.8
    dev = np.linalg.norm(L['u'] - L['unom'], axis=1); te = np.linalg.norm(L['th'] - L['r'], axis=1)
    hold = (L['herr'] <= L['eh'] + 1e-12).mean() if m != 'oracle' else 1
    holdg = (L['gerr'] <= L['eg'] + 1e-12).mean() if m != 'oracle' else 1
    print("%-9s min s %.3f | active far %.1f%% near %.1f%% | infeas %.1f%% | dev mean %.2f max %.1f | track rms %.2f | min psi2 %.2f | bounds hold: value %.3f grad %.3f | speed mean %.2f" % (
        m, s.min(), 100 * (st[far] > 0).mean(), 100 * (st[~far] > 0).mean(), 100 * (st == 2).mean(), dev.mean(), dev.max(),
        np.sqrt((te ** 2).mean()), L['psi2'].min(), hold, holdg, np.linalg.norm(L['om'], axis=1).mean()))
L = run('proposed', 0)
t = L['t']
for a, b in [(0.5, 1.1), (2.1, 2.7), (3.2, 3.9), (4.0, 4.7)]:
    i = (t >= a) & (t <= b)
    print("t in [%.1f,%.1f]: min s %.3f, active %.0f%%, mean eg %.2f, mean eh %.3f, mean eH %.1f, mean omega_c %.0f, |grad mu| %.2f, inform %.0f%%" % (
        a, b, L['s'][i].min(), 100 * (L['status'][i] > 0).mean(), L['eg'][i].mean(), L['eh'][i].mean(), L['eH'][i].mean(), L['omega_c'][i].mean(), L['gnorm'][i].mean(), 100 * L['inform'][i].mean()))
print("fraction of time s < 0.8:", (L['s'] < 0.8).mean(), " N:", L['N'][-1], " beta range:", L['beta'].min(), L['beta'].max())
