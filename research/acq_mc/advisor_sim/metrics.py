"""metrics() copied verbatim from review_task/Automatica_all/simulation/batch.py:6-20 (advisor), plus [MC] lambda statistics."""
import numpy as np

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


def lam_adaptive_trace(L):
    """[MC] lambda of eq. (48) at every logged step: |w|^2 tr(H) / (c0^2 sf^2 + |w|^2 tr(H)), from the logged |w_nom|."""
    c = L['cfg']; c0 = c['a1'] * c['a2']; trH = 2 * c['sf'] ** 2 / c['ell'] ** 2
    w2 = np.asarray(L['wg']) ** 2
    return w2 * trH / (c0 ** 2 * c['sf'] ** 2 + w2 * trH)


def metrics_mc(L):
    """[MC] advisor metrics + adaptive-lambda statistics + whether the start was certified by the initial data."""
    m = metrics(L)
    lam = lam_adaptive_trace(L)
    m.update(lam_adapt_mean=float(lam.mean()), lam_adapt_p10=float(np.percentile(lam, 10)), lam_adapt_p90=float(np.percentile(lam, 90)))
    ini = L['init']
    m['init_certified'] = bool(ini['lcb_h'] >= 0 and ini['lcb_psi2_joint'] >= 0) if ini else True
    # failure-mode diagnostics (see results.md): runaway = speed far above the reference's 7 rad/s;
    # deadlock = arm held far behind the reference; box = arm left the region where the barrier is defined
    box = np.asarray(L['cfg']['bar_box'], float)
    m['max_speed'] = float(np.linalg.norm(L['om'], axis=1).max())
    m['max_du'] = float(np.linalg.norm(L['u'] - L['unom'], axis=1).max())
    m['max_track_err'] = float(np.linalg.norm(L['th'] - L['r'], axis=1).max())
    m['box_excursion'] = float(np.max(np.abs(L['th']) / box))
    return m


RUNAWAY_SPEED = 14.0     # rad/s: twice the reference's peak speed (7.0)
DEADLOCK_ERR = 1.0       # rad: arm more than 1 rad behind the reference


def failure_mode(m):
    """'runaway', 'deadlock' or 'ok' from metrics_mc output."""
    if not (m['max_speed'] <= RUNAWAY_SPEED and m['box_excursion'] <= 1.0):   # NaN (numerical blow-up) counts as runaway
        return 'runaway'
    if m['max_track_err'] > DEADLOCK_ERR:
        return 'deadlock'
    return 'ok'
