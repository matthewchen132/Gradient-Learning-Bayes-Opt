"""Monte Carlo scenarios for the advisor's two-link arm: random disc-obstacle layouts and start offsets.

A scenario = (obstacle layout, start offset). Both come from scrambled Sobol sequences, so the
space of layouts/starts is covered evenly and every scenario is reproducible from (seed, index).

Layout recipe (4 discs, like the paper's Section 7):
  - pick a time t_i on the reference path r(t) = (pi sin t, pi/2 sin 4t),
  - put the disc beside the path at that point, along the path normal, `gap` away from the path,
  - then require that the WHOLE reference path stays at least PATH_CLEARANCE away from every disc edge
    (v1 of this sampler allowed overlaps of up to 0.3 rad, measured at one point only; the learned filter then
    deadlocked behind discs and in some runs ran away, see results.md). Note the paper's own discs overlap the
    path by 0.17 rad at the tips of the figure-eight, so this is stricter than the paper's scenario.
  - radius in [0.30, 0.50] rad.
Rejected (and counted): discs outside the region where the RKHS barrier is fitted, overlapping discs,
discs on top of the start, or a start that is not safe for the true barrier (h < 0.15 or psi_2 < 0).
"""
import os
import sys

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "advisor_sim"))
import sim  # noqa: E402  (vendored advisor simulator)

# ---- ranges (all angles in rad) -------------------------------------------------------------------
N_DISCS = 4
RADIUS = (0.30, 0.50)
GAP = (0.10, 0.30)               # distance path point -> disc edge at the chosen t (v1: (-0.30, 0.25))
PATH_CLEARANCE = 0.10            # min distance from the whole reference path to any disc edge (v1: not checked)
T_RANGE = (0.5, 2 * np.pi)       # where along the path discs go (not in the first 0.5 s, so the start is free)
CENTER_BOX = (3.4, 2.6)          # |c1| <= 3.4, |c2| <= 2.6: inside the barrier fit grid bar_box = (4.05, 3.15)
MIN_SEP = 0.20                   # minimum free space between two discs
START_RADIUS = 0.40              # start offset drawn uniformly in a disc of this radius around r(0)
H_START_MIN = 0.15               # true barrier value required at the start


class SobolSampler:
    """Scrambled Sobol points in [0, 1)^d with a fixed seed: reproducible, evenly spread samples.

    >>> s = SobolSampler(d=2, seed=0); u = s.draw(8)   # (8, 2)
    """

    def __init__(self, d, seed=0):
        self.d, self.seed = d, seed
        self._eng = qmc.Sobol(d=d, scramble=True, seed=seed)
        self.n_drawn = 0

    def draw(self, n):
        self.n_drawn += n
        return self._eng.random(n)

    @staticmethod
    def scale(u, lo, hi):
        return lo + (hi - lo) * u


def _disc_from_u(u):
    """4 numbers in [0,1) -> one disc (c1, c2, radius) beside the reference path."""
    t = SobolSampler.scale(u[0], *T_RANGE)
    side = 1.0 if u[1] < 0.5 else -1.0
    gap = SobolSampler.scale(u[2], *GAP)
    rad = SobolSampler.scale(u[3], *RADIUS)
    p, dp, _ = sim.ref(t)
    nrm = side * np.array([-dp[1], dp[0]]) / np.linalg.norm(dp)      # unit normal to the path
    c = p + nrm * (rad + gap)
    return (float(c[0]), float(c[1]), float(rad))


_TT = np.linspace(0.0, 2 * np.pi, 4000)
_RP = None


def path_clearance(obst):
    """Smallest distance from the reference path r(t), t in [0, 2 pi], to any disc edge (negative = overlap)."""
    global _RP
    if _RP is None:
        _RP = np.array([sim.ref(t)[0] for t in _TT])
    return float(min((np.linalg.norm(_RP - np.array(o[:2]), axis=1) - o[2]).min() for o in obst))


def layout_ok(obst):
    if path_clearance(obst) < PATH_CLEARANCE:
        return False
    for i, (a1, a2, r) in enumerate(obst):
        if abs(a1) > CENTER_BOX[0] or abs(a2) > CENTER_BOX[1]:
            return False
        for b1, b2, s in obst[i + 1:]:
            if np.hypot(a1 - b1, a2 - b2) < r + s + MIN_SEP:
                return False
    return True


def start_state(offset):
    r0, rd0, _ = sim.ref(0.0)
    return r0 + np.asarray(offset), rd0.copy()


def start_ok(obst, offset, barrier="rkhs"):
    """True barrier at the start: h >= H_START_MIN and psi_2 = grad h . v + a1 h >= 0 (start inside R)."""
    c = dict(sim.CFG, obstacles=list(obst), barrier=barrier)
    th, om = start_state(offset)
    h, g, _ = sim.truth(th, om, c)
    return h >= H_START_MIN and g @ om + c["a1"] * h >= 0.0, float(h), float(g @ om + c["a1"] * h)


def sample_scenarios(n_layouts, n_starts, seed=0, barrier="rkhs", max_tries=50):
    """Returns (scenarios, report). Each scenario is a dict with ids, obstacles, th0_offset, h0, psi2_0.

    Layouts are drawn first (rejecting invalid ones); then, for each layout, starts are drawn until
    n_starts valid ones are found. The same start sequence is used for every layout.
    """
    lay_s = SobolSampler(4 * N_DISCS, seed=seed)
    U_lay = lay_s.draw(int(2 ** np.ceil(np.log2(1024 * n_layouts))))   # one batch of size 2^k keeps Sobol balanced
    layouts, rej_layout = [], 0
    for u in U_lay:
        obst = [_disc_from_u(u[4 * k:4 * k + 4]) for k in range(N_DISCS)]
        if layout_ok(obst) and start_ok(obst, (0.0, 0.0), barrier)[0]:
            layouts.append(obst)
            if len(layouts) == n_layouts:
                break
        else:
            rej_layout += 1
    if len(layouts) < n_layouts:
        raise RuntimeError("layout rejection rate too high; widen the ranges")

    st_s = SobolSampler(2, seed=seed + 1)
    U = st_s.draw(int(2 ** np.ceil(np.log2(max_tries * n_starts))))
    offsets = [START_RADIUS * np.sqrt(u[0]) * np.array([np.cos(2 * np.pi * u[1]), np.sin(2 * np.pi * u[1])]) for u in U]

    scenarios, rej_start = [], 0
    for li, obst in enumerate(layouts):
        found = 0
        for off in offsets:
            ok, h0, p0 = start_ok(obst, off, barrier)
            if ok:
                scenarios.append(dict(scenario=len(scenarios), layout=li, start=found, obstacles=obst,
                                      path_clearance=path_clearance(obst),
                                      th0_offset=(float(off[0]), float(off[1])), h0=h0, psi2_0=p0))
                found += 1
                if found == n_starts:
                    break
            else:
                rej_start += 1
    report = dict(n_layouts=n_layouts, n_starts=n_starts, rejected_layouts=rej_layout, rejected_starts=rej_start,
                  n_scenarios=len(scenarios))
    return scenarios, report
