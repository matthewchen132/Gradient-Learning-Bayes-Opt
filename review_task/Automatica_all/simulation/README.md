# Simulation code for "Active Learning of Control Barrier Functions via Gaussian Processes"

Two-link planar arm without gravity, relative degree two, with an online-learned HOCBF.
Python 3 with numpy, scipy and matplotlib. `clarabel`, `sympy` and `mpmath` are only needed for the checks.

Two barriers are simulated (`cfg['barrier']`):

- `rkhs` (Section 7.2): a finite kernel expansion with 285 centers and known coefficients. Its RKHS norm is 8.77, and B = 8.8. Measurements are y = h(z) + Gaussian noise. Assumption 1 holds.
- `sdf` (Section 7.3): the expected smoothed distance to four discs, learned from smoothed noisy distances, with B = 2. Assumption 1 does not hold (kinks at ties between discs, norm bound too small).

## Files

| File | Purpose |
|---|---|
| `gp_se.py` | GP with SE kernel: posterior of the value, the gradient and the second directional derivative, their joint covariance, rank-one updates, look-ahead covariances |
| `socp2d.py` | Robust filter (minimum deviation subject to one second-order cone constraint) in the plane |
| `sim.py` | Closed-loop simulation, both barriers, all sampling rules, stopping rule of Algorithm 1 (`pbar`), input u_b when the filter is infeasible; parameters in `CFG` |
| `batch.py` | All closed-loop runs -> `results_rkhs.pkl`, `results_sdf.pkl` |
| `replay.py` | All sampling rules along one fixed motion, with the separate and the joint tightening -> `replay_rkhs.pkl`, `replay_sdf.pkl` |
| `make_table.py` | Tables 1 and 2 and every number quoted in Section 7, including paired differences with 95% intervals |
| `plots.py` | Figures 1 and 2 |
| `verify_review_claims.py` | Norm lower bounds and kinks of the smoothed distance (Section 7.3), initial margins |
| `verify_tauQ.py` | Truncation bound of the second central difference for the SE kernel (Section 6.3) |
| `verify_query_numbers.py` | Size of the sufficient numbers of queries of (54) and Corollary 3 in the example of Section 7.2 |
| `verify_theory.py`, `verify_bounds_r1.py` | Checks of the HOCBF identity, kernel formulas, query bounds, feasibility result |
| `test_socp.py` | Planar filter solver against a reference conic solver |
| `batch_orig.py`, `replay_orig.py` | Acquisition rule of the earlier draft in closed loop and along the fixed motion -> `results_orig_*.pkl`, `replay_orig_*.pkl` (not in the paper) |
| `compare_orig.py`, `compare_replay_orig.py` | Comparison of that rule with the rules of the paper on the same seeds |

## Reproduce

```
python3 batch.py rkhs     # 301 runs, about 15 minutes on 2 cores
python3 batch.py sdf      # 141 runs, about 5 minutes
python3 replay.py rkhs    # about 8 minutes
python3 replay.py sdf     # about 1.5 minutes
python3 make_table.py
python3 plots.py rkhs
```

## Sampling rules (argument `method` of `sim.run`)

`proposed` (acquisition function of the paper), `nocurv` (without the higher-order term), `gibo` (gradient term only),
`value` (value term only), `static` (lambda = 1/2), `random`, `passive`, and `oracle` (filter with known h).

Not in the paper: `orig` and `orig_cand`, the rule of the earlier draft (variance at the candidate plus gradient information at the current position, weight lambda = V_grad/(V_grad + V_h)), normalized by the prior values or by the maximum over the candidates.

## Other material in this folder

- `v1_submitted/`: code and results of the version before the referee-style review.
- `old_scenario/`, `results.pkl`, `replay.pkl`, `batch.log`, `replay.log`: runs of an earlier scenario, superseded.
- `runs_n0_10/`: runs with 10 initial measurements instead of 40 (the initial state is not always certified).
- `analyze.py`, `explore.py`, `verify2.py`, `diag_traj*.png`: helper scripts and diagnostic plots from the design of the scenario.

## Scenario

- Arm: uniform links, unit mass and unit length; model of Spong et al.
- Reference and form of the nominal controller: Alyaseen, Atanasov and Cortes (2025). Gains k_p = 25, k_d = 10.
- Initial state on the reference: position (0, 0), velocity (pi, 2 pi) rad/s.
- Class K functions: alpha_1(s) = alpha_2(s) = 40 s.
- Kernel: SE with sigma_f = 0.3, ell = 0.6. Noise sigma_on = 0.01. delta = 0.01.
- Sensing region: disc of radius 0.5. Initial data: 40 points drawn uniformly from it. M queries every 20 ms.
- Candidates for the maximization: current position, 12 points on each of 5 circles (radii 0.075 to 0.5), and the 2 points on each circle along the velocity.
- Filter solved every 1 ms, input held over the step, RK4 integration with a step of 1 ms.
- Runs with the same index use the same random seed for all rules.
