# Provenance of `advisor_sim/`

Copied on 2026-12-04 from `review_task/Automatica_all/simulation/` (the advisor's simulation for
"Active Learning of Control Barrier Functions via Gaussian Processes", state of 20 Nov 2026).

| File | Source | Changes |
|---|---|---|
| `gp_se.py` | `simulation/gp_se.py` | none (byte-identical; checked in `01_validation.ipynb`, Part 0) |
| `socp2d.py` | `simulation/socp2d.py` | none (byte-identical) |
| `metrics.py` | `simulation/batch.py:6-20` (`metrics`) | verbatim copy of `metrics()`, plus `lam_adaptive_trace()` and `metrics_mc()` |
| `sim.py` | `simulation/sim.py` | four additions, each marked `[MC]`, listed below |

Changes in `sim.py` (defaults reproduce the advisor's runs exactly; checked in `01_validation.ipynb`, Part C):

1. `CFG['th0_offset']`: the initial position is `r(0) + th0_offset` (advisor: `r(0)`).
2. Method `'lam'` with `CFG['lam']`: the paper's eq. (47) with a fixed λ and the curvature term kept.
   `lam='adaptive'` uses eq. (48) and is then identical to `'proposed'`.
3. Method `'hybrid'` with `CFG['hybrid_alpha']`: the user's earlier λ-hybrid
   (`research/src/core/manipulator.py:246-276`, min-max normalization), on the advisor's candidates.
4. `L['picks']`: the query points chosen by the sampling rule.

To see the exact changes:

```
diff review_task/Automatica_all/simulation/sim.py research/acq_mc/advisor_sim/sim.py
```
