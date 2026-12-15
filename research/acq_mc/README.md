# acq_mc: validation and Monte Carlo study of the advisor's acquisition function

| File | What |
|---|---|
| `01_validation.ipynb` | Checks the paper's tables against the raw data, re-runs the advisor's code, checks the GP math against brute force, the incremental inverse, and the filter solver. Also gives paired statistics for the Section 7 claims. ~2 min. |
| `02_run_monte_carlo.ipynb` | **Runs** the Monte Carlo: settings, list of previous runs, scenario preview, time estimate, smoke test, full run (`RUN_FULL = True`), and what a finished run contains. |
| `03_lambda_study.ipynb` | **Analyzes** a run: adaptive λ (paper eq. 48) vs 7 fixed λ (curvature term kept), GIBO, no-curvature and the user's λ-hybrid, over 96 random obstacle layouts and start states. |
| `results.md` | Findings: replication, what the paper's data support, Monte Carlo v1 failures (runaway mechanism), v2 design and results. |
| `advisor_sim/` | The advisor's simulator with four marked additions (see `advisor_sim/PROVENANCE.md`). |
| `scenarios.py` | `SobolSampler`; random disc layouts beside the reference path; start offsets; safety checks for each scenario. |
| `mc.py` | Parallel runner; writes `outputs/acq_mc_<timestamp>/` with `mc_config.json` (settings, scenarios, git commit, versions, note), `progress.log` and `index.csv` (updated while running), `results.pkl`. |

Open the notebooks from this folder with the `gibo_env` kernel (VS Code asks to install `ipykernel` the first time).

Or run the Monte Carlo from the command line (about 17 min on 8 cores); watch it with `tail -f outputs/acq_mc_<...>/progress.log`:

```
cd research/acq_mc
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1      # one BLAS thread per worker
conda run -n gibo_env python -u mc.py --layouts 24 --starts 4 --seeds 0
conda run -n gibo_env python -u mc.py --quick          # smoke test, 24 runs
```

With one BLAS thread, results differ from runs with numpy's default threading at about the 10th significant
digit (summation order). The validation notebook shows this.
