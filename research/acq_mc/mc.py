"""Run sampling rules over Monte Carlo scenarios with the vendored advisor simulator, in parallel.

Used from 02_lambda_study.ipynb. Functions live in this module (not in the notebook) because
multiprocessing on macOS starts fresh processes that must be able to import them.

Output folder (outputs/acq_mc_<timestamp>/):
  mc_config.json   everything needed to rerun: rules, seeds, M, barrier, scenario list, sampler report
  results.pkl      list of dicts, one per run: ids, rule, seed, metrics (see advisor_sim/metrics.py)
  index.csv        the same as a flat table
"""
import csv
import json
import os
import pickle
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "advisor_sim"))
import sim                      # noqa: E402
from metrics import metrics_mc  # noqa: E402

OUTPUT_ROOT = HERE.parents[1] / "outputs"

FIXED_LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def default_rules(lambdas=FIXED_LAMBDAS):
    """(rule name, sim method, extra cfg). 'proposed' = adaptive lambda (identical to method 'lam', lam='adaptive')."""
    rules = [("proposed", "proposed", {})]
    rules += [("lam_%g" % l, "lam", {"lam": float(l)}) for l in lambdas]
    rules += [("gibo", "gibo", {}), ("nocurv", "nocurv", {}), ("hybrid", "hybrid", {})]
    return rules


def build_jobs(scenarios, rules, seeds, M=2, barrier="rkhs", with_oracle=True):
    jobs = []
    for sc in scenarios:
        base = dict(M=M, barrier=barrier, obstacles=[tuple(o) for o in sc["obstacles"]], th0_offset=tuple(sc["th0_offset"]))
        if with_oracle:
            jobs.append((sc, "oracle", "oracle", seeds[0], base))
        for seed in seeds:
            for name, method, extra in rules:
                jobs.append((sc, name, method, seed, {**base, **extra}))
    return jobs


def run_job(job):
    """One closed-loop run. Never raises: failures are returned with status='failed: ...'."""
    sc, name, method, seed, cfg = job
    out = dict(scenario=sc["scenario"], layout=sc["layout"], start=sc["start"], rule=name, method=method, seed=seed,
               lam=cfg.get("lam"), status="ok")
    try:
        L = sim.run(method, seed, cfg)
        m = metrics_mc(L)
        m.pop("init", None)
        out.update(m)
    except Exception as e:  # keep the sweep going; report at the end
        out["status"] = "failed: %s: %s" % (type(e).__name__, e)
    return out


def provenance():
    """What produced a run: git commit (and whether the tree had uncommitted changes), package versions, host."""
    import platform, subprocess, scipy
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return dict(git_commit=git("rev-parse", "HEAD"), git_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                git_dirty=bool(git("status", "--porcelain", "--", str(HERE))), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, host=platform.node(), cpus=os.cpu_count(),
                blas_threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")})


def _row(r):
    return {k: v for k, v in r.items() if not isinstance(v, (list, dict, tuple))}


def run_mc(scenarios, report, rules=None, seeds=(0,), M=2, barrier="rkhs", workers=None, out_dir=None,
           progress_every=50, save_every=200, note=""):
    """Runs every (scenario, rule, seed) and writes, while running:
         progress.log   one line per `progress_every` runs: time, done/total, elapsed, estimated time left, failures
         index.csv      one row per finished run, appended as it finishes (so a crash keeps the finished runs)
         results_partial.pkl  every `save_every` runs; results.pkl at the end
    """
    rules = rules or default_rules()
    jobs = build_jobs(scenarios, rules, list(seeds), M, barrier)
    workers = workers or max(1, int(0.8 * os.cpu_count()))
    out_dir = Path(out_dir or OUTPUT_ROOT / ("acq_mc_" + datetime.now().strftime("%Y-%m-%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(note=note, started=datetime.now().isoformat(timespec="seconds"), n_runs=len(jobs),
               rules=[(n, m, e) for n, m, e in rules], seeds=list(seeds), M=M, barrier=barrier, workers=workers,
               sim_cfg={k: v for k, v in sim.CFG.items() if k != "obstacles"}, provenance=provenance(),
               sampler_report=report, scenarios=scenarios)
    json.dump(cfg, open(out_dir / "mc_config.json", "w"), indent=1, default=str)

    msg = ("%d runs (%d scenarios x %d rules x %d seeds + oracle) on %d workers -> %s"
           % (len(jobs), len(scenarios), len(rules), len(seeds), workers, out_dir))
    print(msg, flush=True)
    log = open(out_dir / "progress.log", "a", buffering=1)
    log.write("%s  start: %s\n" % (datetime.now().strftime("%H:%M:%S"), msg))
    idx_f, idx_w = open(out_dir / "index.csv", "w", newline=""), None
    t0, res, n_fail = time.time(), [], 0
    try:
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, jobs, chunksize=2)):
                res.append(r); n_fail += r["status"] != "ok"
                row = _row(r)
                if idx_w is None:      # columns from the first row; later rows with extra keys are written without them
                    idx_w = csv.DictWriter(idx_f, fieldnames=list(row), extrasaction="ignore"); idx_w.writeheader()
                idx_w.writerow(row); idx_f.flush()
                if (i + 1) % save_every == 0:
                    pickle.dump(res, open(out_dir / "results_partial.pkl", "wb"))
                if (i + 1) % progress_every == 0 or i + 1 == len(jobs):
                    el = time.time() - t0
                    line = "%d/%d  %.0fs elapsed, ~%.0fs left, %d failed" % (i + 1, len(jobs), el, el / (i + 1) * (len(jobs) - i - 1), n_fail)
                    print("  " + line, flush=True); log.write("%s  %s\n" % (datetime.now().strftime("%H:%M:%S"), line))
    finally:
        idx_f.close()
        pickle.dump(res, open(out_dir / ("results.pkl" if len(res) == len(jobs) else "results_partial.pkl"), "wb"))
        log.write("%s  %s: %d/%d runs, %d failed, %.0fs\n" % (datetime.now().strftime("%H:%M:%S"),
                  "done" if len(res) == len(jobs) else "STOPPED", len(res), len(jobs), n_fail, time.time() - t0))
        log.close()
    print("done in %.0fs, %d failed" % (time.time() - t0, n_fail), flush=True)
    return out_dir, res


def progress(out_dir):
    """Last lines of progress.log, for checking on a run from another notebook or terminal."""
    p = Path(out_dir) / "progress.log"
    return p.read_text().splitlines()[-3:] if p.exists() else ["no progress.log (run started with an older mc.py?)"]


def list_runs():
    """All Monte Carlo folders with their size, status and note."""
    rows = []
    for d in sorted(OUTPUT_ROOT.glob("acq_mc_*")):
        try:
            c = json.load(open(d / "mc_config.json"))
        except Exception:
            continue
        status = "complete" if (d / "results.pkl").exists() else ("partial" if (d / "results_partial.pkl").exists() else "running or empty")
        rows.append((d.name, len(c.get("scenarios", [])), c.get("seeds"), status, c.get("note", ""),
                     c.get("provenance", {}).get("git_commit", "")[:8]))
    return rows


def load_mc(out_dir):
    out_dir = Path(out_dir)
    return json.load(open(out_dir / "mc_config.json")), pickle.load(open(out_dir / "results.pkl", "rb"))


def latest_mc_dir():
    """Newest complete Monte Carlo folder (one that has results.pkl)."""
    dirs = sorted(d for d in OUTPUT_ROOT.glob("acq_mc_*") if (d / "results.pkl").exists())
    return dirs[-1] if dirs else None


if __name__ == "__main__":
    import argparse
    from scenarios import sample_scenarios
    ap = argparse.ArgumentParser(description="Monte Carlo of sampling rules on random disc layouts and start offsets")
    ap.add_argument("--layouts", type=int, default=24)
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--scenario-seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="2 layouts x 1 start x 1 seed (smoke test)")
    a = ap.parse_args()
    if a.quick:
        a.layouts, a.starts, a.seeds = 2, 1, [0]
    sc, rep = sample_scenarios(a.layouts, a.starts, seed=a.scenario_seed)
    print(rep)
    run_mc(sc, rep, seeds=a.seeds, M=a.M, workers=a.workers)
