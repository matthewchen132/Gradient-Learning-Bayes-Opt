# Automatica paper: everything in one place

"Active Learning of Control Barrier Functions via Gaussian Processes" (journal version of the CDC 2025 paper). State of 20 Nov 2026.

| Folder | Content |
|---|---|
| `paper/` | The paper: `autosam.tex`, `autosam.bib`, class files, figures, and the compiled `autosam.pdf` (18 pages). Compile with `pdflatex autosam`, `bibtex autosam`, `pdflatex autosam` twice. |
| `simulation/` | Simulation code, raw results and logs. See `simulation/README.md`. Includes the runs with the acquisition rule of the earlier draft, which are not in the paper. |
| `checks/` | Scripts that check statements of the paper: the identities in the proof of Theorem 2 (`check_merged_proof.py`), the recursion of Lemma 2 (`check_rho.py`), the implementation of the earlier acquisition rule (`check_orig.py`), first use of symbols (`firstuse.py paper/autosam.tex`), and earlier checks (`checks.py`, `checks2.py`). |
| `original_acquisition_function/` | Equations (13)-(19) of the earlier draft, in the notation of that draft. |
| `earlier_versions/` | The paper before each editing step (`autosam_before_*.tex`), the source as first received (`autosam_original.tex`), the version before the referee-style review and drafts of proofs. `edit_scripts/`: the scripts that applied the edits, with `replay_edits.py` to rerun them on copies. `helper_scripts/`: first versions of checks and design scripts. `simulation_before_earlier_rule/`: the simulation code before the rule of the earlier draft was added. |
| `notes/` | `decisions_log.md` (structure, notation, decisions, open items) and `revision_notes.md` (response to the referee-style report; it uses the equation numbers of 17 Nov). |
| `slides/` | Figures of the slide deck (`idea_figures/`: PDF, PNG, and `source/` with `build_all.sh`), and a copy of the deck data. |

## Notes

- Every script uses paths relative to its own location, so the folder can be moved as a whole. Run each script from its own folder. Python 3 with numpy, scipy and matplotlib; `sympy` for `checks/check_rho.py`, `mpmath` for the tau_Q checks, `clarabel` for `simulation/test_socp.py`.
- `earlier_versions/edit_scripts/replay_edits.py` reruns the edit scripts on copies of the stored versions and compares the results. The edit scripts do not change `paper/autosam.tex` unless that path is passed to them.
- `slides/idea_figures/source/build_all.sh` rebuilds the ten figures into `source/out/`. It needs pdflatex with TikZ and mathpazo.
- Raw results are Python pickles. `python3 make_table.py` in `simulation/` prints the tables and every number quoted in Section 7. The full batches take about 15 minutes (`batch.py rkhs`) and 8 minutes (`replay.py rkhs`) on 2 cores.
- Not included: the PDFs you uploaded (the earlier draft, reference papers), compile logs, page images, and older delivery packages, which are superseded by `paper/` and `earlier_versions/`.
