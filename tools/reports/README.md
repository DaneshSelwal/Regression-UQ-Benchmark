# Report tools

Scripts that turn the stored results (`examples/<dataset>_uncertainty_analysis/*/results/`) into
the per-dataset reports in `examples/<dataset>_uncertainty_analysis/report/`, the dataset READMEs and the cross-dataset figures. They read
only the Excel files, executed notebooks, `best_params.json` and the results READMEs; no model is
re-run.

| Script | Purpose |
|---|---|
| `build_summary.py <repo> <out_dir> [dataset ...]` | Extracts the headline numbers of every notebook into `<out_dir>/<dataset>.json`. |
| `analysis.py` | Builds the coverage/width table of every model × interval method, the sampling tolerance and the recommendation rule. |
| `figures.py` | Matplotlib figures (PNG for READMEs, PDF for the papers). |
| `make_reports.py <repo> dataset ...` | Writes `examples/<dataset>_uncertainty_analysis/report/` (LaTeX, figures, PDF via [tectonic](https://tectonic-typesetting.github.io)) and `examples/<dataset>_uncertainty_analysis/README.md`. |
| `cross.py <repo> dataset ...` | Prints the cross-dataset table and writes `docs/figures/*_heatmap.png`. |
| `study.py <repo>` | Cross-dataset tables `results/benchmark_*.csv` and figures `docs/figures/fig_*.png/pdf` (pipeline, datasets, conformal explainer, validity tolerance, family validity, model-based coverage, ranking, ACP/HCM, recommended). |
| `texblocks.py` | Shared LaTeX text: set-up and notation, methods with maths, evaluation protocol, limitations, future work. |
| `paper_benchmark.py <repo>` | The cross-dataset paper `papers/benchmark/`. |
| `readme_figures.py <repo> [dataset]` | The six figures of the main README's case study, from `summary/<dataset>.json`, into `docs/figures/<dataset>/`. |
| `references.bib` | Bibliography used by every report. |

`make_reports.py` also writes a README in every phase folder (`examples/<dataset>_uncertainty_analysis/<phase>/README.md`).

```bash
cd tools/reports
DS="concrete noise pile pile_settlement scour sediment_load streamflow water_quality_ewqi water_quality_wqi"
python build_summary.py ../.. summary            # all datasets
python study.py ../..                            # cross-dataset figures + results/*.csv (needed by the papers)
python cross.py ../.. $DS                        # heatmaps
python make_reports.py ../.. $DS                 # per-dataset papers + READMEs
python paper_benchmark.py ../..                  # benchmark paper
```

**Rules used in the reports.** Target coverage 90% (α = 0.1). An interval is *valid* when its
test coverage is at least 0.9 − 1.645·√(0.09/n_test). The recommended method is the narrowest
(median width over models) method that is valid for at least 75% of at least three base models;
methods whose widths are lower bounds (NexCP Full intervals that reach the edge of the label grid)
are not ranked. Extreme CP (one-sided) and ACP (learned level) are reported separately.
