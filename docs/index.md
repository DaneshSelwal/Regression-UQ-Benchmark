---
title: Overview
description: >-
  Reproducible benchmark of more than thirty uncertainty-quantification methods for tabular regression —
  conformal prediction, quantile regression, predictive distributions, CARD, online conformal and learned
  coverage — wrapped around nine tuned regressors on nine engineering and environmental datasets.
---

# Regression Uncertainty Quantification Benchmark

**How far can a regression prediction be trusted?** This benchmark attaches a calibrated **90% prediction interval**
to the predictions of nine tuned regressors (XGBoost, LightGBM, CatBoost, GPBoost, HistGradientBoosting,
GradientBoosting, NGBoost, PGBM, TabNet) with more than thirty uncertainty-quantification (UQ) methods from five
families: quantile regression, predictive distributions (NGBoost, PGBM, IBUG, Treeffuser, CARD), split and
resampling conformal prediction (split CP, CV+, jackknife+-after-bootstrap, CQR), weighted and online conformal
prediction (NexCP, ACI, FACI, SF-OGD, SAOCP, COP, Extreme CP), and learned or single-network uncertainty (adaptive
coverage policies, hyperspherical confidence mapping).

<div class="grid cards" markdown>

- **Case study — [Concrete compressive strength](concrete.md)**
  189 / 95 mixes, 7 mix-design variables; which regressor gives valid and sharp intervals under each method.

- **[Pipeline & evaluation](pipeline.md)**
  Eight notebooks, one tuned parameter set, coverage judged with a sample-size-aware validity threshold.

- **[Method guides](methods/index.md)**
  Theory, equations and settings of every method, with worked examples.

- **[Reproducibility](reproducibility.md)**
  Executed notebooks with all outputs, Excel results, and a registry of every Kaggle run.

</div>

## Research questions

| # | Question |
|:-:|---|
| Q1 | How accurate is each regressor as a point predictor? |
| Q2 | Does each regressor give valid 90% intervals under each UQ method? |
| Q3 | Among valid intervals, which regressor gives the sharpest (narrowest) intervals? |
| Q4 | Do model-based intervals (quantile regression, predictive distributions) reach their nominal coverage for each regressor? |

**Scope.** Tabular, single-output regression. Each dataset has one fixed train/test split. Every interval method targets
90% coverage ($\alpha = 0.1$), except HCM, which reports Gaussian 1σ/2σ/3σ intervals.

## Why the results can be trusted

* **Verified implementations.** Every method was checked against its publication and, where available, the authors'
  reference code. Each correction is marked `# FIX <id>` in the code and documented in the
  [v2.0 corrections](CHANGELOG_FIXES.md).
* **No test-set leakage.** Hyperparameters are selected by 5-fold cross-validation on the training set; the test set is
  used once, for evaluation.
* **Sample-size-aware validity.** Coverage is judged with a one-sided binomial tolerance, so that small test sets are not
  penalised for sampling variation ([evaluation protocol](pipeline.md#evaluation-protocol)).
* **Full provenance.** Every number comes from an executed notebook stored next to its Excel outputs, with its Kaggle run
  recorded in the [run registry](KAGGLE_RUNS.md).

## Headline result (Concrete)

<figure markdown="span">
  ![Coverage against width for every regressor and approach on Concrete](figures/concrete/fig6_coverage_vs_width_summary.png)
  <figcaption markdown="span">**Figure.** Coverage against interval width for every regressor combined with every UQ approach on
  the Concrete test set (95 mixes). Conformal prediction gives valid intervals of roughly 9–14 MPa for every gradient-boosted
  regressor; quantile regression, predictive distributions and CARD mostly under-cover. Details: [case study](concrete.md).</figcaption>
</figure>

## Where things are

| What | Where |
|---|---|
| Generalised notebooks (no outputs) and method guides | [`notebooks/`](https://github.com/DaneshSelwal/Regression-UQ-Benchmark/tree/version2.0/notebooks) |
| Concrete case study: data, executed notebooks, Excel results | [`notebooks/concrete_uncertainty_analysis/`](https://github.com/DaneshSelwal/Regression-UQ-Benchmark/tree/version2.0/notebooks/concrete_uncertainty_analysis) |
| Eight additional datasets | [`examples/`](https://github.com/DaneshSelwal/Regression-UQ-Benchmark/tree/version2.0/examples) — see [Additional datasets](datasets.md) |
| Input data on Kaggle | dataset `daneshselwal/reguq-uq-data` |
| Report and figure generators | [`tools/reports/`](https://github.com/DaneshSelwal/Regression-UQ-Benchmark/tree/version2.0/tools/reports) |

## Keywords

Uncertainty quantification · conformal prediction · prediction intervals · tabular regression · quantile regression ·
probabilistic regression · conformalized quantile regression (CQR) · CV+ and jackknife+ · online conformal prediction
(ACI, FACI, SF-OGD, SAOCP) · weighted conformal prediction (NexCP) · CARD diffusion · NGBoost · PGBM · IBUG ·
Treeffuser · gradient boosting (XGBoost, LightGBM, CatBoost, GPBoost) · TabNet · MAPIE · PUNCC · Optuna ·
calibration · CRPS · civil, geotechnical, hydraulic and environmental engineering.
