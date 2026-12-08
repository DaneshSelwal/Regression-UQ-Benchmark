---
title: "Case study: Concrete compressive strength"
description: >-
  Prediction intervals for concrete compressive strength: nine tuned regressors compared under 20 conformal methods, quantile regression, predictive distributions, CARD and adaptive coverage policies.
---

# Case study: Concrete compressive strength

All numbers in this section are read from the executed notebooks and Excel files in
[`notebooks/concrete_uncertainty_analysis/`](https://github.com/DaneshSelwal/Regression-UQ-Benchmark/tree/version2.0/notebooks/concrete_uncertainty_analysis). The comparison is between
**regressors**: for each UQ method, which model gives valid and sharp intervals.

## Dataset

| Property | Value |
|---|---|
| Domain | Civil engineering: concrete mix design |
| Source | Provided by the project supervisor; original source to be documented |
| Target | Compressive strength (`str`, MPa) |
| Features (7) | Seven mix-design variables (see below) |
| Train / test | 189 / 95 |
| Test target | mean 36.2 MPa, standard deviation 10.0 MPa, range 21.6–65.3 MPa |
| Validity threshold (n = 95) | 84.9% |

| Column | Interpreted meaning | Range (train + test) |
|---|---|---|
| `C` | Cement content (kg/m³) | 220–600 |
| `mp` | Mineral powder content (kg/m³) | 0–200 |
| `FA` | Fine aggregate content (kg/m³) | 0–975 |
| `CA` | Coarse aggregate content (kg/m³) | 525–1,278 |
| `F` | Filler / fly ash content (kg/m³) | 0–220 |
| `W_P` | Water-to-powder ratio | 0.28–0.57 |
| `Adm` | Chemical admixture (superplasticiser) dosage | 0–4,095 ¹ |

The meanings are inferred from the column codes and value ranges; the water-to-powder ratio suggests self-compacting
concrete mixes. They have not been confirmed against the original data record.
¹ All values but one are at most 10.3; a single training row has 4,095, probably a data-entry error, and is kept as supplied.

## Point accuracy of the regressors

Tuned with Optuna (AutoSampler) by 5-fold CV on the training set; the pruner shown is the one selected for each model.
Ranked by test RMSE (Kaggle run `REG22_11_2026_17_57`).

| Regressor | Pruner | CV RMSE (MPa) | Test RMSE (MPa) | Test r |
|---|---|--:|--:|--:|
| HistGradientBoosting | Hyperband | 4.14 | **2.81** | 0.960 |
| LightGBM | Hyperband | 3.87 | 2.89 | 0.958 |
| XGBoost | Wilcoxon | 3.85 | 2.89 | 0.958 |
| CatBoost | None | **3.66** | 2.99 | 0.954 |
| PGBM | Wilcoxon | 3.85 | 3.04 | 0.953 |
| GPBoost | Wilcoxon | 3.97 | 3.18 | 0.948 |
| NGBoost | Median | 3.79 | 3.19 | 0.948 |
| GradientBoosting | Median | 3.78 | 3.26 | 0.945 |
| RandomForest | Wilcoxon | 4.43 | 3.39 | 0.943 |
| TabNet | Hyperband | 7.29 | 5.75 | 0.826 |

The eight boosted-tree models lie within 0.45 MPa of each other on the test set; TabNet is about twice as far from the
target. The CV and test rankings do not agree (CatBoost is best in CV, HistGradientBoosting on the test set), which with 95
test points is within sampling variation.

<figure markdown="span">
  ![Bar chart of test RMSE for each regressor](figures/concrete/fig1_point_accuracy.png)
  <figcaption>Bar chart of test RMSE for each regressor.</figcaption>
</figure>

## Regressor comparison under conformal prediction

Twenty two-sided conformal methods (6 from notebook 5, 14 from notebook 6), applied to each of the nine regressors. Ranked
by median valid width.

| Rank | Regressor | Test RMSE | Valid methods | Coverage range | Median width (MPa) | Relative width | Narrowest valid interval (width, coverage) |
|:-:|---|--:|:-:|:-:|--:|--:|---|
| 1 | **HistGradientBoosting** | 2.81 | 20 / 20 | 85.3% – 97.9% | **10.98** | **1.09** | COP (8.69, 89.5%) |
| 2 | LightGBM | 2.89 | 20 / 20 | 85.3% – 96.8% | 11.31 | 1.13 | PUNCC split CP (9.07, 85.3%) |
| 3 | NGBoost | 3.19 | 20 / 20 | 87.4% – 95.8% | 11.39 | 1.13 | MFCS Full (9.60, 90.5%) |
| 4 | CatBoost | 2.99 | 20 / 20 | 87.4% – 98.9% | 11.63 | 1.16 | PUNCC split CP (9.77, 87.4%) |
| 5 | PGBM | 3.04 | 20 / 20 | 88.4% – 97.9% | 11.77 | 1.17 | MFCS Full (10.00, 91.6%) |
| 6 | XGBoost | 2.89 | 20 / 20 | 88.4% – 96.8% | 11.84 | 1.18 | MAPIE CV+ (9.90, 89.5%) |
| 7 | GPBoost | 3.18 | 20 / 20 | 85.3% – 97.9% | 11.92 | 1.19 | Online J+aB (10.57, 92.6%) |
| 8 | GradientBoosting | 3.26 | 19 / 20 | 82.1% – 96.8% | 13.82 | 1.38 | MFCS Full (10.96, 90.5%) |
| 9 | TabNet | 5.75 | 19 / 20 | 70.5% – 100.0% | 24.79 | 2.47 | MAPIE split CP (20.75, 90.5%) |

The only invalid conformal intervals are AlphaNet conformal on GradientBoosting (82.1%) and on TabNet (70.5%).

<figure markdown="span">
  ![Interval widths of the 20 conformal methods for each regressor](figures/concrete/fig2_interval_width_by_model.png)
  <figcaption>Interval widths of the 20 conformal methods for each regressor.</figcaption>
</figure>

Read the figure row by row: the tighter and further left a row sits, the sharper that regressor's intervals. The seven boosted-tree rows overlap almost completely; GradientBoosting is shifted right, and TabNet is roughly twice as wide.

**Which regressor is sharpest under each method.** For every conformal method, the regressor with the narrowest valid
interval and the runner-up:

| Method | Narrowest regressor | Width (MPa) | Coverage | Runner-up (width) |
|---|---|--:|--:|---|
| MAPIE split CP | LightGBM | 13.38 | 94.7% | NGBoost (14.24) |
| MAPIE CV+ | XGBoost | 9.90 | 89.5% | CatBoost (10.37) |
| MAPIE J+aB | HistGradientBoosting | 9.97 | 86.3% | LightGBM (10.25) |
| PUNCC split CP | LightGBM | 9.07 | 85.3% | CatBoost (9.77) |
| PUNCC CV+ | CatBoost | 11.19 | 93.7% | LightGBM (11.33) |
| PUNCC CQR | HistGradientBoosting | 23.00 | 96.8% | NGBoost (24.63) |
| NexCP split | HistGradientBoosting | 11.49 | 94.7% | LightGBM (12.02) |
| NexCP J+aB | HistGradientBoosting | 9.84 | 87.4% | NGBoost (10.47) |
| NexCP CV+ | HistGradientBoosting | 12.11 | 90.5% | LightGBM (13.05) |
| Online split | HistGradientBoosting | 10.94 | 92.6% | PGBM (11.45) |
| Online CV+ | HistGradientBoosting | 11.02 | 91.6% | LightGBM (11.71) |
| Online J+aB | HistGradientBoosting | 9.78 | 87.4% | NGBoost (10.25) |
| ACI | HistGradientBoosting | 9.49 | 90.5% | LightGBM (10.19) |
| FACI | HistGradientBoosting | 9.50 | 89.5% | LightGBM (9.50) |
| SF-OGD | CatBoost | 10.39 | 90.5% | XGBoost (11.56) |
| SAOCP | HistGradientBoosting | 11.27 | 90.5% | LightGBM (11.46) |
| MFCS split | HistGradientBoosting | 10.94 | 92.6% | PGBM (11.45) |
| MFCS full | NGBoost | 9.60 | 90.5% | PGBM (10.00) |
| COP | HistGradientBoosting | 8.69 | 89.5% | LightGBM (9.10) |
| AlphaNet conformal | CatBoost | 9.89 | 88.4% | PGBM (10.07) |
| *NexCP full* ¹ | *HistGradientBoosting* | *7.87* | *87.4%* | *PGBM (8.67)* |
| *Extreme CP (one-sided)* ² | *XGBoost* | *6.84* | *90.5%* | *LightGBM (6.95)* |

¹ Not ranked: for every regressor between 7 and 66 of the 95 intervals reach the edge of the label grid, so the widths are
lower bounds. ² One-sided interval; widths are not comparable with two-sided ones. Extreme CP is valid for all nine
regressors (90.5%–93.7%).

HistGradientBoosting gives the narrowest valid interval for 13 of the 20 ranked methods, CatBoost for 3, LightGBM for 2, and
XGBoost and NGBoost for 1 each.

<figure markdown="span">
  ![Number of conformal methods for which each regressor is narrowest](figures/concrete/fig3_narrowest_regressor_count.png)
  <figcaption>Number of conformal methods for which each regressor is narrowest.</figcaption>
</figure>

## Regressor comparison under model-based and learned intervals

90% intervals from quantile regression (notebook 2), CARD guided by each regressor (notebook 4) and adaptive coverage
policies (notebook 7). **Bold ✗** marks coverage below the 84.9% validity threshold.

<figure markdown="span">
  ![Coverage of each regressor under quantile regression, CARD, conformal prediction and ACP](figures/concrete/fig4_coverage_heatmap.png)
  <figcaption>Coverage of each regressor under quantile regression, CARD, conformal prediction and ACP.</figcaption>
</figure>

Red cells fall short of 90%, blue cells exceed it. Only the conformal column is valid for every regressor; ACP over-covers, and quantile regression and CARD under-cover for almost every regressor.

| Regressor | QR coverage | QR width | QR crossing rate | CARD coverage | CARD width | ACP coverage | ACP width | ACP learned level |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| XGBoost | 90.5% | 31.67 | 79% | **60.0%** ✗ | 3.37 | 97.9% | 16.88 | 66.0% |
| LightGBM | **79.0%** ✗ | 10.35 | 98% | **57.9%** ✗ | 3.21 | 97.9% | 16.95 | 65.7% |
| CatBoost | **81.0%** ✗ | 10.63 | 98% | **48.4%** ✗ | 2.65 | 95.8% | 16.73 | 66.9% |
| GPBoost | **73.7%** ✗ | 8.05 | 99% | **27.4%** ✗ | 1.56 | 97.9% | 16.75 | 66.3% |
| HistGradientBoosting | **77.9%** ✗ | 11.34 | 100% | **50.5%** ✗ | 2.81 | 95.8% | 17.51 | 64.4% |
| GradientBoosting | **81.0%** ✗ | 12.54 | 100% | **56.8%** ✗ | 3.83 | 95.8% | 19.41 | 61.3% |
| NGBoost | **32.6%** ✗ | 1.89 | 0% | **41.1%** ✗ | 2.45 | 96.8% | 16.80 | 66.1% |
| PGBM | **16.8%** ✗ | 1.05 | 0% | **42.1%** ✗ | 2.25 | 97.9% | 17.02 | 66.1% |
| TabNet | 95.8% | 19.18 | 100% | **60.0%** ✗ | 6.55 | **84.2%** ✗ | 27.69 | 45.5% |

**Predictive distributions (notebook 3).** Gaussian 90% intervals from each distribution:

| Distribution | RMSE | Coverage | Width (MPa) | CRPS | PIT diagnosis |
|---|--:|--:|--:|--:|---|
| IBUG on LightGBM | 3.37 | 86.3% | 10.33 | 1.80 | — |
| IBUG on XGBoost | 3.25 | 95.8% | 16.35 | 1.84 | — |
| Treeffuser on GradientBoosting | 4.50 | 93.7% | 18.14 | 2.48 | Well calibrated |
| Treeffuser on GPBoost | 4.49 | 98.9% | 21.38 | 2.46 | Over-dispersed |
| Treeffuser on LightGBM | 5.34 | 100.0% | 33.41 | 3.27 | Over-dispersed |
| Treeffuser on XGBoost | 7.87 | 100.0% | 73.88 | 6.15 | Over-dispersed |
| Treeffuser on CatBoost | 12.04 | 100.0% | 320.12 | 23.33 | Over-dispersed |
| NGBoost (native) | 3.15 | **33.7%** ✗ | 1.88 | 1.87 | Under-dispersed |
| PGBM (native) | 3.03 | **21.1%** ✗ | 1.28 | 1.92 | Under-dispersed |

**Hyperspherical confidence mapping (notebook 8)** uses its own network rather than a tuned regressor: RMSE 5.62 MPa,
coverage 51.6% / 80.0% / 91.6% at 1σ / 2σ / 3σ (Gaussian ideal 68.3% / 95.4% / 99.7%), Spearman correlation between error
and predicted uncertainty 0.18.

## Findings

1. **Choice of regressor.** With a conformal wrapper, the seven gradient-boosted models (HistGradientBoosting, LightGBM,
   NGBoost, CatBoost, PGBM, XGBoost, GPBoost) give valid intervals under all 20 methods, with median widths within 9% of each
   other (10.98–11.92 MPa). **HistGradientBoosting** is the sharpest overall and under 13 of the 20 methods. It also has the
   lowest test RMSE.
2. **Point accuracy carries over to interval width.** The two weakest point predictors give the widest intervals:
   GradientBoosting (median 13.82 MPa) and TabNet (24.79 MPa, 2.3 times HistGradientBoosting).

<figure markdown="span">
  ![Test RMSE against median conformal interval width for each regressor](figures/concrete/fig5_accuracy_vs_width.png)
  <figcaption>Test RMSE against median conformal interval width for each regressor.</figcaption>
</figure>
3. **Model-based intervals depend on the regressor and mostly under-cover.** Quantile regression is valid only for XGBoost
   (90.5%, but 31.7 MPa wide) and TabNet. The tree models produce crossing quantiles at 79–100% of test points, and NGBoost and
   PGBM quantiles cover only 33% and 17%. CARD under-covers whichever regressor guides it (27–60%).
4. **Predictive distributions.** NGBoost and PGBM are strongly over-confident. IBUG on LightGBM is the sharpest valid
   distributional interval (86.3%, 10.33 MPa), close to the conformal intervals. Treeffuser is over-dispersed for every
   regressor except GradientBoosting.
5. **ACP.** Every regressor except TabNet covers 95.8–97.9% of test points, at a learned level of 61–67%, with widths of
   16.7–19.4 MPa: 40–50% wider than the conformal intervals of the same regressor.
6. **Recommendation for Concrete.** Use HistGradientBoosting (or LightGBM) with a conformal wrapper. For example, ACI gives
   90.5% coverage at 9.49 MPa with HistGradientBoosting.

## Conclusion

<figure markdown="span">
  ![Coverage against width for every regressor and approach on Concrete](figures/concrete/fig6_coverage_vs_width_summary.png)
  <figcaption>Coverage against width for every regressor and approach on Concrete.</figcaption>
</figure>

Each point is one regressor combined with one UQ approach. The useful region is the top left: coverage of at least 84.9%
(shaded band) with a small width. Conformal prediction (blue) sits there for every gradient-boosted regressor, at
roughly 9–14 MPa. Quantile regression, predictive distributions and CARD (orange) are either too narrow to cover 90% or,
when they do cover, much wider. ACP (green) covers, but at 16–19 MPa.

For the Concrete data this gives three practical conclusions:

| Question | Answer from the Concrete case study |
|---|---|
| Which regressor? | **HistGradientBoosting**: lowest test RMSE (2.81 MPa) and narrowest median conformal interval (10.98 MPa). LightGBM, NGBoost, CatBoost, PGBM, XGBoost and GPBoost are close behind (within 9%). Avoid TabNet. |
| Which kind of interval? | A **conformal** interval. It is valid for every gradient-boosted regressor; model-based intervals depend on the regressor and mostly under-cover. |
| What does this cost in width? | About **±5 MPa** around the predicted strength (a 90% interval of roughly 9.5–11 MPa), compared with a test-target standard deviation of 10.0 MPa. |

These conclusions rest on one train/test split with 95 test mixes ([limitations](reproducibility.md#limitations)); they are a starting point for model choice,
not a general ranking of methods.

## The notebooks

Each page explains one notebook (what it does, the maths, worked examples) and gives its results on Concrete.

- [01 · Hyperparameter tuning](methods/01_hyperparameter_tuning.md)
- [02 · Quantile regression](methods/02_quantile_regression.md)
- [03 · Predictive distributions](methods/03_probabilistic_distribution.md)
- [04 · CARD (diffusion)](methods/04_probabilistic_distribution_card.md)
- [05 · Conformal: MAPIE and PUNCC](methods/05_conformal_mapie_puncc.md)
- [06 · Conformal: NexCP and online](methods/06_conformal_nexcp_online.md)
- [07 · Adaptive coverage policies](methods/07_adaptive_coverage_policies.md)
- [08 · Hyperspherical confidence mapping](methods/08_hyperspherical_confidence_mapping.md)
