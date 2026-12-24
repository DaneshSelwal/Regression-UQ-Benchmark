# How the results are produced: models and pipeline

The notebook pages show what each method found. This page shows how: which models are trained, what each one
outputs, and how that output becomes an interval, a distribution or a table. Settings are those of the v2.0
notebooks.

## 1. The pipeline at a glance

```mermaid
flowchart TB
    D["Dataset<br/>train.csv · test.csv"] --> T["01 · Optuna tuning<br/>10 regressors<br/>5-fold CV on train only"]
    T --> BP["best_params.json"]
    BP --> Q["02 · Quantile regression<br/>13 levels per model"]
    BP --> P["03 · Distributions<br/>NGBoost · PGBM · IBUG · Treeffuser"]
    BP --> C["04 · CARD<br/>diffusion guided by each model"]
    BP --> CP5["05 · Conformal<br/>split · CV+ · J+aB · CQR"]
    BP --> CP6["06 · NexCP · online · MFCS<br/>COP · Extreme CP"]
    BP --> A["07 · ACP<br/>AlphaNet learns the level"]
    D --> H["08 · HCM<br/>own network"]
    Q --> CP5
    Q & P & C & CP5 & CP6 & A & H --> R["Test set: coverage, width,<br/>CRPS, PIT, validity"]
```

Notebook 01 fixes every model's settings using the training data only; the test set is touched once, at the end
of each later notebook, to report coverage and width. Notebook 08 is independent of the tuned models.

## 2. The ten tuned regressors (notebook 01)

```mermaid
flowchart TB
    subgraph BOOST["Gradient-boosted trees: f(x) = Σ_m η·tree_m(x)"]
      direction TB
      t1["tree 1"] --> t2["tree 2<br/>fits residuals<br/>of tree 1"] --> t3["…"] --> tM["tree M"]
    end
    BOOST --> V1["XGBoost · LightGBM · CatBoost<br/>GradientBoosting · HistGB · GPBoost"]
    BOOST --> V2["NGBoost: trees boost μ and log σ<br/>→ a Gaussian per point"]
    BOOST --> V3["PGBM: leaf weights are random<br/>→ mean and variance per point"]
    RF["Random forest<br/>(tuning only)"]
    TN["TabNet<br/>attention over features"]
```

| Model | How it predicts | Extra output used later |
|---|---|---|
| XGBoost, LightGBM, CatBoost, GradientBoosting, HistGB | sum of shallow trees, each fitted to the remaining error | quantile objective (02), guide for CARD (04), point prediction for conformal (05–07) |
| GPBoost | boosted trees plus a Gaussian-process / random-effects term | same |
| NGBoost | boosts the two parameters of a Gaussian along the natural gradient | μ̂, σ̂ (03) |
| PGBM | each leaf weight has a mean and a variance; they add up over the trees | μ̂, σ̂ (03) |
| TabNet | sequential attention picks a few features at each decision step | pinball loss for quantiles (02) |
| Random forest | average of bootstrap trees | tuning only |

Each model is tuned by Optuna's AutoSampler with every pruner (and none); the setting with the lowest 5-fold CV
RMSE is kept.

## 3. From a tuned model to an interval

```mermaid
flowchart TB
    M["Tuned model f̂"] --> OOF["Out-of-fold residuals<br/>|y − f̂(x)| on training rows<br/>(model never saw the row)"]
    OOF --> Q["Conformal quantile q̂<br/>(weighted / online / e-value<br/>depending on the method)"]
    M --> PT["f̂(x) on a test point"]
    PT & Q --> I["Interval [f̂(x) − q̂, f̂(x) + q̂]"]
    I --> E["Coverage and width<br/>on the test set"]
```

Conformal methods (05, 06) never retrain the model for a test point, except NexCP Full and MFCS Full, which refit
it with candidate labels or revealed test points. ACP (07) adds a small network, AlphaNet (32 ReLU units, sigmoid
output), that chooses the level α̃ (one per regressor and dataset).

## 4. Quantile regression and CQR (notebooks 02, 05)

```mermaid
flowchart TB
    X["x"] --> q05["model τ = 0.05"] & q50["… 13 levels …"] & q95["model τ = 0.95"]
    q05 & q50 & q95 --> S["Sort (rearrangement)<br/>→ no crossing"]
    S --> RAW["Raw interval<br/>[q̂0.05, q̂0.95] (02)"]
    RAW --> CQR["CQR: widen or shrink by<br/>conformal q̂ (05)"]
```

Thirteen separate models per regressor, one per quantile level, each trained with the pinball loss.

## 5. CARD diffusion (notebook 04)

```mermaid
flowchart TB
    G["Guide f̂(x)<br/>(any tuned model)"] --> N["Noise predictor ε_θ<br/>3 time-conditioned layers × 128"]
    X["x"] --> N
    YT["y_t (noisy target)"] --> N
    TT["step t"] --> N
    N --> REV["Reverse process<br/>T = 1000 steps"]
    REV --> S["1000 samples of Y | x<br/>→ mean, std, interval, CRPS"]
```

Trained for 5000 epochs (batch 32, learning rate 10⁻³, EMA of the weights). The forward process pulls the target
toward the guide prediction while adding noise; the network learns to undo it.

## 6. Hyperspherical confidence mapping (notebook 08)

```mermaid
flowchart TB
    X["x"] --> NET["MLP: 3 × 20 LeakyReLU"]
    NET --> R["R̂ (magnitude)"]
    NET --> D["d̂ (2-D direction)"]
    R & D --> P["prediction from R̂ · d̂"]
    D --> U["σ̂ = |R̂| · √| ‖d̂‖² − 1 |<br/>× one calibrated scale"]
```

The target y is lifted to (y, y); the network predicts its length and direction. When the predicted direction
falls inside the unit circle, the network is unsure, and that gap becomes σ̂. Trained for up to 5000 epochs with
early stopping (patience 200).

## 7. Where each result comes from

| Notebook page | Model(s) used | What is computed |
|---|---|---|
| 01 Tuning | 10 regressors | CV and test RMSE, SHAP / LIME importance |
| 02 Quantile regression | 13 quantile models per regressor | raw 90% interval, crossing rate, CRPS |
| 03 Distributions | NGBoost, PGBM, IBUG, Treeffuser | Gaussian 90% interval, CRPS, PIT |
| 04 CARD | diffusion network guided by each regressor | sample-based interval, CRPS, PIT |
| 05 Conformal | each tuned regressor (+ quantile models for CQR) | 6 conformal intervals |
| 06 NexCP / online | each tuned regressor, out-of-fold residuals | 16 methods, incl. online and one-sided |
| 07 ACP | each tuned regressor + AlphaNet | learned level, e-value interval |
| 08 HCM | own MLP | σ̂-based intervals, calibration |
