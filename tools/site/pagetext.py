"""Explanatory text of the notebook pages: what each notebook does and how its results are read.

The same text is used for the main study and every example dataset; the numbers on each page come from the
dataset's own summary.
"""

DOES = {
    1: """Every later notebook needs a well-tuned regressor, so this notebook chooses the hyperparameters of ten
regressors: RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost, GPBoost, HistGradientBoosting, NGBoost,
PGBM and TabNet. The search uses Optuna's AutoSampler, which selects the search strategy automatically (for example
Gaussian-process, TPE or CMA-ES sampling), with 50 trials per study.

Each trial is scored by **5-fold cross-validation on the training set only**. After every fold the trial reports
its running RMSE, so that a *pruner* can stop a hopeless trial early. Eight pruners are compared (Median, Nop,
Patient, Percentile, SuccessiveHalving, Hyperband, Threshold and Wilcoxon), giving 8 studies per regressor and 80 in
total. For each regressor the setting with the lowest cross-validated RMSE is kept, refitted on the whole training
set and evaluated **once** on the test set. The test set therefore plays no part in the choice.

The chosen settings are saved to `best_params.pkl` and `best_params.json`; notebooks 2–7 load them, so every
uncertainty method wraps exactly the same regressors. The notebook also explains the tuned models with SHAP, LIME
and an explainable boosting machine (EBM).""",
    2: """Quantile regression estimates the quantiles of the target directly instead of a single mean. Each regressor
is refitted with the **pinball (quantile) loss** at 13 quantile levels between 0.05 and 0.95, using the
hyperparameters from notebook 1. TabNet is trained with early stopping on a 20% validation split of the training
data, monitored with the pinball loss of each quantile. NGBoost and PGBM are the exception: their quantiles are read
from the predictive distribution they already provide.

The 90% prediction interval is $[\\hat q_{0.05}(x), \\hat q_{0.95}(x)]$. Because the 13 quantiles are fitted
separately, they can come out in the wrong order for a test point (*quantile crossing*); the notebook sorts them
per point before scoring and reports how often crossing happened. The quantile set as a whole is scored with the
CRPS, computed from the quantiles by spacing-weighted pinball scores.

Quantile regression has **no coverage guarantee**: the interval is only as good as the fitted quantile models,
which is why its coverage varies strongly between regressors.""",
    3: """A predictive distribution gives, for every test point, a full probability distribution of the target, from
which any interval can be read. Three families are compared, each producing a Gaussian mean $\\hat\\mu(x)$ and
standard deviation $\\hat\\sigma(x)$:

* **NGBoost** and **PGBM** (native): boosting models that predict the distribution parameters directly.
* **IBUG** on XGBoost and LightGBM: the uncertainty of a point is estimated from the targets of the training points
  that fall in the same leaves as the test point (its nearest neighbours by tree affinity).
* **Treeffuser** on five regressors: a diffusion model whose score function is learned by gradient-boosted trees.

The 90% interval is $\\hat\\mu \\pm 1.645\\,\\hat\\sigma$. The distributions are scored with the CRPS (accuracy and
sharpness of the whole distribution), the negative log-likelihood and the probability integral transform (PIT),
whose histogram shows whether a distribution is too narrow or too wide. Like quantile regression, these
distributions carry **no coverage guarantee**.""",
    4: """CARD (classification and regression diffusion) learns the conditional distribution of the target with a
denoising diffusion model that is *guided* by a point prediction. Here each tuned regressor from notebook 1
provides that guide $\\hat y_0(x)$, so every regressor gets its own CARD model.

The settings follow the official implementation: 1,000 diffusion steps with a linear noise schedule from
$10^{-4}$ to $0.02$, 5,000 training epochs with batch size 32, an exponential moving average of the weights, and
1,000 samples drawn per test point. The mean and standard deviation of the samples give a Gaussian 90% interval,
and the samples themselves give the CRPS and PIT.

CARD has **no coverage guarantee**; its interval is as reliable as the learned distribution.""",
    5: """Conformal prediction turns any regressor into an interval with a **finite-sample coverage guarantee**: if
the calibration and test points are exchangeable, the interval contains the true value with probability at least
90%, whatever the model. The notebook applies six conformal methods to each of the nine tuned regressors:

* MAPIE: **split conformal** (one calibration split), **CV+** (10 folds) and
  **jackknife+-after-bootstrap** (J+aB, 50 bootstrap models).
* PUNCC: **split conformal**, **CV+** (5 folds), and **conformalized quantile regression** (CQR), which calibrates a pair of
  quantile models at 5% and 95% instead of a symmetric band around the mean.

Split conformal and CQR guarantee at least 90% coverage (for MAPIE's split variant this holds only
approximately, see the mathematics pages); CV+ and J+aB guarantee at least $1 - 2\\alpha = 80\\%$ in
the worst case and usually reach about 90% in practice. All methods target 90% ($\\alpha = 0.1$).""",
    6: """This notebook covers conformal methods that relax exchangeability or process the test points one by one.
All of them start from **out-of-fold residuals** of the training data, so the calibration scores are honest.

* **NexCP** (split, full, CV+ and J+aB) weights the calibration residuals, giving recent or similar points more
  influence; its coverage loss is bounded by how far the data drift.
* **Online methods** (ACI, FACI, SF-OGD, SAOCP) reveal the test labels one at a time, in their stored order, and
  adapt the interval radius after each point so that the long-run coverage approaches 90%. Online CV+, online J+aB
  and MFCS full add each revealed point to the calibration data; online split and MFCS split keep one fixed radius.
* **COP** adapts the radius with a learning rate proportional to the recent range of the scores.
* **AlphaNet conformal** learns the miscoverage level with a small network, so its target is not 90%; **Extreme CP** fits a generalized
  Pareto tail to the scores and gives a one-sided upper bound.

Online methods learn from earlier test labels, so their widths are not directly comparable with those of the
split methods of notebook 5. NexCP full uses a finite grid of candidate values; intervals that reach the grid edge
are lower bounds on the true width.""",
    7: """Adaptive coverage policies (ACP) drop the fixed 90% target. A small network (AlphaNet) learns a miscoverage
level $\\tilde\\alpha$, one per regressor and dataset in this notebook, and an e-value conformal set gives an interval
with coverage of at least $1 - \\tilde\\alpha$. The training loss trades the width of the intervals against the misses; the trade-off is
set by $\\lambda$: a larger $\\lambda$ makes a miss more expensive, so the policy asks for higher coverage and wider
intervals.

The notebook runs $\\lambda \\in \\{10, 20, 50\\}$ for every regressor and reports $\\lambda = 50$ as the main result.
The realised coverage should be compared with the learned level $1 - \\tilde\\alpha$, not with 90%.""",
    8: """Hyperspherical confidence mapping (HCM) does not use a tuned regressor. A single neural network predicts the
target together with a direction vector that should lie on the unit hypersphere; how far the vector's length departs
from 1 gives a raw uncertainty, which is rescaled by one factor fitted on a validation split to a standard deviation
$\\hat\\sigma(x)$. The intervals $\\hat y \\pm k\\hat\\sigma$ for $k = 1, 2, 3$ are compared with the Gaussian ideal of
68.3%, 95.4% and 99.7%.

HCM has **no coverage guarantee**; the question is whether its $\\hat\\sigma$ is calibrated and whether it tracks the
actual error.""",
}

READ = {
    1: [
        "**CV RMSE**: the mean RMSE over the five cross-validation folds of the training set; this is the number that is minimised.",
        "**Test RMSE**: the RMSE of the refitted model on the test set, computed once. It is lower than the CV RMSE when the final model, fitted on all training data, generalises better than the fold models.",
        "**Test r**: Pearson correlation between predicted and measured test values.",
        "**Pruner chosen**: the pruner whose study reached the lowest CV RMSE for that regressor. *Nop* means no pruning.",
        "The standard deviation of the test target is the RMSE of always predicting the mean; it is the natural reference for every RMSE.",
    ],
    2: [
        "**Coverage**: the share of test points inside their 90% interval. It is judged against the **validity threshold** $0.9 - 1.645\\sqrt{0.09/n}$, the lowest coverage that is still statistically consistent with 90% on $n$ test points.",
        "**Width**: the mean distance between the upper and lower bound, in target units. Width is only meaningful for valid intervals.",
        "**Crossing rate**: the share of test points whose quantiles were out of order before sorting.",
        "**CRPS**: continuous ranked probability score of the quantile set; it rewards distributions that are both accurate and sharp. Lower is better.",
        "**NLL**: negative log-likelihood of the measured value under the distribution implied by the quantiles; lower is better, but it is very sensitive to points far outside the interval.",
    ],
    3: [
        "**Coverage** and **width** of the Gaussian 90% interval $\\hat\\mu \\pm 1.645\\hat\\sigma$, judged against the validity threshold.",
        "**CRPS** of the Gaussian distribution; lower is better and it is in target units, so it can be compared with the RMSE.",
        "**RMSE** of the predicted mean $\\hat\\mu$.",
        "**PIT diagnosis**: the PIT value $F(y)$ is uniform for a correct distribution. A U-shaped histogram means *under-dispersed* (too narrow, over-confident); a hump means *over-dispersed* (too wide).",
    ],
    4: [
        "**Coverage** and **width** of the Gaussian 90% interval from the 1,000 CARD samples per point.",
        "**CRPS** from the samples; lower is better.",
        "**PIT KS**: Kolmogorov–Smirnov distance of the PIT values from uniform; 0 is perfect calibration.",
        "**MCE / RMSCE**: mean and root-mean-square calibration error over the quantile levels; 0 is perfect.",
    ],
    5: [
        "Each cell gives **coverage / width** of the 90% interval for one regressor and one method.",
        "**Bold ✗** marks coverage below the validity threshold; only intervals without ✗ should be compared by width.",
        "For each regressor, the narrowest valid interval is the most useful one; across regressors, the median width of the valid intervals measures how sharp a regressor is under conformal prediction.",
    ],
    6: [
        "Each cell gives **coverage / width** of the 90% interval; **bold ✗** marks coverage below the validity threshold.",
        "**†** marks NexCP full intervals that reached the edge of the label grid: their width is a lower bound.",
        "**Extreme CP** gives a one-sided upper bound; its width is the distance from the prediction to the bound and is not comparable with two-sided widths.",
        "Online methods (ACI to MFCS) see the test labels one at a time; their coverage is a long-run average over the test sequence.",
    ],
    7: [
        "**Learned level**: $1 - \\tilde\\alpha$, the coverage the policy asked for. A level near 0% means the policy saturated and the result is not meaningful (⚠).",
        "**Coverage** is compared with the learned level, not with 90%. It should be at least the learned level, and is usually well above it, because the e-value bound is conservative.",
        "**Width** is the mean interval width; compare it with the conformal widths of notebooks 5 and 6 for the same regressor.",
    ],
    8: [
        "**Coverage at ±kσ̂**: share of test points within $k$ predicted standard deviations; the Gaussian ideal is 68.3%, 95.4% and 99.7%.",
        "**95% interval**: coverage and mean width of HCM's 95% interval.",
        "**Spearman / Pearson**: correlation between $\\hat\\sigma$ and the absolute error. A useful uncertainty estimate has a clearly positive correlation.",
        "**ECE**: mean gap between $\\hat\\sigma$ and the mean absolute error over bins of $\\hat\\sigma$, in target units; lower is better, but well-calibrated Gaussian errors still leave about 0.2 times the mean $\\hat\\sigma$.",
        "**RMSE, MAE, CRPS, NLL**: accuracy of HCM's own predictions and distribution.",
    ],
}
