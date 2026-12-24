---
title: "Split conformal and CQR"
description: >-
  Split conformal prediction and conformalized quantile regression: derivation, proof of the coverage guarantee, worked
  examples, and how MAPIE and PUNCC compute them in the notebooks.
---

# Split conformal prediction and CQR

*Used in [notebook 5](../methods/05_conformal_mapie_puncc.md) (MAPIE and PUNCC).*

## Split conformal

### Idea

Hide half of the training rows from the model. Look at how wrong the model is on the hidden half. Promise that new errors will
be no larger than about 90% of those.

### Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $\mathcal I_1$, $\mathcal I_2$ | rows used to fit; rows used to calibrate, with $\lvert\mathcal I_2\rvert=m$ |
| $s(x,y)=\lvert y-\hat f(x)\rvert$ | score: how badly $y$ disagrees with the prediction at $x$ |
| $\hat q$ | $k$-th smallest calibration score, $k=\lceil(m+1)(1-\alpha)\rceil$ |

The only assumption is that the calibration rows and the test row are exchangeable. Nothing is assumed about $\hat f$, about
the distribution of the errors, or about the sample size.

### Derivation

1. Fit $\hat f$ on $\mathcal I_1$. From now on treat it as a fixed function.
2. Compute $s_i=s(X_i,Y_i)$ for $i\in\mathcal I_2$. A fixed function applied to exchangeable rows gives exchangeable numbers,
   so $s_1,\dots,s_m$ and the unknown test score $s_{m+1}$ are exchangeable.
3. By the [rank lemma](foundations.md#the-rank-lemma), $\Pr(s_{m+1}\le\hat q)\ge k/(m+1)\ge1-\alpha$.
4. Turn the statement about the score into a statement about $Y$. The set of all $y$ whose score would be acceptable is

$$
\hat C(x)=\{y:\ s(x,y)\le\hat q\}=\{y:\ \lvert y-\hat f(x)\rvert\le\hat q\}=[\hat f(x)-\hat q,\ \hat f(x)+\hat q].
$$

Step 4 is the step that is easy to miss. The interval is not "the prediction plus some noise". It is **the list of all answers
that would not look unusual**, given how this model has erred before.

### Guarantee

!!! abstract "Theorem (Vovk et al. 2005; Papadopoulos et al. 2002; Lei et al. 2018, Thm 2.2)"
    If the calibration rows and the test row are exchangeable, then $\Pr\{Y_{n+1}\in\hat C(X_{n+1})\}\ge1-\alpha$. If the
    scores almost surely have no ties, the probability is also below $1-\alpha+\frac{1}{m+1}$.

**Proof.** By step 4, $Y_{n+1}\in\hat C(X_{n+1})$ holds exactly when $s_{m+1}\le\hat q$. Apply the rank lemma conditionally on
$\mathcal I_1$, then average over $\mathcal I_1$. The upper bound is the no-ties case of the lemma. $\blacksquare$

### Worked example

$m=19$ and $\alpha=0.1$ give $k=\lceil20\times0.9\rceil=18$. If the three largest calibration errors are $4.2$, $5.0$ and
$7.9$ MPa, the 18th smallest is $\hat q=5.0$. With $\hat f(x)=30$ the interval is $[25.0,\ 35.0]$.

The largest error, 7.9, has no influence. If it were 79 the interval would be the same. The interval says where 90% of the errors
lie and nothing about how bad the other 10% are; that is the job of [Extreme CP](extreme.md).

### How to read the result

* Every row gets the **same width** $2\hat q$. A narrow split conformal interval means that the *model* is accurate on unseen
  rows, not that this particular row is easy.
* A better model gives a narrower interval at the same coverage. Under conformal prediction, comparing widths is comparing models.

### When it fails

* Drift between calibration and test rows (see [Foundations](foundations.md#when-the-foundation-fails)).
* **Noise that varies with $x$.** Average coverage is still right, but quiet regions are over-covered and noisy ones under-covered.
  CQR addresses this.
* **Small samples.** Half of the rows are spent on calibration, so the model is weaker, and $\hat q$ is a noisy estimate. CV+ and
  J+aB address this.

### What the code does

The notebook runs two implementations that share a name but not a construction.

**PUNCC `SplitCP`** is the textbook method. Each row is sent to the fitting or the calibration part with probability ½ (`fit_ratio=0.5`). It refits the model on the first part, scores the second,
uses the **same** model as the centre, and takes the quantile at level $(1-\alpha)(1+1/m)$, which is rank
$\lceil(m+1)(1-\alpha)\rceil$. The theorem applies as stated.

**MAPIE 0.6 `method="base"` with one predefined split** differs in two ways:

1. *Centre.* The scores come from the model fitted on half of the rows, but the interval is centred on
   `single_estimator_`, which MAPIE fits on **all** training rows. That model has seen the calibration rows, so the test score
   $\lvert Y-\hat f_{\text{all}}(X)\rvert$ and the calibration scores $\lvert Y_i-\hat f_{\text{half}}(X_i)\rvert$ are not
   exchangeable, and step 2 of the derivation does not hold exactly. In practice this usually errs on the safe side: a model
   trained on twice the data tends to make smaller errors than the ones used to calibrate it, so the interval tends to be too wide.
   That is a tendency, not a theorem.
2. *Rank.* MAPIE 0.6 uses `quantile(scores, 1 - alpha, method="higher")`, which picks rank $\lceil(m-1)(1-\alpha)\rceil+1$. For
   $m=94$ that is 85, where the conformal rank is 86. Taken alone, this lowers the guaranteed level from 90% to
   $85/95=89.5\%$.

On Concrete the two implementations differ in the direction the first point suggests. With LightGBM, MAPIE split covers 94.7%
with width 13.4 MPa and PUNCC split covers 85.3% with width 9.1 MPa. They also use different random halves, so part of the
difference is the luck of the split.

---

## Conformalized quantile regression (CQR)

### Idea

Split conformal gives every row the same width. CQR starts from a band that already varies with $x$, made of a low and a high
[quantile model](quantile-regression.md), and applies one conformal correction that makes the whole band honest.

### Symbols and assumptions

$\hat q_{\alpha/2}$ and $\hat q_{1-\alpha/2}$ are quantile models fitted on $\mathcal I_1$ (levels 0.05 and 0.95). The assumption
is again exchangeability only. The quantile models may be wrong.

### Derivation

1. We need a score that is large when $y$ is outside the band. Measure the signed distance to the nearer edge:

    $$
    s(x,y)=\max\bigl\{\hat q_{\alpha/2}(x)-y,\ \ y-\hat q_{1-\alpha/2}(x)\bigr\}.
    $$

    Above the band the second term is positive, below the band the first is, and inside the band both are negative. So $s>0$ means
    "outside, by this much" and $s<0$ means "inside, with this much room".

2. Compute $s_i$ on the calibration rows and take $\hat q=s_{(k)}$ with the usual $k$. Note that $\hat q$ may be **negative**.

3. Solve for the acceptable $y$. A maximum is at most $\hat q$ exactly when both terms are:

    $$
    s(x,y)\le\hat q
    \iff \hat q_{\alpha/2}(x)-y\le\hat q\ \text{ and }\ y-\hat q_{1-\alpha/2}(x)\le\hat q ,
    $$

    $$
    \hat C(x)=\bigl[\hat q_{\alpha/2}(x)-\hat q,\ \ \hat q_{1-\alpha/2}(x)+\hat q\bigr].
    $$

The correction moves both edges by the **same number of units** everywhere. The *shape* of the band comes entirely from the
quantile models; only its overall size is corrected.

### Guarantee

!!! abstract "Theorem (Romano, Patterson & Candès 2019, Thm 1)"
    Under exchangeability $\Pr\{Y_{n+1}\in\hat C(X_{n+1})\}\ge1-\alpha$, and at most $1-\alpha+\frac{1}{m+1}$ if the scores have
    no ties.

**Proof.** Step 3 shows that $Y_{n+1}\in\hat C(X_{n+1})$ is the event $s_{m+1}\le\hat q$. The score is a fixed function given
$\mathcal I_1$, so the rank lemma applies word for word. $\blacksquare$

The proof never uses that $\hat q_{0.05}$ is a 5% quantile. That affects the width, not the coverage.

### Worked example

Nine calibration rows, $\alpha=0.2$, scores (MPa): $-6,\ -4,\ -3,\ -2,\ -1,\ 0.5,\ 1,\ 2,\ 5$. Here $k=\lceil10\times0.8\rceil=8$
and $\hat q=2$. A raw band $[29,\ 41]$ becomes $[27,\ 43]$: the quantile models were over-confident, and the band is widened by 2
on each side. If the 8th smallest score had been $-1$, the band would have shrunk to $[30,\ 40]$.

### How to read the result

Average width = average raw width $+\ 2\hat q$. On Concrete, CQR is valid but wide: with LightGBM it covers 96.8% with a width of
38.1 MPa, where split conformal needs 9–13 MPa. The guarantee repairs coverage; it cannot repair quantile models that were fitted on
about 94 rows.

### When it fails

* **Weak quantile models** give a valid but useless band, as above.
* **One very bad region.** A single $\hat q$ serves all rows, so a few rows with a badly placed band widen the band everywhere.
* Coverage may be unbalanced: all the misses can be on one side. Romano et al. (Thm 2) give a version with a separate correction for
  each side, at the price of a wider band. It is not used here.

### What the code does

`QuantileModel` obtains the two quantiles in the way each regressor allows:

| Regressor | How the 5% and 95% quantiles are obtained in notebook 5 |
|---|---|
| LightGBM, GPBoost, XGBoost, GradientBoosting, CatBoost, TabNet | trained with the pinball loss |
| NGBoost | quantiles of its fitted Gaussian |
| PGBM | empirical quantiles of its sampled forecasts |
| HistGradientBoosting (`pgbm.sklearn`) | $\hat\mu+\hat\sigma\,\Phi^{-1}(\tau)$ from its predicted mean and standard deviation |

Half of the training rows fit the quantile models and the other half calibrate (`test_size=0.5`). PUNCC uses the exact conformal rank,
so the theorem applies.

## References

Papadopoulos et al. (2002), *Inductive confidence machines for regression*, ECML. Vovk, Gammerman & Shafer (2005). Lei et al. (2018),
JASA 113. Romano, Patterson & Candès (2019), *Conformalized quantile regression*, NeurIPS. Taquet et al. (2022), *MAPIE*. Mendil,
Mossina & Vigouroux (2023), *PUNCC*, COPA. Library behaviour was read from the source code of MAPIE 0.6.0 and PUNCC 0.8.0.
