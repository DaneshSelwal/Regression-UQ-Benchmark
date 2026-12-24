---
title: "Quantile regression"
description: >-
  Why minimising the pinball loss gives a quantile, why extreme quantiles undercover on small data, why quantiles cross and
  why sorting them helps, with proofs and worked examples.
---

# Quantile regression

*Used in [notebook 2](../methods/02_quantile_regression.md); its quantile models feed [CQR](split-cqr.md#conformalized-quantile-regression-cqr).*

## Idea

Ordinary regression asks "what is the average $Y$ here?". Quantile regression asks "which value will $Y$ stay below 95% of the time?".
It gets there by changing nothing but the **price of an error**: if being too low costs 19 times as much as being too high, the best
prediction moves up until only 5% of the truth lies above it.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $\tau\in(0,1)$ | quantile level |
| $F_x$ | distribution function of $Y$ given $X=x$ |
| $q_\tau(x)=\inf\{q:F_x(q)\ge\tau\}$ | the true conditional quantile |
| $\rho_\tau(u)=u\,(\tau-\mathbf 1\{u<0\})$ | pinball loss of the error $u=y-q$ |

Assumptions: the training and test rows follow the same distribution, and the model class is rich enough, and the sample large enough, to
learn $q_\tau(x)$. The second is the demanding one.

## Derivation

**Why this loss.** It helps to split it into a linear part and a one-sided part:

$$
\rho_\tau(y-q)=\tau\,(y-q)+(q-y)^+,\qquad (a)^+=\max(a,0).
$$

Take the expected loss as a function of $q$ and differentiate. The slope of $(q-y)^+$ is 1 when $y<q$ and 0 otherwise, so

$$
\frac{d}{dq}\,\mathbb E\,\rho_\tau(Y-q)=-\tau+\Pr(Y<q)=F(q)-\tau
$$

for a continuous $F$. The loss falls while $F(q)<\tau$ and rises once $F(q)>\tau$. The minimum is where $F(q)=\tau$: the $\tau$-quantile.
Integrating the slope from $q_\tau$ gives the exact cost of being wrong:

$$
\mathbb E\,\rho_\tau(Y-q)-\mathbb E\,\rho_\tau(Y-q_\tau)=\int_{q_\tau}^{q}\bigl(F(z)-\tau\bigr)\,dz\ \ge\ 0 .
$$

The integrand is close to zero wherever $F$ is close to $\tau$. **In the tails, where the density is low, the loss is almost flat**: a large error in
an extreme quantile costs little, so the data hardly push back. This is the root of the poor behaviour of the 5% and 95% models.

**On a finite sample.** For $N$ values and a constant prediction, the minimiser is the sample quantile: at most $N\tau$ values lie strictly below it and
at most $N(1-\tau)$ strictly above. A boosted tree does this inside each leaf. The training signal of a row is $\tau$ when it lies above the current prediction
and $\tau-1$ when it lies below, and the leaf is then set to a sample quantile of its residuals (in the implementations that refit the leaves).

**The interval.** With $\alpha=0.1$,

$$
\hat C(x)=[\hat q_{0.05}(x),\ \hat q_{0.95}(x)].
$$

If both quantiles were exact, the coverage would be $F_x(q_{0.95})-F_x(q_{0.05})=0.90$ at **every** $x$. That is stronger than what conformal prediction
promises. Nothing guarantees that they are exact.

## Guarantee

**None in finite samples.** What can be proved is asymptotic. For $N$ independent values with density $f$ at the quantile (Koenker & Bassett 1978 give the
regression version),

$$
\sqrt N\,(\hat q_\tau-q_\tau)\ \longrightarrow\ \mathcal N\Bigl(0,\ \frac{\tau(1-\tau)}{f(q_\tau)^2}\Bigr).
$$

**Sketch.** The estimate exceeds $q_\tau+h$ exactly when fewer than $N\tau$ values fall below $q_\tau+h$. That count is binomial with mean about
$N(\tau+f(q_\tau)h)$ and variance about $N\tau(1-\tau)$. Solve for $h$ with the normal approximation.

**In numbers.** For Gaussian noise with standard deviation $\sigma$ and all $N=189$ Concrete rows used for a *single* quantile, the standard error is
$0.091\sigma$ at the median and $0.154\sigma$ at the 5% level. A model that must also learn how the quantile changes with seven features has far fewer rows
per region. Only about $189\times0.05\approx9$ rows lie below the true 5% quantile in the *whole* training set.

**Why the error goes towards undercoverage.** The fitted quantiles are chosen so that about 5% of the **training** rows lie outside on each side. Those rows
helped to place the boundary. New rows did not, so more of them fall outside. This is ordinary overfitting, seen through the pinball loss.

## Quantile crossing, and why sorting is safe

Thirteen levels are fitted as thirteen separate models. Nothing ties them together, so $\hat q_{0.10}(x)<\hat q_{0.05}(x)$ can happen, which no distribution allows. The
notebook sorts the 13 values of each row (monotone rearrangement; Chernozhukov, Fernández-Val & Galichon 2010).

!!! abstract "Sorting never increases the total pinball loss"
    Let $\tau_1<\tau_2$ and suppose the predictions are in the wrong order, $a>b$, with $a$ given to $\tau_1$ and $b$ to $\tau_2$. For every $y$,

    $$
    \rho_{\tau_1}(y-a)+\rho_{\tau_2}(y-b)\ \ge\ \rho_{\tau_1}(y-b)+\rho_{\tau_2}(y-a).
    $$

**Proof.** Insert $\rho_\tau(y-q)=\tau(y-q)+(q-y)^+$ on both sides. The terms $(a-y)^+$ and $(b-y)^+$ appear on both sides and cancel. What remains of left minus right is
$-\tau_1a-\tau_2b+\tau_1b+\tau_2a=(\tau_2-\tau_1)(a-b)\ge0$. Sorting a list is a sequence of such swaps. $\blacksquare$

The proof needs equal weights for the two levels. The CRPS in this study gives the levels slightly different weights (0.05 to 0.10, see
[Metrics](metrics.md#crps-from-quantiles)), so for the CRPS the statement is a very good approximation rather than an identity.

## Worked example

Ten strengths, $28, 31, 33, 34, 36, 37, 39, 41, 45, 50$, and $\tau=0.9$. Total pinball loss of three candidate predictions:

| $q$ | $\tau\sum(y-q)$ | $\sum(q-y)^+$ | Total |
|--:|--:|--:|--:|
| 41 | −32.4 | 49 | 16.6 |
| 45 | −68.4 | 81 | **12.6** |
| 50 | −113.4 | 126 | **12.6** |

Every value between 45 and 50 is equally good: with ten rows the 90% quantile is only known to lie "somewhere between the two largest values". The loss cannot say more, and
the model's choice inside that gap is arbitrary.

## How to read the result

* **Coverage** below the threshold means that the quantile models are over-confident. On Concrete, LightGBM covers 78.9% and HistGradientBoosting 77.9%.
* **Crossing rate** near 100% is normal for separate models with 13 levels: it is enough that one neighbouring pair is out of order. It signals noise in the quantiles, not a bug.
* **NLL.** The notebook turns the quantiles into a Gaussian with mean $\hat q_{0.5}$ and $\hat\sigma=(\hat q_{0.95}-\hat q_{0.05})/3.29$. Where the band nearly collapses, $\hat\sigma\to0$
  and one missed row gives a huge value. GPBoost's NLL of about 10,000 on Concrete comes from this, not from typical rows. Prefer the CRPS here.

## When it fails

* **Small data and extreme levels**, as computed above.
* **Hyperparameters tuned for something else.** The settings were tuned for the RMSE of the mean. A leaf size that is good for a mean can be far too small for a 5% quantile: in a leaf with
  fewer than 20 rows, the 5% sample quantile is simply the smallest value.
* **Extrapolation.** Trees predict constants outside the training range, for quantiles as for means.

The cure used in this study is [CQR](split-cqr.md#conformalized-quantile-regression-cqr), which restores the coverage guarantee.

## What the code does

* Seven regressors fit 13 separate pinball-loss models. **NGBoost and PGBM do not**: NGBoost's quantiles are $\hat\mu+\Phi^{-1}(\tau)\hat\sigma$ from its Gaussian, and PGBM's are sample quantiles of
  its 100 simulated forecasts. Their crossing rate is therefore 0 by construction, and their coverage repeats that of [notebook 3](distributions.md) rather than testing quantile regression.
* TabNet stops early on a 20% validation part of the training rows, scored with the pinball loss of the level being trained (FIX Q3).
* The notebook also draws a plot with a conformal rescaling computed on half of the **test** rows. It is an illustration. The tables use the raw intervals.

## References

Koenker & Bassett (1978), *Regression quantiles*, Econometrica 46(1). Chernozhukov, Fernández-Val & Galichon (2010), *Quantile and probability curves without crossing*,
Econometrica 78(3). Gneiting & Raftery (2007), JASA 102.
