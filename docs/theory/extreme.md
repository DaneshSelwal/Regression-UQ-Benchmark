---
title: "Extreme CP: intervals beyond the data"
description: >-
  The generalised Pareto tail, derivation of the extrapolated quantile, the guarantee of extreme conformal prediction, a
  worked example and the notebook's one-sided bound.
---

# Extreme CP: intervals beyond the data

*Used in [notebook 6](../methods/06_conformal_nexcp_online.md).*

## Idea

Split conformal can only return an error it has already seen. With 57 calibration rows it cannot give a 99% interval: that would need the 58th largest of 57 errors. Extreme value theory says that the **tails** of almost all distributions look alike. Fit that common shape to the largest errors and read off a quantile beyond the data.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $s=y-\hat f(x)$ | signed score, for an upper bound only |
| $u$, $p_0$ | threshold, and the share of scores below it, $p_0=F(u)$ |
| $\sigma>0$, $\xi$ | scale and shape of the tail; $\xi>0$ heavy, $\xi=0$ exponential, $\xi<0$ bounded |

Assumptions: independent rows from one distribution, **and** a threshold high enough for the tail approximation to hold. The second is new: this method is not free of distributional assumptions.

## Derivation

1. **The limit law** (Balkema & de Haan 1974; Pickands 1975). For most common distributions, as $u$ grows, the excess over $u$ follows a generalised Pareto distribution (GPD):

    $$
    \Pr(s-u>z\mid s>u)\ \approx\ \Bigl(1+\frac{\xi z}{\sigma}\Bigr)^{-1/\xi}.
    $$

    *Why a power law?* Raise the threshold from $u$ to $u'$. The excesses over $u'$ must again be of the same family, because "excess over a high threshold" does not say which one. The GPD is the only family with this stability.

2. **From excess to tail.** Multiply by the chance of passing the threshold: $\Pr(s>u+z)\approx(1-p_0)\bigl(1+\xi z/\sigma\bigr)^{-1/\xi}$.

3. **Invert.** Set this equal to $\alpha$ and solve for $z$:

    $$
    \Bigl(1+\frac{\xi z}{\sigma}\Bigr)^{-1/\xi}=\frac{\alpha}{1-p_0}
    \quad\Longrightarrow\quad
    \hat q=u+\frac\sigma\xi\Bigl[\Bigl(\frac{\alpha}{1-p_0}\Bigr)^{-\xi}-1\Bigr].
    $$

    For $\xi\to0$ this becomes $u+\sigma\ln\frac{1-p_0}{\alpha}$.

4. The one-sided interval is $(-\infty,\ \hat f(x)+\hat q\,]$.

## Guarantee

!!! abstract "Proposition (Pasche, Lam & Engelke 2025, Prop. 3.1)"
    Let $U$ be the upper end of a $(1-\alpha_2)$ confidence interval for the $(1-\alpha_1)$ quantile $Q$ of the scores. If that confidence interval has correct coverage and $(1-\alpha_1)(1-\alpha_2)\ge1-\alpha$, then $\Pr(s_{\text{test}}\le U)\ge1-\alpha$.

**Proof.** The test score is independent of the calibration scores that produced $U$. So $\Pr(s_{\text{test}}\le U)\ge\Pr(s_{\text{test}}\le Q\text{ and }Q\le U)=\Pr(s_{\text{test}}\le Q)\Pr(Q\le U)\ge(1-\alpha_1)(1-\alpha_2)$. $\blacksquare$

The condition "correct coverage" hides the tail assumption. The guarantee is as good as the GPD fit.

## Worked example

Threshold $u$ at the 80% quantile ($p_0=0.8$), $\sigma=2$ MPa, $\xi=0.1$.

| Miss rate $\alpha$ | 0.1 | 0.01 | 0.001 |
|---|--:|--:|--:|
| $\hat q-u$ (MPa) | 1.44 | 6.99 | 13.97 |
| Split conformal with 57 rows | 53rd smallest score | $+\infty$ | $+\infty$ |

Check the first: $\frac{2}{0.1}\bigl[(0.1/0.2)^{-0.1}-1\bigr]=20\,(1.0718-1)=1.44$.

## How to read the result

* It bounds the target **from above only**: "the strength will not exceed ...". For a lower bound, repeat with $-s$.
* The *width* in the tables is $\hat q$, the distance from the prediction to the bound. It is not comparable with a two-sided width.
* Its coverage should be near 90% on one side.

## When it fails

* **Few exceedances.** With 10 to 12 values above the threshold, $\xi$ is very uncertain, and the extrapolation is exponentially sensitive to it.
* **Threshold too low:** the limit law does not apply yet. **Too high:** no data left.
* **Mixtures**, for example a few rows from another regime, which do not follow one smooth tail.

## What the code does

* Fits the model on 70% of the training rows and uses the other 30% for the scores: 57 rows on Concrete.
* Tries the thresholds $p_0=0.80,0.81,\dots,0.99$, but never so high that fewer than about 10 scores remain above. With 57 rows this leaves only 0.80, 0.81, 0.82 and 0.825. It fits a GPD at each and returns the **largest** of the estimated quantiles. This is the `GPD_max` rule of the authors' package: a safety margin, not the confidence limit of Prop. 3.1.
* The study uses $\alpha=0.1$. The 90% quantile of 57 scores lies *inside* the data, so here the method is asked for something that split conformal already delivers. Its real purpose begins below $\alpha=1/58\approx1.7\%$, which this benchmark does not test.

## References

Pasche, Lam & Engelke (2025), *Extreme conformal prediction: Reliable intervals for high-impact events*, arXiv:2505.08578. Pickands (1975), *Statistical inference using extreme order statistics*, Annals of Statistics 3(1). Balkema & de Haan (1974), *Residual life time at great age*, Annals of Probability 2(5).
