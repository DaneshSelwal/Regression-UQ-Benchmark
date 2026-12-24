---
title: "Metrics: how uncertainty is scored"
description: >-
  Coverage, width, CRPS, NLL, PIT, calibration error and CWC derived and proved, with the exact formulas the notebooks use
  and how to read them.
---

# Metrics: how uncertainty is scored

*Used on every results page; computed in notebooks 2 to 8.*

## Two questions

Is the statement **true** (calibration)? Is it **useful** (sharpness)? An interval from minus to plus infinity is always true and never useful. Every metric below measures one of these or a mixture, and the goal is *the sharpest forecast among the calibrated ones* (Gneiting, Balabdaoui & Raftery 2007).

| Metric | Measures | Units | Good |
|---|---|---|---|
| Coverage | truth of the interval | % | near 90% |
| Width | usefulness of the interval | target | small, *if* coverage is valid |
| CRPS | whole distribution, both aspects | target | small |
| NLL | whole distribution, harsh on surprises | none (log scale) | small |
| PIT | truth of the whole distribution | none | uniform |
| MCE, RMSCE | average distance from calibration | probability | 0 |
| CWC | width with a penalty | target | small, but see below |

## Coverage and width

$$
\hat c=\frac1n\sum_{i}\mathbb 1\{l_i\le y_i\le u_i\},\qquad \text{width}=\frac1n\sum_i(u_i-l_i).
$$

$\hat c$ is a proportion estimated from $n$ rows, with standard error $\sqrt{0.09/n}$ at 90%: 3.1 percentage points for Concrete and 6.1 for the 24 rows of Pile. The validity threshold and its limits are derived in [Foundations](foundations.md#what-the-validity-threshold-tests).

**Always read coverage first.** For a Gaussian error, shrinking an interval from 90% to 80% coverage saves 22% of the width ($1.28/1.645$). A narrow interval that is not valid has bought its width with coverage.

## CRPS

The *continuous ranked probability score* compares the forecast distribution function $F$ with the step function of the observed value:

$$
\mathrm{CRPS}(F,y)=\int_{-\infty}^\infty\bigl(F(z)-\mathbb 1\{z\ge y\}\bigr)^2dz .
$$

For a point forecast it equals the absolute error, so it is a mean absolute error extended to distributions, in the same units.

!!! abstract "The CRPS is proper"
    If $Y$ has distribution function $G$, then $\displaystyle\mathbb E\,\mathrm{CRPS}(F,Y)=\int(F-G)^2dz+\int G(1-G)\,dz$. The first term is 0 only for $F=G$; the second does not depend on the forecast.

**Proof.** For fixed $z$, $B=\mathbb 1\{z\ge Y\}$ is 1 with probability $G(z)$, so $\mathbb E(F-B)^2=(F-G)^2+G(1-G)$. Integrate over $z$. $\blacksquare$

A forecaster cannot gain by stating anything other than their true belief.

### CRPS of a Gaussian

An equivalent form is $\mathrm{CRPS}(F,y)=\mathbb E\lvert X-y\rvert-\tfrac12\mathbb E\lvert X-X'\rvert$ with $X,X'$ independent draws from $F$ (Gneiting & Raftery 2007). For $X\sim\mathcal N(\mu,\sigma^2)$ and $z=(y-\mu)/\sigma$:

* $\mathbb E\lvert X-y\rvert=\sigma\bigl[z(2\Phi(z)-1)+2\varphi(z)\bigr]$, by integrating $\lvert x-z\rvert\varphi(x)$ on both sides of $z$;
* $X-X'\sim\mathcal N(0,2\sigma^2)$, so $\mathbb E\lvert X-X'\rvert=\sqrt{2/\pi}\,\sqrt2\,\sigma=2\sigma/\sqrt\pi$.

$$
\mathrm{CRPS}=\sigma\Bigl[z\bigl(2\Phi(z)-1\bigr)+2\varphi(z)-\frac1{\sqrt\pi}\Bigr].
$$

*Example:* $\mu=36$, $\sigma=3$, $y=40$: $z=1.333$ and $\mathrm{CRPS}=3\,(1.090+0.328-0.564)=2.56$ MPa. This formula is used in notebooks 3, 4 and 8, also for methods that produce samples: these are first reduced to a mean and a standard deviation.

### CRPS from quantiles

!!! abstract "The CRPS is twice the average pinball loss"
    $\displaystyle\mathrm{CRPS}(F,y)=2\int_0^1\rho_\tau\bigl(y-F^{-1}(\tau)\bigr)\,d\tau .$

**Proof.** Write the pinball loss as an area: $\rho_\tau(y-q)=\int\bigl[(1-\tau)\mathbb 1\{y\le z<q\}+\tau\,\mathbb 1\{q\le z<y\}\bigr]dz$. Put $q=F^{-1}(\tau)$, use that $z<F^{-1}(\tau)$ exactly when $\tau>F(z)$, and integrate over $\tau$ first. For $z\ge y$ this gives $\int_{F(z)}^1(1-\tau)d\tau=\tfrac12(1-F(z))^2$. For $z<y$ it gives
$\int_0^{F(z)}\tau\,d\tau=\tfrac12F(z)^2$. Together these are half of the CRPS integrand. $\blacksquare$

Notebook 2 has 13 unevenly spaced levels, so each level gets the share $w_j$ of $[0,1]$ that is closest to it (FIX Q4):

| Level | .05 | .10 | .15 | .20 | .30 | .40 | .50 | .60 | .70 | .80 | .85 | .90 | .95 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| $w_j$ | .075 | .05 | .05 | .075 | .10 | .10 | .10 | .10 | .10 | .075 | .05 | .05 | .075 |

Nothing is known beyond the 5% and 95% levels, so this CRPS is an approximation. It should be compared with other values from notebook 2 rather than with the exact Gaussian CRPS of notebook 3.

### Why CRPS and coverage can disagree

Let the truth be $\mathcal N(\mu,\sigma^2)$ and let the forecast have the right mean but standard deviation $b\sigma$. The expected scores are

| $b$ | 0.3 | 1 | 3 |
|---|--:|--:|--:|
| Expected CRPS (in $\sigma$) | 0.66 | **0.56** | 0.83 |
| Expected NLL (with $\sigma=1$) | 5.27 | **1.42** | 2.07 |
| Coverage of the 90% interval | 38% | 90% | 100% |

*Derivation:* $\mathbb E\,\mathrm{CRPS}=\sigma\bigl(\sqrt{2/\pi}\sqrt{1+b^2}-b/\sqrt\pi\bigr)$ and $\mathbb E\,\mathrm{NLL}=\tfrac12\log2\pi+\log b+\tfrac1{2b^2}$.

A forecast that is more than three times too confident loses only 18% in CRPS while its coverage collapses to 38%. The CRPS mostly rewards a good centre. This is why the study ranks by CRPS **and** tests coverage.

## NLL

$\mathrm{NLL}=-\log\hat p(y)$, for a Gaussian $\tfrac12\log(2\pi\hat\sigma^2)+(y-\hat\mu)^2/(2\hat\sigma^2)$. It is proper ([proof](distributions.md#the-common-guarantee-and-its-limit)). One row that lies 20 predicted standard deviations away adds 200. A huge average NLL therefore usually means *a few* rows with a tiny $\hat\sigma$, not a model that is bad everywhere.

## PIT

If $F$ is the true, continuous distribution function of $Y$, then $U=F(Y)$ is uniform on $[0,1]$, because $\Pr(F(Y)\le u)=\Pr(Y\le F^{-1}(u))=u$. $\blacksquare$ So a histogram of $\hat F_{x_i}(y_i)$ should be flat.

| Shape | Meaning |
|---|---|
| U: piles at 0 and 1 | too many surprises: $\hat\sigma$ too small, *under-dispersed* |
| Hump in the middle | too few surprises: $\hat\sigma$ too large, *over-dispersed* |
| Slope | biased: the mean is too high or too low |

**How the notebook labels it.** It runs a Kolmogorov–Smirnov test. If $p>0.05$ the label is "well-calibrated". Otherwise the variance of the PIT values is compared with $1/12$, the variance of a uniform variable: smaller is "over-dispersed", larger is "under-dispersed". Two consequences:

* *"Well-calibrated" means "no miscalibration detected".* With 24 or 47 test rows the test finds only gross errors.
* A purely **biased** forecast also receives one of the two dispersion labels, because the variance is almost never exactly $1/12$. Look at the histogram for a slope.

## MCE and RMSCE

For the levels $q=0,0.1,\dots,1$, compare $q$ with the share of rows below the predicted $q$-quantile, and average the absolute (MCE) or squared (RMSCE) differences. The two end levels always match exactly (nothing lies below $-\infty$, everything below $+\infty$). They contribute two zeros to the 11 terms, so the notebook's MCE is $9/11$ of the average over the inner levels. Comparisons between methods
are not affected.

## Hersbach decomposition

Notebooks 3 and 4 split the average CRPS (Hersbach 2000):

$$
\overline{\mathrm{CRPS}}=\underbrace{\text{reliability}}_{\text{miscalibration}}-\underbrace{\text{resolution}}_{\text{skill in telling cases apart}}+\underbrace{\text{uncertainty}}_{\text{difficulty of the data}} .
$$

*Uncertainty* is the CRPS of always issuing the distribution of all observed values; it does not depend on the model. *Reliability* is 0 for a calibrated forecast: for each gap between neighbouring forecast quantiles it compares the nominal probability with the observed frequency, weighted by the average size of the gap. The Gaussian is represented by its 100 quantiles at $(k-0.5)/100$, so the three
parts add up to the CRPS of that 100-point version, which is very close to the exact one.

## CWC

The *coverage–width criterion* multiplies the width by a penalty when the coverage is below target (Khosravi et al. 2011). The notebooks use two different penalties when $\hat c<0.9$:

* notebook 5 and the online methods of notebook 6: $\text{width}\times\bigl(1+(1-\hat c)\bigr)$, mild;
* the NexCP part of notebook 6: $\text{width}\times\bigl(1+e^{-50(\hat c-0.9)}\bigr)$, severe.

At $\hat c=0.85$ the factors are 1.15 and 13.2. **CWC values from these two groups must not be compared.** CWC is also not a proper score: it can be improved by manipulating the interval rather than by forecasting better. The website therefore ranks by width among valid intervals.

## Error measures and correlation

$\mathrm{RMSE}=\sqrt{\frac1n\sum(y_i-\hat y_i)^2}$ judges the centre only. Its natural yardstick is the standard deviation of the test target, the RMSE of always predicting the mean. For HCM the notebook adds the correlation between $\hat\sigma$ and $\lvert y-\hat y\rvert$ and a regression ECE; their limits are explained on the [HCM page](hcm.md#how-to-read-the-result).

## References

Gneiting & Raftery (2007), *Strictly proper scoring rules, prediction, and estimation*, JASA 102. Gneiting, Balabdaoui & Raftery (2007), *Probabilistic forecasts, calibration and sharpness*, JRSS-B 69(2). Matheson & Winkler (1976), Management Science 22(10). Hersbach (2000), Weather and Forecasting 15(5). Khosravi, Nahavandi, Creighton & Atiya (2011), IEEE Transactions on Neural
Networks 22(3).
