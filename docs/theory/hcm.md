---
title: "Hyperspherical confidence mapping (HCM)"
description: >-
  HCM derived from its loss: what the direction vector converges to, what its length measures for a scalar target, and why
  the uncertainty is only weakly related to the error.
---

# Hyperspherical confidence mapping (HCM)

*Used in [notebook 8](../methods/08_hyperspherical_confidence_mapping.md).*

## Idea

Split a target vector into a **length** and a **direction**, and let one network predict both. A true direction always has length exactly 1. Nothing forces the *predicted* direction to have length 1, so if the network averages over conflicting directions, the average falls inside the circle. The gap to the circle is used as uncertainty. One forward pass gives both the
prediction and its uncertainty.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $y$ | target, standardised: 0 is the mean of the training targets, 1 one standard deviation |
| $\mathbf y=(y,y)$ | the target copied into two dimensions |
| $R=\lVert\mathbf y\rVert=\sqrt2\,\lvert y\rvert$ | length |
| $\mathbf d=\mathbf y/R$ | direction: $(1,1)/\sqrt2$ if $y>0$ and $-(1,1)/\sqrt2$ if $y<0$ |
| $\hat R(x),\ \hat{\mathbf d}(x)$ | the network's outputs, both unconstrained |
| $c$ | scale factor fitted on a validation set |

There is no probabilistic assumption, and no coverage guarantee follows from the construction.

## Derivation

**Step 1: why averaging shortens a direction.** For unit vectors, $\lVert\mathbb E\,\mathbf d\rVert\le1$, with equality only if they all agree. Two opposite directions average to 0. More generally $1-\lVert\mathbb E\mathbf d\rVert^2=\mathbb E\lVert\mathbf d-\mathbb E\mathbf d\rVert^2$, the variance of the direction. So a short vector signals disagreement.

**Step 2: the loss of the notebook.**

$$
\mathcal L=\mathrm{MSE}\bigl(\hat R\,\mathbf d,\ \mathbf y\bigr)+\mathrm{MSE}\bigl(R\,\hat{\mathbf d},\ \mathbf y\bigr).
$$

Insert $\mathbf y=R\mathbf d$. The first term is proportional to $(\hat R-R)^2$ and trains only $\hat R$. The second is proportional to $R^2\lVert\hat{\mathbf d}-\mathbf d\rVert^2$ and trains only $\hat{\mathbf d}$.

**Step 3: where the outputs converge (our derivation).** Both terms are least-squares problems, the second with weights $R^2$. For a flexible network and unlimited data,

$$
\hat R^\star(x)=\mathbb E[R\mid x]=\sqrt2\;\mathbb E\bigl[\lvert Y\rvert\mid x\bigr],
$$

$$
\hat{\mathbf d}^\star(x)=\frac{\mathbb E[R^2\mathbf d\mid x]}{\mathbb E[R^2\mid x]}=\frac{\kappa(x)}{\sqrt2}\,(1,1),\qquad
\kappa(x)=\frac{\mathbb E\bigl[Y\lvert Y\rvert\mid x\bigr]}{\mathbb E\bigl[Y^2\mid x\bigr]} .
$$

Hence $\lVert\hat{\mathbf d}^\star\rVert^2=\kappa^2\le1$, the prediction is $\hat y=\hat R\hat d_1=\kappa\,\mathbb E[\lvert Y\rvert\mid x]$, and

$$
\hat\sigma^\star_{\text{raw}}(x)=\lvert\hat R\rvert\sqrt{1-\lVert\hat{\mathbf d}\rVert^2}=\sqrt2\;\mathbb E\bigl[\lvert Y\rvert\mid x\bigr]\sqrt{1-\kappa(x)^2}.
$$

**Step 4: what this measures.** $\kappa=\pm1$ exactly when the *sign* of $Y$ is certain given $x$. A scalar copied into two dimensions has only **two** possible directions, "above the mean" and "below the mean". So the gap to the circle measures how uncertain it is **whether the target lies above or below the training mean**. It does not measure how far $Y$ scatters.

For $Y\mid x\sim\mathcal N(m,s^2)$ in standardised units, by numerical integration:

| $m$ | True spread $s$ | $\lVert\hat{\mathbf d}^\star\rVert^2$ | Prediction $\hat y^\star$ | $\hat\sigma^\star_{\text{raw}}$ |
|--:|--:|--:|--:|--:|
| 0 | 1 | 0.00 | 0.00 | 1.13 |
| 0.5 | 1 | 0.44 | 0.60 | 0.95 |
| 1 | 1 | 0.86 | 1.08 | 0.63 |
| 2 | 1 | 0.995 | 2.01 | **0.19** |
| 2 | 0.2 | 1.00 | 2.00 | 0.00 |

Rows 1 to 4 have the *same* true spread, yet the HCM uncertainty falls from 1.13 to 0.19 as the target moves away from the mean. Row 4 is five times too confident. The prediction is also slightly biased near the mean (0.60 instead of 0.5).

!!! note "What this does and does not show"
    This is the ideal limit of the loss used in the notebook with a scalar target copied twice. A finite network deviates from it, and those deviations also carry information, for example where the fit is poor. The argument does not apply to targets with several independent components, where directions can vary continuously.

This is consistent with the results. The Spearman correlation between $\hat\sigma$ and the absolute error is positive on all nine datasets but mostly weak, between 0.12 and 0.56.

**Step 5: calibration.** One factor $c$ is chosen on 400 grid values between 0.01 and 100, so that on the validation set the shares of errors within $c\hat\sigma$, $2c\hat\sigma$ and $3c\hat\sigma$ are as close as possible (least squares) to 0.68, 0.95 and 0.997. This repairs the *average* size. It cannot repair the *shape*, because it multiplies every row by the same number.

## Guarantee

None. The scale is fitted on 20% of the training rows (38 on Concrete) without a conformal correction. A conformal version is simple: use $\lvert y-\hat y\rvert/\hat\sigma$ as the score in [split conformal](split-cqr.md). It would have the finite-sample guarantee. The study does not include it.

## Worked example

The network outputs $\hat R=1.70$ and $\hat{\mathbf d}=(0.68,\,0.66)$, in standardised units.

* Prediction: $\hat y=1.70\times0.68=1.156$ (the notebook uses the first component).
* $\lVert\hat{\mathbf d}\rVert^2=0.4624+0.4356=0.898$, so $\hat\sigma_{\text{raw}}=1.70\sqrt{0.102}=0.543$.
* With $c=1.5$ and a target standard deviation of 10 MPa: $\hat\sigma=0.543\times1.5\times10=8.1$ MPa, and the 95% interval is $\pm1.96\times8.1=\pm16.0$ MPa around the prediction.

## How to read the result

* **Cov@1σ, 2σ, 3σ** against 68.3%, 95.4%, 99.7%. On Concrete: 51.6%, 80.0%, 91.6%, so $\hat\sigma$ is too small.
* **Spearman** asks whether larger $\hat\sigma$ goes with larger errors. It should not be expected to reach 1: even a perfect $\hat\sigma$ gives a modest correlation, because a single error is a random draw.
* **ECE (regression)** compares the mean $\hat\sigma$ with the mean *absolute error* in bins. **Its ideal value for Gaussian errors is not 0.** The mean absolute error of a perfectly calibrated Gaussian is $\sqrt{2/\pi}\,\sigma=0.80\sigma$, which leaves an ECE of $0.20\,\bar\sigma$. It is also in units of the target, so it cannot be compared between datasets.

## When it fails

* **Targets far from the mean** (step 4): the largest and smallest values get the least uncertainty, which is often the opposite of what an engineer needs.
* **Few rows.** On water quality (EWQI, 47 training rows) the validation error stops improving after the first epoch.
* Averages hide this: Cov@2σ can be right overall while extremes are under-covered.

## What the code does

* The paper adds a term that pulls $\lVert\hat{\mathbf d}\rVert$ towards 1 and defines the uncertainty as $u=\hat R\,\bigl\lvert\lVert\hat{\mathbf d}\rVert-1\bigr\rvert$. The notebook has no such term and uses $\hat\sigma=\lvert\hat R\rvert\sqrt{\lvert\lVert\hat{\mathbf d}\rVert^2-1\rvert}$, as in the authors' published 1-D regression example. Close to the circle the two are related by
  $\hat\sigma\approx\hat R\sqrt{2\,\bigl\lvert\lVert\hat{\mathbf d}\rVert-1\bigr\rvert}$.
* The absolute value is needed because a finite network can also produce $\lVert\hat{\mathbf d}\rVert>1$.
* The network has three layers of 20 LeakyReLU units and trains for up to 5,000 epochs with patience 200 (FIX H1). It does not use the tuned regressors.

## References

Choi, Kim, Lee et al. (2026), *Uncertainty estimation via hyperspherical confidence mapping*, ICLR, arXiv:2605.05964, and the authors' code.
