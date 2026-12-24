---
title: "CARD: diffusion around a guide"
description: >-
  CARD derived as an ordinary diffusion model on the residual of a guide model, with the posterior computed step by step and
  a proof of why a guide fitted on the same rows makes the intervals too narrow.
---

# CARD: diffusion around a guide

*Used in [notebook 4](../methods/04_probabilistic_distribution_card.md).*

## Idea

A tuned regressor already says roughly where the answer is. CARD learns how the truth scatters around that guess. It hides the truth under noise that is centred on the guess, trains a network to remove the noise, and then runs the network from pure noise to
produce samples of $Y$.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $y_0$ | true target, standardised |
| $f=\hat f(x)$ | the guide's prediction, on the same scale |
| $T=1000$, $\beta_t$ | number of steps; noise added at step $t$, rising linearly from $10^{-4}$ to $0.02$ |
| $\alpha_t=1-\beta_t$, $\ \bar\alpha_t=\prod_{s\le t}\alpha_s$ | share of the signal kept in one step; share kept after $t$ steps |
| $\varepsilon_\theta(x,y_t,f,t)$ | network that guesses the noise |

(Here $\alpha_t$ is a diffusion coefficient, not a miss rate.) Assumptions: the network learns the noise well, and the training rows show the same scatter around the guide as new rows do. The second one fails here, as shown below.

## Derivation

**Step 1: CARD is an ordinary diffusion model on the residual.** CARD adds noise by

$$
y_t=\sqrt{\alpha_t}\,y_{t-1}+(1-\sqrt{\alpha_t})\,f+\sqrt{\beta_t}\,\xi_t .
$$

Subtract $f$ and write $u_t=y_t-f$. The guide disappears:

$$
u_t=\sqrt{\alpha_t}\,u_{t-1}+\sqrt{\beta_t}\,\xi_t,\qquad u_0=y_0-f .
$$

This is the standard forward process of Ho, Jain & Abbeel (2020), and it starts from the **residual of the guide**. Everything below follows from this remark.

**Step 2: jump to any step at once.** If $u_{t-1}=\sqrt{\bar\alpha_{t-1}}u_0+\sqrt{1-\bar\alpha_{t-1}}\,\varepsilon'$, one more step gives noise variance $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$. By induction $u_t=\sqrt{\bar\alpha_t}\,u_0+\sqrt{1-\bar\alpha_t}\,\varepsilon$, that is

$$
y_t=\sqrt{\bar\alpha_t}\,y_0+(1-\sqrt{\bar\alpha_t})\,f+\sqrt{1-\bar\alpha_t}\ \varepsilon,\qquad\varepsilon\sim\mathcal N(0,1).
$$

At the last step $\bar\alpha_T=4.0\times10^{-5}$, so $y_T$ is $\mathcal N(f,1)$ and has forgotten $y_0$.

**Step 3: one step back when $y_0$ is known.** By Bayes' rule, $p(u_{t-1}\mid u_t,u_0)\propto p(u_t\mid u_{t-1})\,p(u_{t-1}\mid u_0)$. The product of two Gaussians in $u_{t-1}$ is Gaussian; adding the precisions gives

$$
\mathbb E[u_{t-1}\mid u_t,u_0]=\gamma_0u_0+\gamma_1u_t,\qquad\mathrm{Var}(u_{t-1}\mid u_t,u_0)=\tilde\beta_t,
$$

$$
\gamma_0=\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},\quad
\gamma_1=\frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}{1-\bar\alpha_t},\quad
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t .
$$

Adding $f$ back, $\mathbb E[y_{t-1}\mid\cdot]=\gamma_0y_0+\gamma_1y_t+\gamma_2f$ with $\gamma_2=1-\gamma_0-\gamma_1$. The paper writes $\gamma_2=1+\frac{(\sqrt{\bar\alpha_t}-1)(\sqrt{\alpha_t}+\sqrt{\bar\alpha_{t-1}})}{1-\bar\alpha_t}$. The two agree: with $a=\sqrt{\bar\alpha_{t-1}}$ and
$b=\sqrt{\alpha_t}$, the numerator of $\gamma_0+\gamma_1$ is $(1-b^2)a+(1-a^2)b=(a+b)(1-ab)$, and $ab=\sqrt{\bar\alpha_t}$.

**Step 4: replace the unknown $y_0$.** Solving step 2 for $y_0$ shows that knowing the noise is the same as knowing $y_0$:

$$
\hat y_0=\frac{y_t-(1-\sqrt{\bar\alpha_t})f-\sqrt{1-\bar\alpha_t}\;\varepsilon_\theta}{\sqrt{\bar\alpha_t}} .
$$

So train the network with $\min_\theta\mathbb E\,\lvert\varepsilon-\varepsilon_\theta(x,y_t,f,t)\rvert^2$. The least-squares optimum is $\mathbb E[\varepsilon\mid x,y_t]$. This objective is a re-weighted form of the variational bound on the likelihood (Ho et al. 2020).

**Step 5: sample.** Start at $y_T\sim\mathcal N(f,1)$. For each step compute $\hat y_0$, then draw $y_{t-1}\sim\mathcal N(\gamma_0\hat y_0+\gamma_1y_t+\gamma_2f,\ \tilde\beta_t)$. The last step returns $\hat y_0$. Repeat 1,000 times per test row.

## Guarantee

If the network equals the optimum and the steps are small, the samples follow the distribution of $Y$ given $x$ **in the training data**. There is no finite-sample coverage guarantee.

### Why the intervals are too narrow (our derivation)

The guide is fitted on the *same* rows on which the noise network is trained. By step 1 the network learns the distribution of $u_0=y_0-\hat f(x)$ on those rows: the **training residual** of the guide.

*Extreme case.* If the guide reproduces its training targets exactly, then $u_0=0$ on every row, $u_t=\sqrt{1-\bar\alpha_t}\,\varepsilon$, and the optimal network is $\varepsilon_\theta=u_t/\sqrt{1-\bar\alpha_t}$. Insert this in step 4: $\hat y_0=f$ always. Every sample equals the guide and the
interval has width **zero**, however noisy the problem is.

*General case.* If training residuals have spread $r\sigma$ and new errors have spread $\sigma$, a perfectly trained CARD covers about $2\Phi(1.645\,r)-1$, the same table as for [NGBoost](distributions.md#the-common-guarantee-and-its-limit). Boosted trees fit their training rows closely, so $r$ is well below 1.

This agrees with the results: CARD covers 27–60% on Concrete, depending on the guide. It also suggests a remedy that this study has **not** tested: train the network on *out-of-fold* guide predictions, as the conformal notebooks do.

## Worked example

Standardised units, step $t=250$: $\beta_t=0.00506$, $\bar\alpha_t=0.524$, $\sqrt{\bar\alpha_t}=0.724$, $\sqrt{1-\bar\alpha_t}=0.690$. Let $y_0=0.60$, $f=0.20$, and the noise draw $\varepsilon=0.5$.

* *Forward:* $y_t=0.724\times0.60+0.276\times0.20+0.690\times0.5=0.835$.
* *The network guesses* $0.4$ instead of $0.5$: $\hat y_0=(0.835-0.055-0.276)/0.724=0.695$, a little too high.
* *One step back:* $\gamma_0=0.0077$, $\gamma_1=0.9919$, $\gamma_2=0.0004$, so the mean is $0.833$ and the added noise has standard deviation $\sqrt{0.00503}=0.071$.

One step changes very little. The answer emerges from 1,000 such steps, each slightly corrected by the network.

## How to read the result

* The CRPS can be good while the coverage is bad: the samples are centred well and spread too little ([why](metrics.md#why-crps-and-coverage-can-disagree)).
* A **U-shaped PIT** histogram is the signature of the problem above.
* Differences between guides mostly reflect how strongly each guide fits its training rows.

## When it fails

* **The guide overfits**, as derived above.
* **Few training rows.** A network with three layers of 128 units has far more parameters than Concrete has rows.
* **New rows far from the training data.** The network has never seen how the truth scatters there.

## What the code does

The class `CARDRegressor` re-implements the authors' regression code with its settings: 1,000 steps, 5,000 epochs, batch size 32, learning rate $10^{-3}$, and an exponential moving average of the weights with decay up to 0.9999 and a warm-up (FIX C2). The guide is the tuned regressor fitted on
the full training set. The 1,000 samples per row are reduced to a mean and a standard deviation, and the reported interval is the Gaussian $\hat\mu\pm1.645\hat\sigma$.

## References

Han, Zheng & Zhou (2022), *CARD: Classification and regression diffusion models*, NeurIPS. Ho, Jain & Abbeel (2020), *Denoising diffusion probabilistic models*, NeurIPS.
