---
title: "Adaptive coverage policies (ACP) and AlphaNet"
description: >-
  Conformal e-values, a proof that they stay valid at a learned level, a closed form for the level AlphaNet learns, and why
  the policy saturates on targets with large units.
---

# Adaptive coverage policies (ACP) and AlphaNet

*Used in [notebook 7](../methods/07_adaptive_coverage_policies.md); a second version, "AlphaNet conformal", in [notebook 6](../methods/06_conformal_nexcp_online.md).*

## Idea

All other pages fix the coverage at 90% and accept whatever width results. ACP turns this around: *let the method choose the coverage*, trading width against the risk of a miss at a price $\lambda$. Choosing the level after looking at the data breaks ordinary conformal prediction. It does not break conformal **e-values**.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $s_1,\dots,s_n$ | calibration scores $\lvert y_i-\hat f(x_i)\rvert$; $\ \Sigma=\sum_is_i$; $\ \bar s=\Sigma/n$ |
| $s(x,y)$ | score of a candidate $y$ at the test point |
| $e(y)$ | conformal e-value of the candidate |
| $\tilde\alpha$ | the learned miss level |
| $\lambda$ | price of one unit of $\tilde\alpha$, **in the units of the target** |

Assumption: calibration and test rows are exchangeable, and scores are non-negative.

## Derivation

**Step 1: an e-value from the scores.** Compare the candidate's score with the average of all $n+1$ scores:

$$
e(y)=\frac{s(x,y)}{\frac1{n+1}\bigl(\Sigma+s(x,y)\bigr)} .
$$

It is 1 for a typical score and large for a surprising one. An *e-value* is a non-negative statistic whose expectation is at most 1 when the hypothesis is true. Here the hypothesis is "$y$ is the true value".

!!! abstract "Lemma"
    For the true value, $\mathbb E[e(Y_{n+1})]=1$ (or less, if all scores can be 0 together).

**Proof.** Let $E_j=(n+1)s_j/\sum_{i\le n+1}s_i$. The $E_j$ add up to $n+1$. By exchangeability they all have the same expectation, so each expectation is 1. $\blacksquare$

**Step 2: a set at level $\tilde\alpha$.** Keep the candidates that are not too surprising: $\hat C=\{y:\ e(y)<1/\tilde\alpha\}$. Solve for the score:

$$
\frac{(n+1)s}{\Sigma+s}<\frac1{\tilde\alpha}
\iff s\,\bigl(\tilde\alpha(n+1)-1\bigr)<\Sigma
\iff s<r(\tilde\alpha)=\frac{\Sigma}{\tilde\alpha(n+1)-1},
$$

valid for $\tilde\alpha>1/(n+1)$; for smaller levels the set is the whole line. The interval is $\hat f(x)\pm r(\tilde\alpha)$. Note that $r\approx\bar s/\tilde\alpha$: the radius is the **mean** error divided by the level. Conformal quantiles use the rank of an error; ACP uses the average.

## Guarantee

!!! abstract "Theorem (post-hoc validity; Gauthier, Bach & Jordan 2025, 2026)"
    For **any** level $\tilde\alpha>0$, even one computed from the calibration data and the test features,

    $$
    \mathbb E\Bigl[\frac{\mathbf 1\{Y_{n+1}\notin\hat C\}}{\tilde\alpha}\Bigr]\ \le\ 1 .
    $$

**Proof.** A miss means $e(Y_{n+1})\ge1/\tilde\alpha$. So $\mathbf 1\{\text{miss}\}/\tilde\alpha\le e(Y_{n+1})$ holds for *every* outcome, whatever rule produced $\tilde\alpha$. Take expectations and use the lemma. $\blacksquare$

This is Markov's inequality before the expectation is taken, and that is why the level may depend on the data. If $\tilde\alpha$ is a constant, the statement becomes $\Pr(\text{miss})\le\tilde\alpha$. An ordinary conformal quantile has no such property: choosing its level after seeing the data invalidates it.

**The price is conservatism.** Markov's inequality is rarely tight. If errors are roughly Gaussian, the mean absolute error is $0.80\sigma$, so at $\tilde\alpha=0.34$ the radius is about $\bar s/\tilde\alpha\approx2.3\sigma$ and covers about 98%, although only 66% was asked for.

## What AlphaNet learns: a closed form (our derivation)

AlphaNet is a network with 32 ReLU units and a sigmoid output. It is trained to minimise $\text{width}+\lambda\tilde\alpha$. Its only input is the sum of the calibration scores, and these sums are almost equal for all training examples (each leaves out one score). So it effectively chooses **one number**, and we can compute which one. Minimise

$$
L(\tilde\alpha)=\frac{2\Sigma}{\tilde\alpha(n+1)-1}+\lambda\tilde\alpha,\qquad
L'(\tilde\alpha)=-\frac{2\Sigma(n+1)}{(\tilde\alpha(n+1)-1)^2}+\lambda=0
$$

$$
\Longrightarrow\quad
\boxed{\ \tilde\alpha^\star=\frac{1+\sqrt{2\Sigma(n+1)/\lambda}}{n+1}\ \approx\ \sqrt{\frac{2\bar s}{\lambda}}\ }
$$

$L$ is convex on $\tilde\alpha>1/(n+1)$, so this is the minimum, unless it exceeds the largest level the network may output, 0.999.

**The policy saturates when $\bar s\gtrsim\lambda/2$.** With $\lambda=50$: as soon as the mean calibration error reaches about **25 units of the target**, the best level is above 1, the output sticks at 0.999 and the target coverage is 0.1%.

**Check against the stored results.** The table uses LightGBM and $\lambda=50$. $\bar s$ is recovered from the stored width and level through $2r=2\Sigma/(\tilde\alpha(n+1)-1)$; the last two columns compare the formula with what the network learned. Nothing was re-run.

| Dataset | $n$ | $\bar s$ | $\tilde\alpha^\star$ (formula) | $\tilde\alpha$ (learned) |
|---|--:|--:|--:|--:|
| Scour | 54 | 0.35 | 0.136 | 0.133 |
| Pile | 29 | 0.51 | 0.173 | 0.175 |
| Pile settlement | 130 | 2.75 | 0.338 | 0.330 |
| Concrete | 67 | 2.83 | 0.348 | 0.343 |
| Noise | 59 | 3.34 | 0.379 | 0.379 |
| Water quality (WQI) | 67 | 13.6 | 0.746 | 0.744 |
| Water quality (EWQI) | 17 | 25.0 | 1.03 → 0.999 | 0.999 |
| Streamflow | 68 | 81.0 | 1.80 → 0.999 | 0.999 |
| Sediment load | 384 | 305 | 3.49 → 0.999 | 0.999 |

The formula reproduces the learned level on all nine datasets. Two conclusions follow.

* Training works: the network finds the minimum of its loss.
* **The learned level is mostly a statement about units.** $\lambda$ is compared with a width, so it has the units of the target. Expressing Concrete strength in kPa instead of MPa would multiply $\bar s$ by 1,000 and saturate the policy, although nothing about the problem has changed. To compare datasets, $\lambda$ should be proportional to the scale of the
  target. The authors choose $\lambda$ so that the sets reach a desired average size, which has the same effect.

## Worked example

Nine calibration scores with $\Sigma=22$, $\hat f(x)=30$.

| $\tilde\alpha$ | $r=22/(10\tilde\alpha-1)$ | Interval |
|--:|--:|---|
| 0.2 | 22.0 | $[8.0,\ 52.0]$ |
| 0.4 | 7.33 | $[22.7,\ 37.3]$ |
| 0.5 | 5.50 | $[24.5,\ 35.5]$ |

With $\lambda=50$ the formula gives $\tilde\alpha^\star=\frac{1+\sqrt{2\times22\times10/50}}{10}=0.397$. Is the candidate $y=38$ (score 8) in the set at $\tilde\alpha=0.4$? Its e-value is $10\times8/30=2.67\ge1/0.4=2.5$: no. This agrees with $8>7.33$.

## How to read the result

* Compare the coverage with $1-\tilde\alpha$, **not with 90%**. Coverage far above the learned level is expected; it is the slack in Markov's inequality.
* ⚠ marks saturation. Then every radius is about $\bar s$, the mean error, and the coverage is simply the share of errors below the mean, usually 55–70%, more for heavy-tailed errors.
* A smaller width than in notebooks 5 and 6 does not mean a better method. ACP promises less.

## When it fails

* **Units and $\lambda$** (above).
* **Outliers.** The radius depends on the *sum* of the scores, so one huge error widens every interval. A quantile would not notice it.
* **Small $n$.** The level must exceed $1/(n+1)$.

## What the code does

* **One level, not one per point.** In the paper the policy may depend on the test point, so easy points can get higher coverage. In the notebook the network's input for the test set is the sum of all calibration scores, a single number, so **every test row receives the same $\tilde\alpha$ and the same width**. The method *adapts the level to the regressor and dataset*, not to
  the individual row. The guarantee holds for a constant level as well.
* Notebook 7 calibrates on 35% of the training rows, tries $\lambda\in\{10,20,50\}$ with three random starts each, and reports $\lambda=50$.
* Notebook 6 has its own AlphaNet: half of the training rows for calibration, $\lambda=20$, four random starts. The same formula applies, so it saturates already near $\bar s=10$. Its rows stand in the same table as the 90% methods and are marked against 90%, **but its target is $1-\tilde\alpha$**. An ✗ there does not mean that the method broke its promise.

## References

Gauthier, Bach & Jordan (2026), *Adaptive coverage policies in conformal prediction*, AISTATS. Gauthier, Bach & Jordan (2025), *E-values expand the scope of conformal prediction*, arXiv:2503.13050. Vovk & Wang (2021), *E-values: Calibration, combination and applications*, Annals of Statistics 49(3).
