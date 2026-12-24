---
title: "The mathematics"
description: >-
  How each method of the benchmark really predicts uncertainty: derivations, proofs, worked examples, failure
  cases, and where the notebook code differs from the published method.
---

# The mathematics: how each method predicts uncertainty

A regressor gives one number, $\hat f(x)$. An uncertainty method must answer a second question: **how far from the truth
could that number be?** Every method in this study answers it by finding a source of *spread*. They differ in where
they look for it, and in what can be proved about the answer.

| Where the spread comes from | Methods | Page |
|---|---|---|
| Errors on rows the model has **not** seen | Split conformal, CQR | [Split and CQR](split-cqr.md) |
| The same, but every row takes a turn at being unseen | CV+, jackknife+, J+aB | [CV+ and J+aB](cv-plus.md) |
| The same, with old errors counting less | NexCP | [NexCP](nexcp.md) |
| The same, corrected after every new label | ACI, FACI, SF-OGD, SAOCP, MFCS, COP | [Online methods](online.md) |
| The tail of those errors, extrapolated | Extreme CP | [Extreme CP](extreme.md) |
| The average of those errors, at a learned level | ACP / AlphaNet | [Adaptive coverage](acp.md) |
| The loss function, asked for a quantile directly | Quantile regression | [Quantile regression](quantile-regression.md) |
| A distribution fitted to the training data | NGBoost, PGBM, IBUG, Treeffuser | [Predictive distributions](distributions.md) |
| A generative model of the guide's residual | CARD | [CARD](card.md) |
| A geometric constraint the network fails to satisfy | HCM | [HCM](hcm.md) |

Start with [Foundations](foundations.md): the one lemma there carries every conformal method. The scores used to judge
all of them are derived in [Metrics](metrics.md).

## How each page is organised

Every method has the same parts: the **idea** in plain words, the **symbols**, the **assumptions**, the **derivation**
step by step, the **guarantee** with its proof or a proof sketch, a **worked example** with small numbers, **how to read
the result**, **when it fails**, and **what the code does** where that differs from the paper.

Worked examples use illustrative numbers unless the text says that a number is a stored result of this study. Statements
marked *our derivation* are worked out on the page from the code or the loss function; they are not quoted from a paper.

## Notation used on every page

| Symbol | Meaning |
|---|---|
| $(X_i, Y_i)$ | features and target of row $i$; $(X_{n+1}, Y_{n+1})$ is the test row |
| $n$, $m$ | number of training rows; number of calibration rows |
| $\hat f$ | the fitted regressor (point prediction) |
| $\hat f^{(-i)}$ | a model fitted without row $i$, or without the fold holding row $i$ |
| $\alpha$ | allowed miss rate; $\alpha = 0.1$ throughout, so the target coverage is $1-\alpha = 90\%$ |
| $s_i$, $R_i$ | score of row $i$: usually the absolute error $\lvert Y_i - \hat f(X_i)\rvert$ on a row the model did not see |
| $s_{(k)}$ | the $k$-th smallest score |
| $\hat q$ | the radius (cut-off) taken from the scores |
| $\hat C(x)$ | the prediction interval or set at $x$ |
| $\hat q_\tau(x)$ | predicted quantile at level $\tau$ |
| $\hat\mu(x), \hat\sigma(x)$ | mean and standard deviation of a predictive distribution |
| $\Phi, \varphi$ | distribution function and density of the standard normal |
| $\mathbf 1\{A\}$ | 1 if $A$ is true, 0 otherwise |
| $\lceil a\rceil$, $\lfloor a\rfloor$ | $a$ rounded up, $a$ rounded down |

## What is actually guaranteed

"Guarantee" has very different meanings in this list. From strongest to weakest:

| Guarantee | Methods | What must be true |
|---|---|---|
| $\Pr(Y\in\hat C)\ge 1-\alpha$ for any $n$ and any model | Split conformal (PUNCC), CQR | Exchangeable rows |
| $\Pr(Y\in\hat C)\ge 1-2\alpha$, minus a small term for CV+ | CV+, jackknife+, J+aB | Exchangeable rows |
| $1-\alpha$ minus a drift term | NexCP split and full, as published | Weights fixed in advance |
| $\mathbb E[\mathbf 1\{\text{miss}\}/\tilde\alpha]\le 1$ | ACP | Exchangeable rows; compare with the *learned* level |
| The miss rate **averaged over time** tends to $\alpha$ | ACI, SF-OGD, COP | Nothing about the data, but many time steps |
| Correct only if the fitted model is correct | Quantile regression, NGBoost, PGBM, IBUG, Treeffuser, CARD, HCM, Extreme CP | The model, or the tail approximation |

Two warnings that the pages prove:

* **All the finite-sample guarantees are averages** over new rows. None says that 90% holds for a particular kind of row
  ([why](foundations.md#what-marginal-coverage-does-not-promise)).
* **The long-run guarantees say almost nothing at the size of these test sets.** For ACI on 95 test points the proven
  bound on the coverage error is larger than 1 ([calculation](online.md#aci-worked-example)).

## Where the code differs from the published method

The pages follow the notebooks. Where a notebook, or the library it calls, departs from the paper, the difference is stated
on the method's page. No stored result was changed; these notes say what the results are results *of*.

| Method | Published method | What runs here | Page |
|---|---|---|---|
| MAPIE split CP | One model: fitted on one half, used for scores **and** as the centre | Scores from the half-data model, centre from a model refitted on **all** training rows; the rank has no $+1$ correction | [Split](split-cqr.md#what-the-code-does) |
| MAPIE CV+ | Any $K$ | $K=10$ (PUNCC uses $K=5$) | [CV+](cv-plus.md#what-the-code-does) |
| J+aB | Number of bootstrap models drawn at random | Fixed at 50 | [J+aB](cv-plus.md#jackknife-after-bootstrap) |
| NexCP split | Scores and centre from one pre-fitted model | Out-of-fold scores, centre from the full-data model | [NexCP](nexcp.md#what-the-code-does) |
| NexCP full | Every real $y$ | 50 candidate values; the interval between the extreme kept ones | [NexCP](nexcp.md#what-the-code-does) |
| ACI | Infinite interval when $\alpha_t\le 0$ | Capped at the largest error seen | [ACI](online.md#aci-in-the-code) |
| FACI | One expert drawn at random | Weighted average of the experts' levels | [FACI](online.md#faci) |
| MFCS | The name belongs to a weighted conformal method for feedback covariate shift | An unweighted fixed radius, or an unweighted refit | [MFCS](online.md#online-split-cv-jab-and-mfcs) |
| Extreme CP | Upper confidence limit of the tail quantile | Largest point estimate over several thresholds | [Extreme CP](extreme.md#what-the-code-does) |
| IBUG | Calibration of the **variance** | Calibration of the **standard deviation** | [IBUG](distributions.md#ibug) |
| ACP | A level $\tilde\alpha$ that can differ between test points | One level per regressor and dataset | [ACP](acp.md#what-the-code-does) |
| HCM | A norm penalty in the loss; $u=\hat R\,\lvert\lVert\hat{\mathbf d}\rVert-1\rvert$ | No norm penalty; $\hat\sigma=\lvert\hat R\rvert\sqrt{\lvert\lVert\hat{\mathbf d}\rVert^2-1\rvert}$, as in the authors' toy example | [HCM](hcm.md#what-the-code-does) |

Full bibliographic entries are in the [reference list](../references.md).
