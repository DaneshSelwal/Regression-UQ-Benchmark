---
title: "CV+, jackknife+ and J+aB"
description: >-
  Why cross-validation residuals can calibrate an interval, the full proof of the 1 − 2α guarantee of jackknife+, and what
  MAPIE and PUNCC compute.
---

# CV+, jackknife+ and jackknife+-after-bootstrap

*Used in [notebook 5](../methods/05_conformal_mapie_puncc.md); weighted versions in [notebook 6](../methods/06_conformal_nexcp_online.md).*

## Idea

Split conformal wastes half of the data: the calibration rows never help to fit the model. Cross-validation lets every row do both
jobs. Each row is scored by a model that did not see it, and that same model takes part in the prediction.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $\hat f^{(-i)}$ | model fitted without row $i$ (jackknife+), or without the fold containing row $i$ (CV+) |
| $R_i=\lvert Y_i-\hat f^{(-i)}(X_i)\rvert$ | error of that model on row $i$ |
| $K$ | number of folds |

Assumptions: the $n+1$ rows are exchangeable, and the fitting algorithm treats its rows symmetrically, so that their order does not
matter.

## Derivation

**First attempt (naive).** Use training errors $\lvert Y_i-\hat f(X_i)\rvert$. The model has seen these rows, so the errors are too small
and the interval undercovers. For a model that interpolates, all of them are 0 and so is the width.

**Second attempt (plain jackknife or CV).** Use the leave-out errors $R_i$ around the full model:
$\hat f(x)\pm\hat q\{R_i\}$. This is nearly right. But $R_i$ describes the errors of $\hat f^{(-i)}$, while the interval is centred on
$\hat f$. If the model is unstable, so that dropping one row changes it a lot, the two do not match, and Barber et al. (2021, Thm 2)
construct examples in which the coverage is **zero**.

**Third attempt (the "+").** Keep each error together with the model that made it. Row $i$ votes for the interval

$$
\hat f^{(-i)}(x)\ \pm\ R_i ,
$$

centred on its own model's prediction at the new $x$. Then combine the $n$ votes: the upper end is a high quantile of the upper
votes, the lower end a low quantile of the lower votes,

$$
\hat C(x)=\Bigl[\ \hat q^{-}\bigl\{\hat f^{(-i)}(x)-R_i\bigr\},\ \ \hat q^{+}\bigl\{\hat f^{(-i)}(x)+R_i\bigr\}\ \Bigr],
$$

where $\hat q^{+}$ is the $\lceil(1-\alpha)(n+1)\rceil$-th smallest value and $\hat q^{-}$ the $\lfloor\alpha(n+1)\rfloor$-th smallest.
If the models hardly differ, this is the plain CV interval. If they disagree at $x$, the votes scatter and the interval widens, so
**instability of the model becomes part of the uncertainty**.

CV+ is the same with $K$ models instead of $n$: all rows of a fold share one model.

## Guarantee

!!! abstract "Theorem (Barber, Candès, Ramdas & Tibshirani 2021)"
    *Jackknife+ (Thm 1):* $\Pr\{Y_{n+1}\in\hat C(X_{n+1})\}\ge1-2\alpha$.

    *$K$-fold CV+ (Thm 4):*

    $$
    \Pr\{Y_{n+1}\in\hat C(X_{n+1})\}\ \ge\ 1-2\alpha-\min\Bigl\{\frac{2(1-1/K)}{n/K+1},\ \frac{1-K/n}{K+1}\Bigr\}.
    $$

**Proof for jackknife+: a tournament.** Pretend the test row is also available, and for every pair $i\ne j$ among the $n+1$ rows fit a
model without both of them. Let

$$
R_{ij}=\bigl\lvert Y_i-\tilde f^{(-i,-j)}(X_i)\bigr\rvert ,\qquad A_{ij}=\mathbb 1\{R_{ij}>R_{ji}\}.
$$

Both numbers in a match come from the *same* model, which has seen neither row, so the comparison is fair. Say that row $i$ "loses" to
$j$ when $A_{ij}=1$: its error is the larger one. Call row $i$ **strange** if it loses at least $(1-\alpha)(n+1)$ matches.

1. *There are few strange rows.* A strange row has at most $n-(1-\alpha)(n+1)=\alpha(n+1)-1$ matches that it does not lose. Let there be
   $s$ strange rows. In each of the $s(s-1)/2$ matches among them, at least one player does not lose. Counting these matches,

    $$
    \frac{s(s-1)}{2}\le s\bigl(\alpha(n+1)-1\bigr)\quad\Longrightarrow\quad s\le2\alpha(n+1)-1 .
    $$

2. *The test row is no more likely to be strange than any other row.* By exchangeability its probability of being strange is
   $\mathbb E[s]/(n+1)<2\alpha$.

3. *A miss makes the test row strange.* Leaving out the test row and row $i$ is the same as fitting on the training rows without $i$. So
   $R_{i,n+1}=R_i$ and $R_{n+1,i}=\lvert Y_{n+1}-\hat f^{(-i)}(X_{n+1})\rvert$. If $Y_{n+1}$ lies above the interval, it lies above at least
   $\lceil(1-\alpha)(n+1)\rceil$ of the upper votes $\hat f^{(-i)}(X_{n+1})+R_i$. For each of those, $R_{n+1,i}>R_i$: the test row loses. Below
   the interval the argument is the same.

Hence $\Pr(\text{miss})\le\Pr(\text{test row is strange})<2\alpha$. $\blacksquare$

The factor 2 enters in step 1: the counting argument can only exclude more than about $2\alpha(n+1)$ strange rows. Reaching that number needs a
pathological model. For stable models, whose predictions barely change when one row is removed, the coverage is close to $1-\alpha$.

**CV+ (sketch).** With $K$ folds, the test row is given $n/K-1$ imaginary companions so that it forms a fold of its own. The tournament is then
played on $n+n/K$ rows, and the extra term pays for the imaginary ones.

## Worked example

$n=9$ rows in 3 folds, $\alpha=0.2$. The three fold models predict 30, 31 and 29 at the new $x$.

| Row | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| $\hat f^{(-i)}(x)$ | 30 | 30 | 30 | 31 | 31 | 31 | 29 | 29 | 29 |
| $R_i$ | 1.0 | 2.5 | 0.5 | 2.0 | 1.5 | 3.0 | 0.8 | 2.2 | 1.2 |
| upper vote | 31.0 | 32.5 | 30.5 | 33.0 | 32.5 | 34.0 | 29.8 | 31.2 | 30.2 |
| lower vote | 29.0 | 27.5 | 29.5 | 29.0 | 29.5 | 28.0 | 28.2 | 26.8 | 27.8 |

Upper end: the $\lceil0.8\times10\rceil=8$th smallest upper vote, $33.0$. Lower end: the $\lfloor0.2\times10\rfloor=2$nd smallest lower vote,
$27.5$. The interval is $[27.5,\ 33.0]$.

## Jackknife+-after-bootstrap

**Idea.** Many models are built on bootstrap samples anyway. Each sample leaves out about 37% of the rows, since
$(1-1/n)^n\approx e^{-1}\approx0.37$. So for every row there are already several models that never saw it, and no extra fitting is needed.

**Construction.** Draw $B$ bootstrap samples and fit $\hat f_1,\dots,\hat f_B$. For row $i$, average the models whose sample does not contain it:

$$
\hat f^{(-i)}(x)=\frac{1}{\lvert\mathcal B_i\rvert}\sum_{b\in\mathcal B_i}\hat f_b(x),\qquad \mathcal B_i=\{b:\ i\notin\text{sample }b\}.
$$

Then proceed exactly as in jackknife+.

!!! abstract "Theorem (Kim, Xu & Barber 2020, Thm 1)"
    If the number of models is itself random, $B\sim\mathrm{Binomial}\bigl(\tilde B,(1-\tfrac{1}{n+1})^{n}\bigr)$ for samples of size $n$, then the
    coverage is at least $1-2\alpha$.

**Why a random $B$?** The proof plays the same tournament on $n+1$ rows. In the imagined world with $n+1$ rows, the number of bootstrap samples
that avoid the test row is random. Drawing $B$ from that distribution makes the test row fully interchangeable with the others.

**Worked example.** Five bootstrap models. Row $i$, with $y_i=37$, is missing from the samples of models 2 and 5, which predict 33 and 35 for it. Their mean is 34, so
$R_i=3$. At the new $x$ the same two models predict 30 and 31, with mean 30.5. Row $i$ votes for $30.5\pm3=[27.5,\ 33.5]$. The votes of all rows are combined as in the table above.

Averaging many models also makes the predictor more stable and usually more accurate, which is why J+aB tends to be the sharpest method of notebook 5.

## How to read the result

* The proven floor is 80%, or a little less for CV+; the *expected* level is about 90%. With $n=189$ the CV+ slack is 0.086 for $K=10$ and 0.041 for
  $K=5$, so the proven floors are 71.4% and 75.9%. Judge these methods by their observed coverage.
* The width varies slightly from row to row, through the disagreement of the models. This is not the same as adapting to noise.

## When it fails

* Drift, as for every method that relies on exchangeability.
* A very unstable learner can approach the $1-2\alpha$ floor.
* Folds that split dependent rows (repeated mixes, neighbouring days) make $R_i$ too optimistic.

## What the code does

| | MAPIE CV+ | PUNCC CV+ | MAPIE J+aB | Notebook 6 (NexCP and online versions) |
|---|---|---|---|---|
| Models | $K=10$ | $K=5$ | 50 bootstrap models, fixed | $K=5$; 50 (NexCP) or 30 (online) bootstrap models |
| Upper rank | $\lceil(n-1)(1-\alpha)\rceil+1$ | $\lceil(n+1)(1-\alpha)\rceil$ | as MAPIE CV+ | $\lceil(n+1)(1-\alpha)\rceil$ when all weights are 1 |

* For $n=189$ both rank formulas give 171, so on Concrete MAPIE's formula changes nothing. For other $n$ it can be one rank lower.
* $B$ is fixed rather than random, so the J+aB theorem does not apply literally. Kim et al. introduce the random $B$ to restore exact symmetry; with a
  fixed $B$ the violation of symmetry is slight.
* MAPIE reports the full-data model as the point prediction. The interval does not use it, so the point need not lie in the middle.

## References

Barber, Candès, Ramdas & Tibshirani (2021), *Predictive inference with the jackknife+*, Annals of Statistics 49(1). Kim, Xu & Barber (2020),
*Predictive inference is free with the jackknife+-after-bootstrap*, NeurIPS.
