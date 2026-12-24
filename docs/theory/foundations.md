---
title: "Foundations: why a calibrated interval works"
description: >-
  Exchangeability, the rank lemma and its proof, the conformal quantile, how coverage varies between runs, and what
  marginal coverage does not promise.
---

# Foundations: why a calibrated interval works

## The question

We have a fitted model $\hat f$ and a new row $x$. We want an interval $\hat C(x)$ that contains the unknown $Y$ with
probability at least $1-\alpha$, **without assuming that the model is good or that the errors are Gaussian**. That this is
possible at all is surprising. It rests on one fact about ranks.

## Exchangeability

Random variables $S_1,\dots,S_{m+1}$ are **exchangeable** if their joint distribution does not change when they are
reordered. Independent draws from one distribution are exchangeable; so are draws without replacement from a finite pool.
A time series with a trend is not: the last value is special.

In words: *if someone shuffled the rows, you could not tell.* The new row is then "just another row".

## The rank lemma

!!! abstract "Lemma"
    Let $S_1,\dots,S_{m+1}$ be exchangeable and let $k\in\{1,\dots,m\}$. Write $S_{(k)}$ for the $k$-th smallest of the
    **first $m$** values. Then

    $$
    \Pr\bigl(S_{m+1}\le S_{(k)}\bigr)\ \ge\ \frac{k}{m+1},
    $$

    and if ties have probability zero, equality holds.

**Proof.**

1. Let $T$ be the $k$-th smallest of **all** $m+1$ values. At least $k$ of the $m+1$ values are $\le T$, by definition.
2. By exchangeability every index has the same probability of being one of them, so
   $\Pr(S_{m+1}\le T)=\frac{1}{m+1}\,\mathbb E\bigl[\#\{i: S_i\le T\}\bigr]\ge\frac{k}{m+1}$.
3. It remains to replace $T$, which uses the test score, by $S_{(k)}$, which does not. The two events are the same:
    * if $S_{m+1}\le S_{(k)}$, then at most $k-1$ of the first $m$ values lie strictly below $S_{m+1}$, so $S_{m+1}\le T$;
    * if $S_{m+1}>S_{(k)}$, then $k$ of the first $m$ values lie strictly below $S_{m+1}$, so $T\le S_{(k)}<S_{m+1}$.
4. Without ties exactly $k$ values are $\le T$, and step 2 becomes an equality. $\blacksquare$

No property of the scores was used except exchangeability. The model enters only through the scores, so a bad model is
allowed: it produces large scores and a wide interval, not a wrong one.

## The conformal quantile

We need $k/(m+1)\ge 1-\alpha$. The smallest such integer is

$$
k=\bigl\lceil (m+1)(1-\alpha)\bigr\rceil,\qquad \hat q = S_{(k)} .
$$

Because rounding up adds less than 1, the coverage without ties is squeezed from both sides:

$$
1-\alpha\ \le\ \Pr(S_{m+1}\le\hat q)\ <\ 1-\alpha+\frac{1}{m+1}.
$$

**Where the "+1" comes from.** The test score is itself one of the $m+1$ values being ranked. Using the plain 90% quantile
of the $m$ calibration scores forgets it, and undercovers slightly. An equivalent picture is to put an extra score at
$+\infty$ in the test point's place and take the ordinary $1-\alpha$ quantile of the enlarged list. That picture is the
one that generalises to [weights](nexcp.md).

**When there are too few points.** If $k>m$, that is $\alpha<1/(m+1)$, no finite cut-off is valid and $\hat q=+\infty$. For
90% coverage at least $m=9$ calibration rows are needed.

## Worked example

Nine calibration errors, sorted: $0.5,\ 0.8,\ 1.1,\ 1.4,\ 1.9,\ 2.3,\ 2.8,\ 3.6,\ 5.2$ (MPa), with $\alpha=0.2$.

$k=\lceil 10\times0.8\rceil=8$, so $\hat q = 3.6$. For a prediction $\hat f(x)=36.0$ the interval is $[32.4,\ 39.6]$. The new
error is equally likely to fall into any of the ten gaps between and around these nine numbers, and eight of the ten gaps
lie below 3.6. That is the entire argument.

## Coverage differs from run to run

The 90% in the lemma averages over the calibration set **and** the test point. Once the calibration set is drawn, the
interval has some fixed true coverage $P$, which may be a little above or below 90%.

!!! abstract "Distribution of the coverage given the calibration set"
    For independent scores with a continuous distribution function $F$,

    $$
    P = F\bigl(S_{(k)}\bigr)\ \sim\ \mathrm{Beta}(k,\ m+1-k).
    $$

**Proof.** $F(S_1),\dots,F(S_m)$ are independent uniform variables on $[0,1]$, and $F$ keeps their order, so $P$ is the
$k$-th smallest of $m$ uniforms. It lies near $p$ when $k-1$ of them fall below $p$, one falls at $p$ and $m-k$ fall above,
which has density proportional to $p^{k-1}(1-p)^{m-k}$. That is the Beta density. $\blacksquare$ (See Vovk 2012 and
Angelopoulos & Bates 2023.)

**In numbers.** Half of the Concrete training set gives $m=94$ calibration rows and $k=86$, so $P\sim\mathrm{Beta}(86,9)$.
Its mean is 0.905 and its standard deviation 0.030. In 90% of calibration draws the true coverage lies between 85.2% and
94.9%, and with probability 0.39 it is below 90%. This is normal behaviour, not a fault of the method.

## What the validity threshold tests

The tables call an interval *valid* when its test coverage $\hat c$ satisfies

$$
\hat c\ \ge\ 0.9-1.645\sqrt{\frac{0.9\times 0.1}{n_{\text{test}}}} .
$$

**Derivation.** If every test row were covered independently with probability exactly 0.9, the number of covered rows would
be binomial, $\hat c$ would have standard deviation $\sqrt{0.09/n_{\text{test}}}$, and by the normal approximation $\hat c$
would fall below this line about 5% of the time.

For $n_{\text{test}}=95$ the threshold is 84.9%: a method is flagged when 80 or fewer of the 95 rows are covered. The exact
binomial probability of that is 5.0%.

**A refinement (our derivation).** A split conformal interval has its own random $P$, as shown above. Combining the Beta and
the binomial, the number of covered rows is *beta-binomial*, which is wider. With $m=94$ and $n_{\text{test}}=95$ a perfectly
correct split conformal method is flagged with probability **9.5%**, not 5%. With six methods and nine regressors on one page, a
few **✗** marks are therefore expected even if nothing is wrong. One ✗ is weak evidence; a whole row or column of them is
strong evidence.

## What marginal coverage does not promise

Coverage is guaranteed **on average over rows**. Suppose 80% of the mixes are easy and are covered 97% of the time, and 20% are
hard and are covered 62% of the time. The average is $0.8\times0.97+0.2\times0.62=0.90$. The guarantee holds, and the hard
mixes are badly served.

Can this be repaired without assumptions? No. If a method guarantees $\Pr(Y\in\hat C(x)\mid X=x)\ge1-\alpha$ for **every**
distribution, then for continuous features its intervals have infinite expected length at almost every $x$ (Vovk 2012; Lei &
Wasserman 2014; Barber et al. 2021a).

**Why (sketch).** With continuous features the exact point $x$ almost surely never appears in the sample. A tiny
neighbourhood of $x$ could have a completely different distribution of $Y$ and the data would look the same. To be safe
against all such distributions the interval would have to contain everything.

So every method that claims to be *adaptive*, meaning wider where the data are noisy, does this through a **model** (quantile
models in CQR, a predicted $\hat\sigma$, tree neighbours) and not through a guarantee.

## When the foundation fails

* **Drift or time order.** The new row is no longer "just another row". See [NexCP](nexcp.md) and [online methods](online.md).
* **Scoring rows the model has seen.** Training errors are smaller than new errors, so they are not exchangeable with the
  test score. This is the most common mistake in practice, and it is why the notebooks use held-out or out-of-fold errors
  (FIX N1).
* **Choosing the method after looking at the test coverage.** Picking the narrowest interval that happened to be valid is a
  selection, and the 90% no longer applies to the winner.

## References

Vovk, Gammerman & Shafer (2005), *Algorithmic Learning in a Random World*. Vovk (2012), *Conditional validity of inductive
conformal predictors*, ACML. Lei & Wasserman (2014), *Distribution-free prediction bands for non-parametric regression*,
JRSS-B 76(1). Lei et al. (2018), *Distribution-free predictive inference for regression*, JASA 113, Thm 2.2. Barber, Candès,
Ramdas & Tibshirani (2021a), *The limits of distribution-free conditional predictive inference*, Information and Inference
10(2). Angelopoulos & Bates (2023), *Conformal Prediction: A Gentle Introduction*.
