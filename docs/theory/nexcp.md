---
title: "NexCP: conformal prediction with weights"
description: >-
  Weighted conformal prediction for drifting data: derivation, proof of the coverage gap bound, geometric weights, worked
  example and the notebook implementation.
---

# NexCP: conformal prediction beyond exchangeability

*Used in [notebook 6](../methods/06_conformal_nexcp_online.md).*

## Idea

If the world drifts, last week's errors tell more about tomorrow than last year's. NexCP is split conformal, or full conformal, or CV+, with one
change: each calibration error has a **weight**, and recent errors weigh more.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $w_i\in[0,1]$ | weight of row $i$, fixed before looking at the data |
| $\tilde w_i=\dfrac{w_i}{1+\sum_j w_j}$, $\ \tilde w_{n+1}=\dfrac{1}{1+\sum_jw_j}$ | normalised weights; the test row has weight 1 |
| $Z=(Z_1,\dots,Z_{n+1})$ | all rows, with $Z_i=(X_i,Y_i)$ |
| $Z^i$ | the same list with row $i$ and the test row swapped |
| $d_{\mathrm{TV}}$ | total variation distance: the largest difference in probability that two distributions give to any event |
| $\rho$ | decay per step, 0.99 in the notebook |

There is **no** assumption that the rows are exchangeable. The price is that the guarantee contains a term that measures how far they are from it.

## Derivation

1. Split conformal can be written as a quantile of a probability distribution that puts mass $\frac1{n+1}$ on each score and on $+\infty$:
   $\hat q=\mathrm{Quantile}_{1-\alpha}\bigl(\sum_i\frac1{n+1}\delta_{s_i}+\frac1{n+1}\delta_{+\infty}\bigr)$. This is the "+1" of
   [Foundations](foundations.md#the-conformal-quantile).
2. Replace the equal masses by the normalised weights:

    $$
    \hat q=\mathrm{Quantile}_{1-\alpha}\Bigl(\sum_{i=1}^{n}\tilde w_i\,\delta_{s_i}+\tilde w_{n+1}\,\delta_{+\infty}\Bigr).
    $$

    To compute it, sort the scores and add up their weights until the sum reaches $1-\alpha$.
3. If the finite scores together weigh less than $1-\alpha$, the quantile is $+\infty$. Small weights mean little evidence, and the method says so.

## Guarantee

!!! abstract "Theorem (Barber, Candès, Ramdas & Tibshirani 2023, Thm 2)"
    For split and full conformal with fixed weights,

    $$
    \Pr\{Y_{n+1}\in\hat C(X_{n+1})\}\ \ge\ 1-\alpha-\sum_{i=1}^{n}\tilde w_i\,d_{\mathrm{TV}}\bigl(s(Z),\,s(Z^i)\bigr)
    \ \ge\ 1-\alpha-\sum_{i=1}^{n}\tilde w_i\,d_{\mathrm{TV}}(Z,Z^i).
    $$

**Proof for split conformal.** Let $s(Z)=(s_1,\dots,s_{n+1})$ be the scores of all rows.

1. A miss means $s_{n+1}>\hat q$. Placing the test row's mass at $s_{n+1}$ instead of $+\infty$ can only lower the quantile, and one can check that a
   miss happens exactly when $s_{n+1}>Q(s)$, where $Q(s)=\mathrm{Quantile}_{1-\alpha}\bigl(\sum_{i\le n+1}\tilde w_i\delta_{s_i}\bigr)$. Call index $j$
   **strange** in the list $s$ if $s_j>Q(s)$. By the definition of a quantile, the strange indices have total weight at most $\alpha$: $\sum_j\tilde
   w_j\mathbf 1\{j\text{ strange in }s\}\le\alpha$, for *any* list $s$.
2. Pick a random index $K$ with $\Pr(K=i)=\tilde w_i$, independent of the data. Swapping entries $K$ and $n+1$ gives the list $s(Z^K)$. The test row is
   strange in $s(Z)$ with probability

    $$
    \Pr\bigl(n{+}1\text{ strange in }s(Z)\bigr)\le\sum_i\tilde w_i\Bigl[\Pr\bigl(n{+}1\text{ strange in }s(Z^i)\bigr)+d_{\mathrm{TV}}\bigl(s(Z),s(Z^i)\bigr)\Bigr],
    $$

    because changing the distribution of a list changes the probability of an event by at most the total variation distance.
3. Position $n{+}1$ of $s(Z^i)$ holds the score $s_i$. Since $\tilde w_i\le\tilde w_{n+1}$, moving $s_i$ to the heavier position cannot make it stranger:
   if it is strange in $s(Z^i)$, it is strange in $s(Z)$. So the first sum is at most
   $\sum_i\tilde w_i\Pr(i\text{ strange in }s(Z))\le\alpha$ by step 1. $\blacksquare$

Three consequences:

* **Exchangeable data cost nothing.** Then $Z$ and $Z^i$ have the same distribution, every distance is 0, and the coverage is $\ge1-\alpha$. Weights that are
  not needed only waste some data.
* For independent rows $d_{\mathrm{TV}}(Z,Z^i)\le2\,d_{\mathrm{TV}}(Z_i,Z_{n+1})$ (their Lemma 1). The loss is small if the rows that differ from today have small weight.
* For the weighted CV+ and jackknife+ the same argument gives $1-2\alpha$ in place of $1-\alpha$.

**A sudden change $k$ steps ago (short derivation).** Let $w_i=\rho^{\,n-i}$ and suppose that the last $k$ training rows come from today's distribution and all older rows from
another one, independently. Only the older rows contribute, each at most $\tilde w_i$, so

$$
\text{loss of coverage}\ \le\ \frac{\sum_{j=k}^{n-1}\rho^{\,j}}{1+\sum_{j=0}^{n-1}\rho^{\,j}}\ \le\ \rho^{\,k}.
$$

The memory fades geometrically. With $\rho=0.99$: $\rho^{50}=0.61$, $\rho^{100}=0.37$, $\rho^{300}=0.05$. A decay of 0.99 is a **slow** forgetter; a shift 50 rows ago is
still largely remembered.

## Worked example

Five errors from oldest to newest, $6,\ 1,\ 2,\ 3,\ 2.5$, with $\rho=0.8$ and $\alpha=0.4$. The weights $0.8^4,\dots,0.8^0$ sum to 3.36, and with the test row to 4.36.

| Sorted error | 1 | 2 | 2.5 | 3 | 6 | $+\infty$ |
|---|--:|--:|--:|--:|--:|--:|
| $\tilde w$ | 0.117 | 0.147 | 0.229 | 0.183 | 0.094 | 0.229 |
| running sum | 0.117 | 0.264 | 0.493 | **0.677** | 0.771 | 1 |

The sum first reaches $1-\alpha=0.6$ at $\hat q=3$. The old error 6 has the smallest weight. For $\alpha<0.229$ the answer would be $+\infty$: with such fast forgetting, five errors are
not enough evidence for a high-confidence interval.

**At the size of Concrete.** With $n=189$ and $\rho=0.99$ the weights sum to 85.0. The oldest row has weight $0.99^{188}=0.151$, and the test row holds
$1/86.0=1.2\%$ of the mass. The effective number of rows, $(\sum w)^2/\sum w^2$ over all 190, is about 148. The method behaves like split conformal with a fifth fewer rows.

## How to read the result

* If NexCP and the unweighted method agree, there is no sign of drift in the error sizes, or no useful row order.
* If NexCP is clearly narrower or wider, recent errors differ from old ones.
* **†** in the tables marks NexCP full intervals that reached the end of the label grid. Their true width is larger than reported.

## When it fails

* **No meaningful order.** On a randomly shuffled table "recent" has no meaning. The guarantee still holds, but the weights only throw information away.
* **Fast drift.** If today differs from every past row, all distances are large and the bound is empty.
* Weights chosen by looking at the data are not covered by the theorem.

## What the code does

* **Weights** are $w_i=0.99^{\,n-i}$: the newest training row has weight exactly 1. (The paper's example uses $\rho^{\,n+1-i}$. The two differ by one factor of 0.99.) Rows are taken in
  their stored order. The distance between the last training row and a later test row is not taken into account: the same weights serve the whole test set.
* **NexCP split** uses 5-fold **out-of-fold** errors with a centre fitted on all training rows. This uses every row, but the scores and the centre come from different models, so the
  theorem, which assumes one pre-fitted model, does not apply literally. It is the same situation as for [MAPIE's split](split-cqr.md#what-the-code-does).
* **NexCP full** refits the model on the training rows plus $(x,y)$ for candidate values $y$ on a 50-point grid over $\hat f(x)\pm2\hat q$. It keeps $y$ when
  $\sum_i\tilde w_i\mathbf 1\{R_i^y<R_{n+1}^y\}<1-\alpha$, which is the definition of $R_{n+1}^y\le\mathrm{Quantile}_{1-\alpha}$, and reports the smallest and largest kept value. The errors here
  are *in-sample*, which is allowed: the test row is in the sample too, so all errors are equally flattered.
* **NexCP CV+ and J+aB** apply the weighted quantile to the upper and lower votes of [CV+](cv-plus.md#derivation).
* If a quantile is $+\infty$, the code reports the largest observed error instead and says so in the note column.

## References

Barber, Candès, Ramdas & Tibshirani (2023), *Conformal prediction beyond exchangeability*, Annals of Statistics 51(2). Weighted quantiles: eq. (10)–(12); jackknife+ and CV+: eq. (33).
