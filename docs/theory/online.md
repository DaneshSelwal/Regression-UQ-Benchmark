---
title: "Online conformal methods: ACI, FACI, SF-OGD, SAOCP, MFCS, COP"
description: >-
  Online conformal prediction as feedback control: derivations and proofs of the long-run coverage bounds of ACI, SF-OGD
  and COP, how FACI and SAOCP combine experts, worked examples, and what the notebook does.
---

# Online conformal methods

*Used in [notebook 6](../methods/06_conformal_nexcp_online.md).*

## Idea

Predict, look at the true value, adjust. If the last interval missed, make the next one wider; if it covered, make it a little narrower. The adjustments are chosen so that the only stable miss rate is $\alpha$. It works like a thermostat: it needs no theory of the weather.

## Symbols and assumptions

| Symbol | Meaning |
|---|---|
| $t=1,\dots,T$ | time: the position of a row in the test stream |
| $s_t=\lvert y_t-\hat f(x_t)\rvert$ | score, revealed only after the interval for $t$ is issued |
| $q_t$ | radius used at time $t$, so $\hat C_t=\hat f(x_t)\pm q_t$ |
| $\mathrm{err}_t=\mathbb 1\{s_t>q_t\}$ | 1 for a miss |
| $\gamma,\ \eta_t$ | step sizes |

Assumptions: **none about the data**. The sequence may drift, jump, or be chosen by an opponent. The price is that the promise concerns the *average over time*, and that the true value of every row must become known before the next prediction.

## Two ways to steer

All the methods below control the same thing with one of two handles:

* **the level** (ACI, FACI): keep a list of past scores and ask for its $1-\alpha_t$ quantile, moving $\alpha_t$;
* **the radius** (SF-OGD, SAOCP, COP): move $q_t$ directly.

Steering the radius is gradient descent on the pinball loss. For $\ell_t(q)=\rho_{1-\alpha}(s_t-q)$ the slope is $\alpha-\mathrm{err}_t$ ([derivation](quantile-regression.md#derivation)), so

$$
q_{t+1}=q_t-\eta_t(\alpha-\mathrm{err}_t):\qquad\text{a miss adds }\eta_t(1-\alpha),\quad\text{a hit subtracts }\eta_t\alpha .
$$

---

## ACI

Adaptive conformal inference (Gibbs & Candès 2021) steers the level:

$$
\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_t),\qquad q_t=(1-\alpha_t)\text{-quantile of the scores seen so far}.
$$

By convention $q_t=+\infty$ if $\alpha_t\le0$ and the set is empty if $\alpha_t\ge1$.

!!! abstract "Theorem (Gibbs & Candès 2021, Prop. 4.1)"
    For **every** sequence of data and every $T$,

    $$
    \Bigl\lvert\frac1T\sum_{t=1}^T\mathrm{err}_t-\alpha\Bigr\rvert\ \le\ \frac{\max(\alpha_1,1-\alpha_1)+\gamma}{\gamma\,T}.
    $$

**Proof.**

1. *The level cannot run away.* It moves by at most $\gamma$ per step. If $\alpha_t\le0$, the set is the whole line, so $\mathrm{err}_t=0$ and $\alpha_{t+1}>\alpha_t$. If $\alpha_t\ge1$, the set is empty, so $\mathrm{err}_t=1$ and $\alpha_{t+1}<\alpha_t$. Hence $\alpha_t\in[-\gamma,1+\gamma]$ for all $t$.
2. *Add up the updates.* The sum telescopes: $\alpha_{T+1}-\alpha_1=\gamma\sum_{t\le T}(\alpha-\mathrm{err}_t)=\gamma T\bigl(\alpha-\overline{\mathrm{err}}\bigr)$.
3. The left side is at most $\max(\alpha_1,1-\alpha_1)+\gamma$ in absolute value. Divide by $\gamma T$. $\blacksquare$

The proof uses no probability. A long-run miss rate different from $\alpha$ would push $\alpha_t$ out of its box, which is impossible.

### ACI worked example

*Steps.* With $\alpha=0.1$ and $\gamma=0.005$, a miss lowers $\alpha_t$ by 0.0045 and a hit raises it by 0.0005. One miss is balanced by exactly nine hits: 10%.

*Size of the bound.* Starting at $\alpha_1=0.1$, the bound is $0.905/(0.005\,T)$:

| $T$ | 24 | 95 | 365 | 3,620 |
|---|--:|--:|--:|--:|
| Bound on the coverage error | 7.5 | 1.9 | 0.50 | 0.05 |

A coverage error can never exceed 0.9, so for $T=95$ the theorem says **nothing**. Even on the largest test set of this study ($T=365$) it only promises between 40% and 100% coverage. The good coverages in the tables come from the honest starting residuals and the stable data, not from this theorem.
The guarantee becomes meaningful after thousands of steps.

### ACI in the code

* The list starts with the out-of-fold training errors and grows with each test error. The quantile is the plain empirical one, without the $+1$.
* When $\alpha_t\le0$ the code uses the largest error seen instead of $+\infty$ and counts these steps in the note column. A miss during such a step would break part 1 of the proof. No ACI run in the stored results carries such a note, so the cap was never used.

---

## FACI

**Problem.** The step $\gamma$ matters: a small one reacts slowly to a change, a large one makes the widths jump. **Idea.** Run several ACIs with different steps side by side, and trust those that have recently done well (Gibbs & Candès 2024, where the method is called DtACI).

**Derivation.**

1. After seeing $s_t$, compute $\beta_t$, the share of past scores that are at least $s_t$. The set at level $a$ covers $y_t$ when $a\le\beta_t$ (up to ties), so $\beta_t$ is *the level that would have been just right*.
2. Score each expert $i$ by the pinball loss $\ell(\beta_t,\alpha_t^i)=\rho_\alpha(\beta_t-\alpha_t^i)$. A gradient step on this loss is $\alpha^i\leftarrow\alpha^i+\gamma_i(\alpha-\mathbb 1\{\alpha^i>\beta_t\})$, which is exactly ACI's update. **ACI is online quantile regression on the levels $\beta_t$.**
3. Combine the experts with exponential weights, $w_i\propto w_i\,e^{-\eta\ell(\beta_t,\alpha_t^i)}$, and mix in a small share $\sigma/k$ for every expert. Without that share, an expert that was bad for a long time could not come back after a change.

**Guarantee.** The paper bounds the *regret* on any time window: the average loss is close to that of the best slowly changing sequence of levels, with a gap that grows with the amount of drift (their Thm 3.1). Long-run coverage of exactly $\alpha$ is proved when $\eta$ and $\sigma$ shrink to zero over time. With constant values, as here, it is approximate.

**Worked example.** Two experts with equal weights: a slow one ($\gamma=0.008$) at level 0.10 and a fast one ($\gamma=0.064$) at 0.06. The new error is large: only 4% of the past errors are at least as big, so $\beta_t=0.04$. Both levels were too high, and their losses are
$0.9\times0.06=0.054$ and $0.9\times0.02=0.018$. With $\eta=9.8$ the weights become 0.41 and 0.59: the expert that was closer gains. Both experts register a miss and move to $0.0928$ and $0.0024$. The next level is $0.41\times0.0928+0.59\times0.0024=0.040$, so the next radius is the 96% quantile of the past errors.

**In the code.** Eight steps $\gamma=0.001\cdot2^k$ for $k=0,\dots,7$; window length 100, which gives $\sigma=1/200$ and $\eta\approx9.8$. The level used is the **weighted average** of the experts' levels, as in the reference implementation. The theory draws one expert at random.

---

## SF-OGD

**Problem.** The right size of $\eta$ depends on the units and on the noise. **Idea.** Divide by the size of the gradients seen so far (Bhatnagar et al. 2023; Orabona & Pál 2018):

$$
q_{t+1}=q_t-\frac{\eta}{\sqrt{G_t}}\,g_t,\qquad g_t=\alpha-\mathrm{err}_t,\qquad G_t=\sum_{r\le t}g_r^2 .
$$

The effective step shrinks like $1/\sqrt t$: large corrections at first, fine tuning later.

!!! abstract "Coverage bound"
    If $0\le s_t\le D$ and $0\le q_1\le D$, then for every sequence $\displaystyle\Bigl\lvert\frac1T\sum_{t\le T}\mathrm{err}_t-\alpha\Bigr\rvert\le\frac{D+2\eta}{\eta\sqrt T}$.

**Proof** (our write-up, following the argument of Angelopoulos, Barber & Bates 2024, Thm 2, for changing step sizes).

1. *The radius stays in a box.* If $q_t>D$, every score is covered and $q$ goes down; if $q_t<0$, no score is covered and $q$ goes up. One step is at most $\eta\lvert g_t\rvert/\sqrt{G_t}\le\eta$, because $g_t^2\le G_t$. So $q_t$ stays between $-\eta$ and $D+\eta$, a box of length $D+2\eta$.
2. *Solve the update for the error:* $g_t=(q_t-q_{t+1})/\eta_t$ with $\eta_t=\eta/\sqrt{G_t}$. Sum over $t$ and rearrange (summation by parts), with $c$ the midpoint of the box:

    $$
    \sum_{t\le T}g_t=\frac{q_1-c}{\eta_1}-\frac{q_{T+1}-c}{\eta_T}+\sum_{t=2}^{T}(q_t-c)\Bigl(\frac1{\eta_t}-\frac1{\eta_{t-1}}\Bigr).
    $$

3. Each $\lvert q_t-c\rvert\le(D+2\eta)/2$, and $1/\eta_t$ is increasing, so the whole sum is at most $\frac{D+2\eta}{2}\cdot\frac2{\eta_T}=(D+2\eta)\sqrt{G_T}/\eta$ in absolute value.
4. $G_T\le T$. Divide by $T$. $\blacksquare$

The original paper states the weaker rate $\mathcal O(T^{-1/4}\log T)$ in its Theorem 4.2.

**Worked example.** Let the largest calibration error be 8 MPa. The code sets $\eta=8$. After 189 warm-up residuals of which 10% are misses, $G\approx189\,(0.1\times0.81+0.9\times0.01)=17.0$. A miss now adds $8\times0.9/\sqrt{17.8}=1.71$ MPa to the radius, and a hit removes $8\times0.1/\sqrt{17.0}=0.19$ MPa.
With $\eta=D$ the bound is $3/\sqrt T$: 0.31 for $T=95$ and 0.16 for $T=365$. That is several times better than ACI's at these sizes, though still loose.

**In the code.** The method runs through the out-of-fold training errors first and continues on the test stream, so $T$ in the bound counts both. The radius is never allowed below 0. This clamp can only make $q$ larger than in the proof, so the bound on *too many misses* still holds. If a test error exceeds the calibration maximum, $D$ is that larger error.

---

## SAOCP

**Problem.** SF-OGD's steps shrink, so after a late change it reacts slowly. **Idea.** Start a fresh SF-OGD at every time step, let each live for a limited period, and combine them with weights that reward recent success. Some expert is then always young enough to have started just after the change (Bhatnagar et al. 2023).

**Construction.**

1. The expert born at time $t$ lives $8\cdot2^{u}$ steps, where $2^u$ is the largest power of 2 that divides $t$. Most experts are short-lived and a few live long. Every window is covered by suitable experts, while the number alive at once grows only like $\log t$.
2. Each expert plays a betting game against the combination. Its gain $g\in[-1,1]$ is the scaled difference between the combination's pinball loss and its own. It bets the fraction (sum of its past gains)/(age) of its wealth $1+\sum g\,w$. This is the Krichevsky–Trofimov rule of *coin betting*: wealth grows only by being repeatedly better than the
   combination, and there is no learning rate to choose.
3. The weight of an expert is its positive bet times a prior that favours early birth times. The radius is the weighted average of the experts' radii.

**Worked example.** *Lifetimes:* the experts born at $t=1,2,3,4$ live 8, 16, 8 and 32 steps; the one born at $t=8$ lives 64. *Betting:* an expert gains $0.5$ in its first step. It then bets $0.5/1\times1=0.5$. If it gains $0.3$ next, its wealth is $1+0.3\times0.5=1.15$ and its next bet is $(0.5+0.3)/2\times1.15=0.46$. An expert whose
gains sum to less than zero gets weight 0.

**Guarantee.** On *every* window of $k$ steps the total pinball loss exceeds that of the best fixed radius for that window by at most $15D\sqrt{k(\log T+1)}$ (their Prop. 4.1). This is what "strongly adaptive" means. The coverage bound (Thm 4.3) is proved for a variant that draws one expert at random and depends on how smoothly the
weights change; the notebook uses the averaged version, as the reference code does.

---

## Online split, CV+, J+aB and MFCS

These names appear in the notebook. Several of them are **not** feedback methods.

| Name | What it computes | Reacts to test labels? |
|---|---|---|
| Online split | One radius: the conformal quantile of the out-of-fold training errors, around the full-data model | No |
| MFCS split | The same computation; the results are identical | No |
| Online CV+, online J+aB | [CV+ / J+aB](cv-plus.md) votes, plus one vote $\hat f(x_t)\pm s_r$ for every past test error $s_r$ | Yes: the calibration set grows |
| MFCS full | For each $t$: refit the model on the training rows and all revealed test rows, recompute 5-fold errors, take their conformal quantile | Yes: model and radius are rebuilt |

**Worked example.** Concrete has 189 training rows. Online split uses the $\lceil0.9\times190\rceil=171$st smallest out-of-fold error for *every* test row. Online CV+ at the 41st test row has $189+40=229$ votes on each side and uses rank $\lceil0.9\times230\rceil=207$. MFCS full at the same row fits a model on 229 rows, obtains 229 new out-of-fold errors, and also uses rank 207.

**What can be said about their coverage.** If the training and test rows are exchangeable, each uses honest errors with a rank of $\lceil(n+1)(1-\alpha)\rceil$, so coverage near 90% is expected. No published theorem covers these exact constructions, and **no long-run guarantee applies**, because nothing corrects a persistent error. MFCS full also moves its test rows into
training, which helps under slow drift.

**On the name MFCS.** *Multistep feedback covariate shift* is the setting of Prinster, Stanton, Liu & Saria (2024), who derive split and full conformal methods for it. In that work each calibration score gets a **weight** computed from how the data collection depended on earlier data. The notebook's variants use no such weights. They share
the name but not the method, and that paper's guarantee does not transfer to them.

---

## COP

**Idea.** The gradient step reacts *after* a miss. If recent scores show that the radius is already too large or too small, correct it *before* the next miss: be optimistic that the near future resembles the recent past (Hu, Wu, Xia & Zou 2026).

**Derivation.** The slope of the *expected* pinball loss at radius $q$ is $F(q)-(1-\alpha)$. Estimate $F$ by the empirical distribution $\hat F_t$ of a recent window and add a second, predictive step:

$$
\tilde q_{t+1}=\tilde q_t-\eta_t(\alpha-\mathrm{err}_t),\qquad
q_{t+1}=\tilde q_{t+1}-\lambda\,\eta_t\bigl[\hat F_t(\tilde q_{t+1})-(1-\alpha)\bigr],\qquad\lambda=0.5 .
$$

If 97% of recent scores lie below $\tilde q_{t+1}$, the bracket is $+0.07$ and the radius shrinks at once.

!!! abstract "Theorem (Hu et al. 2026, Prop. 2)"
    If $0\le s_t\le B$ and the optimistic terms satisfy $\lvert M_t\rvert\le M$, then with a constant step $\eta$ the long-run miss rate is within $\dfrac{B+(2+6M)\eta}{\eta T}$ of $\alpha$, for every sequence.

**Why it holds.** The correction is bounded, so $q_t$ and $\tilde q_t$ differ by at most a multiple of $\eta$. Hence if $\tilde q_t$ is well above $B$ the row is covered and $\tilde q$ falls; if it is well below 0 the row is missed and $\tilde q$ rises. So $\tilde q_t$ stays in a box, and the telescoping argument of ACI applies to $\tilde q$. The forecast $\hat F_t$ may be completely wrong: it affects the
widths, never the long-run coverage.

**Worked example.** Let the recent scores range over 8 MPa, so $\eta=0.05\times8=0.4$, and let $\tilde q_t=5.00$. After a miss, $\tilde q_{t+1}=5.00+0.4\times0.9=5.36$. If 80% of the recent scores are below 5.36, then $q_{t+1}=5.36-0.5\times0.4\times(0.80-0.90)=5.38$: the data agree that the radius is still too small.

**In the code.** $\eta_t$ is 0.05 times the range of the most recent scores (FIX N8), so it varies with $t$; the paper's Theorem 2 covers varying steps. The window has $\min(50,\lfloor n_{\text{test}}/2\rfloor)$ scores, and the correction is switched on only after that many test rows. For the first half of a small test set COP is therefore plain gradient descent.

---

## How to read online results

* Compare coverage with 90%, but remember that the proven bounds are loose at $T\le365$.
* **They have seen more.** At row 80 they know 79 test labels. Their widths are not directly comparable with those of notebook 5.
* On a static table, "time" is the stored row order. A different order would give different numbers.
* The average coverage can hide long stretches of misses. Look at the interval plots.

## When they fail

* **Labels arrive late or never.** Then there is no feedback.
* **Local miscoverage.** A method can alternate between intervals that are far too wide and far too narrow and still average 90%.
* **Short streams.** The adjustment has no time to work.

## References

Gibbs & Candès (2021), *Adaptive conformal inference under distribution shift*, NeurIPS. Gibbs & Candès (2024), *Conformal inference for online prediction with arbitrary distribution shifts*, JMLR 25. Bhatnagar, Wang, Xiong & Bai (2023), *Improved online conformal prediction via strongly adaptive online learning*, ICML. Orabona & Pál (2018), *Scale-free online learning*.
Angelopoulos, Barber & Bates (2024), [*Online conformal prediction with decaying step sizes*](https://proceedings.mlr.press/v235/angelopoulos24a.html), ICML. Prinster, Stanton, Liu & Saria (2024), [*Conformal validity guarantees exist for any data distribution (and how to find them)*](https://proceedings.mlr.press/v235/prinster24a.html), ICML. Hu, Wu, Xia & Zou (2026),
*Distribution-informed online conformal prediction*, ICLR.
