---
title: "Predictive distributions: NGBoost, PGBM, IBUG, Treeffuser"
description: >-
  How four tree-based methods produce a standard deviation for every prediction: natural gradients, random leaf weights,
  tree-kernel neighbours and diffusion scores, with derivations and the reasons they are over- or under-confident.
---

# Predictive distributions: NGBoost, PGBM, IBUG, Treeffuser

*Used in [notebook 3](../methods/03_probabilistic_distribution.md).*

All four return a mean $\hat\mu(x)$ and a standard deviation $\hat\sigma(x)$, and the 90% interval is $\hat\mu\pm1.645\,\hat\sigma$. The question on this page is **where $\hat\sigma$ comes from**, because
that decides whether it can be trusted.

## The common guarantee, and its limit

!!! abstract "The log-likelihood is a proper score"
    Let $p$ be the true density of $Y$ given $x$ and $g$ any other density. Then

    $$
    \mathbb E_p[-\log g(Y)]-\mathbb E_p[-\log p(Y)]=\int p\log\frac pg\ \ge\ 0 ,
    $$

    with equality only for $g=p$.

**Proof.** The difference is $-\mathbb E_p[\log(g/p)]\ge-\log\mathbb E_p[g/p]=-\log1=0$ by Jensen's inequality. $\blacksquare$

So with unlimited data and a flexible enough model, maximum likelihood finds the true distribution. **With the training rows used twice, it does not.** Suppose that the model has fitted the training rows so closely that its
training residuals have standard deviation $r\sigma$, where $\sigma$ is the standard deviation of the errors on new rows and $r<1$. The likelihood is then maximised by $\hat\sigma\approx r\sigma$, and the 90% interval covers

$$
2\Phi(1.645\,r)-1 .
$$

| $r=\hat\sigma/\sigma$ | 1 | 0.7 | 0.5 | 0.3 | 0.2 |
|---|--:|--:|--:|--:|--:|
| Coverage of the "90%" interval | 90% | 75% | 59% | 38% | 26% |

This one table explains most of the poor coverages on the notebook page. Read backwards, NGBoost's 34% coverage on Concrete corresponds to a $\hat\sigma$ of about 0.27 times the real error size.

---

## NGBoost

### Idea

Let boosting predict the *parameters* of a Gaussian, $\mu(x)$ and $\log\sigma(x)$, instead of only a value. Improve both step by step so that the observed $y$ become more likely. Measure the steps in units of "how much the
distribution changes", not in units of the raw parameters.

### Symbols and assumptions

$\theta=(\mu,\log\sigma)$; $\ell(\theta,y)$ is the negative log-likelihood; $\mathcal I(\theta)$ the Fisher information; $\eta$ the learning rate. Assumption: $Y$ given $x$ really is Gaussian.

### Derivation

1. The loss of one row is $\ell=\log\sigma+\dfrac{(y-\mu)^2}{2\sigma^2}+\tfrac12\log2\pi$. With $z=(y-\mu)/\sigma$ its gradient is

    $$
    \frac{\partial\ell}{\partial\mu}=-\frac{z}{\sigma},\qquad \frac{\partial\ell}{\partial\log\sigma}=1-z^2 .
    $$

    The second line is the uncertainty engine: a row that is missed by more than $\hat\sigma$ ($z^2>1$) pushes $\hat\sigma$ up, a row inside pushes it down. The balance is reached when $\mathbb E[z^2]=1$.

2. The ordinary gradient depends on the units: measured in MPa or in kPa, the same step means something different. The **natural gradient** asks for the direction that lowers the loss most for a fixed change of the *distribution*, measured by
   the Kullback–Leibler divergence. Since $\mathrm{KL}(\theta\,\Vert\,\theta+d)\approx\tfrac12d^\top\mathcal I(\theta)d$, the solution is $\mathcal I(\theta)^{-1}\nabla\ell$.

3. For the Gaussian, with $z\sim\mathcal N(0,1)$ under the model,

    $$
    \mathcal I=\begin{pmatrix}\mathbb E[z^2]/\sigma^2&0\\0&\mathbb E[(1-z^2)^2]\end{pmatrix}=\begin{pmatrix}1/\sigma^2&0\\0&2\end{pmatrix},
    \qquad
    \mathcal I^{-1}\nabla\ell=\Bigl(\mu-y,\ \ \tfrac12(1-z^2)\Bigr).
    $$

    The mean is now updated by the plain residual, exactly as in least-squares boosting, and $\log\sigma$ by a quantity without units.

4. At each stage one tree per parameter is fitted to these natural gradients, a scaling factor is found by line search, and $\theta(x)$ takes a step of size $\eta$ (Duan et al. 2020, Algorithm 1).

### Worked example

Current forecast $\mu=30$, $\sigma=4$; the truth is $y=38$, so $z=2$. The natural gradient is $(-8,\,-1.5)$. A step of size 0.1 gives $\mu=30.8$ and $\log\sigma$ larger by 0.15, so $\sigma=4\,e^{0.15}=4.65$. The model moves towards the truth *and* admits more
uncertainty. The loss falls from 4.31 to 3.66.

### Reading and failure

The width varies from row to row and can be informative. But both trees are fitted on the training rows, whose residuals shrink as boosting continues. Step 1 then drives $\hat\sigma$ down to the *training* error. Settings tuned for the RMSE, as in this study, do not
prevent it. A held-out set for early stopping on the likelihood, or a conformal step, would.

---

## PGBM

### Idea

Keep ordinary gradient boosting, but treat each leaf value as an **estimate with an error bar**. A prediction is a sum of leaf values, so its variance is the sum of the leaves' variances.

### Symbols and assumptions

In a leaf with $N$ rows, $g_i$ and $h_i$ are the first and second derivatives of the loss, $\lambda$ the regularisation, $\eta$ the learning rate, and $\varrho$ an assumed correlation between successive trees. The output is assumed Gaussian.

### Derivation

1. The boosting leaf value is $-\bar g/(\bar h+\lambda/N)$, a ratio of two sample averages. PGBM treats $g$ and $h$ as random variables and expands the ratio to second order (Sprangers et al. 2021), which gives a mean and a variance for every leaf.
2. The notebooks use squared error, with $g_i=\hat y_i-y_i$ and $h_i=1$ for every row. All terms with the variance of $h$ vanish and the formulas shrink to

    $$
    \mu_{\text{leaf}}=\frac{\bar g}{1+\lambda/N},\qquad
    V_{\text{leaf}}=\frac{\hat\sigma_g^2}{(1+\lambda/N)^2},
    $$

    where $\hat\sigma^2_g$ is the sample variance of the **current training residuals in the leaf**.

3. Adding tree after tree, with correlation $\varrho$ between the running sum and the new tree:

    $$
    \hat y\leftarrow\hat y-\eta\,\mu_{\text{leaf}},\qquad
    V\leftarrow V+\eta^2V_{\text{leaf}}-2\,\eta\,\varrho\,\sqrt{V\,V_{\text{leaf}}} .
    $$

    The default is $\varrho=\log_{10}(n)/100$, about 0.023 for $n=189$.

4. The notebook draws 100 values from $\mathcal N(\hat y,V)$ per test row and uses their mean and standard deviation.

### Why it is over-confident (our derivation)

Follow one row through the ensemble when the trees fit the training data well. Each tree removes the fraction $\eta$ of the remaining residual, so the residual spread seen by tree $j$ is $s(1-\eta)^{j}$, where $s$ is the spread of the target. Ignoring $\varrho$ and $\lambda$,

$$
V=\sum_{j\ge0}\eta^2s^2(1-\eta)^{2j}=\frac{\eta}{2-\eta}\,s^2\quad\Longrightarrow\quad\hat\sigma=s\,\sqrt{\frac{\eta}{2-\eta}} .
$$

The noise level of the problem **does not appear**. In this idealised case $\hat\sigma$ is set by the learning rate: for $s=10$ MPa it is 2.3 MPa at $\eta=0.1$, 1.6 at $\eta=0.05$ and 0.7 at $\eta=0.01$. $V$ measures how much the leaf values wobble, not how much $Y$ scatters. This matches what
the notebook finds: 21% coverage on Concrete.

### Worked example

Tree 1: a leaf with $g=(4,6,5,9)$ and $\lambda=1$. Then $\bar g=6$, $\hat\sigma^2_g=4.67$, $\mu_{\text{leaf}}=6/1.25=4.8$ and $V_{\text{leaf}}=4.67/1.5625=2.99$. With $\eta=0.1$: $V=0.0299$. Tree 2: $g=(3,1,2)$ gives $\mu_{\text{leaf}}=1.5$, $V_{\text{leaf}}=0.5625$, and with $\varrho=0.023$
$V=0.0349$. After two trees the prediction has moved by $-0.63$ and $\hat\sigma=0.19$.

### Guarantee, reading and failure

There is no coverage guarantee, and the general argument for likelihood methods does not help either: $V$ is not fitted to anything. Read $\hat\sigma$ as a *relative* signal, larger where leaves are inhomogeneous, and not as an error bar in target units. It fails most visibly with a small learning rate and well-fitted training rows. The PGBM authors provide
`optimize_distribution`, which tunes the distribution and $\varrho$ on validation data; the notebook does not use it.

---

## IBUG

### Idea

Ask the trained trees which training rows they consider **similar** to the new one, and look at how much *their* targets scatter.

### Symbols and assumptions

$A(x,x_i)=\sum_{t=1}^{M}\mathbb 1\{\text{tree }t\text{ puts }x\text{ and }x_i\text{ in the same leaf}\}$ is the affinity; $\mathcal N_k(x)$ the $k$ rows with the largest affinity. Assumption: rows that the trees treat alike have similar distributions of $Y$.

### Derivation

1. A tree's prediction is an average over the rows in a leaf. Rows that share many leaves with $x$ are the rows that determine $\hat f(x)$, so affinity is the similarity the model itself uses.
2. The estimate is $\hat\mu(x)=\hat f(x)$ and

    $$
    \hat\sigma_{\text{raw}}(x)=\sqrt{\frac1k\sum_{i\in\mathcal N_k(x)}(y_i-\bar y_{\mathcal N})^2} .
    $$

3. What does this estimate? Let $m(x)$ be the true mean function. By the law of total variance, for a row drawn from the neighbourhood,

    $$
    \mathrm{Var}(Y)=\underbrace{\mathbb E[\mathrm{Var}(Y\mid X)]}_{\text{noise, what we want}}+\underbrace{\mathrm{Var}(m(X))}_{\text{the neighbours are not all alike}} .
    $$

    The second term is never negative, so with raw targets **IBUG leans towards intervals that are too wide**, the opposite of NGBoost and PGBM. It uses targets rather than training residuals, so it does not inherit the over-fitted residuals.

4. $k$ is chosen on a validation set by the Gaussian likelihood. A small $k$ gives a noisy $\hat\sigma$, a large $k$ gives distant neighbours. Then *either* a factor $\gamma$ *or* a shift $\delta$ is fitted on the same validation set: $\hat\sigma=\gamma\hat\sigma_{\text{raw}}+\delta$.

### Guarantee

None in finite samples. If $k\to\infty$, $k/n\to0$ and the neighbourhoods shrink to $x$, the second term vanishes and $\hat\sigma_{\text{raw}}(x)$ converges to the true conditional standard deviation, as for any nearest-neighbour estimate.

### Worked example

The five nearest mixes have strengths 31, 34, 36, 37, 42: mean 36, $\hat\sigma_{\text{raw}}=\sqrt{66/5}=3.63$. If the trees predict 37, the interval is $37\pm1.645\times3.63=[31.0,\ 43.0]$. It is centred on the model's prediction and not on the neighbours' mean.

### Reading and failure

A wide interval means that the trees put this row together with rows of very different strength. It fails when $k$ is large compared with the data, so that every row gets nearly the same neighbours and the same $\hat\sigma$, and for rows unlike any training row, whose "nearest" rows are not near. Rows held out for calibration are lost for training.

### What the code does

The trees are refitted on 70% of the training rows; the other 30% choose $k$, $\gamma$ and $\delta$. The published algorithm applies $\gamma,\delta$ to the variance; the released code applies them to the standard deviation. The candidates for $\gamma$ and $\delta$ are a coarse grid
($1,\,2.5,\,5$ times powers of 10), so the calibration is approximate. On Concrete IBUG on XGBoost covers 95.8% with width 16.4 MPa.

---

## Treeffuser

### Idea

Add noise to the target until only noise is left, and train trees to point back towards the data. Starting from pure noise and following the arrows gives a sample of $Y$ given $x$. Many samples give a distribution of any shape.

### Symbols and assumptions

$y_0$ is the standardised target; $t\in[0,1]$ the diffusion time; $\sigma_t=0.01\cdot2000^{\,t}$ the noise level, from 0.01 to 20; $p_t(y\mid x)$ the density of the noisy target; $\nabla\log p_t$ its **score**, the arrow that points uphill in density.

### Derivation

1. **Forward.** $y_t=y_0+\sigma_tz$ with $z\sim\mathcal N(0,1)$ (up to a negligible term from $\sigma_0$). At $t=1$ the noise is 20 times the spread of the data, so $y_1$ is almost exactly $\mathcal N(0,20^2)$ whatever $x$ is.
2. **Backward.** A diffusion can be run in reverse if the score is known (Anderson 1982; Song et al. 2021). With $g_t^2=\frac{d}{dt}\sigma_t^2=2\ln(2000)\,\sigma_t^2$, stepping back by $\Delta$ is

    $$
    y_{t-\Delta}=y_t+g_t^2\,\nabla\log p_t(y_t\mid x)\,\Delta+g_t\sqrt{\Delta}\;\xi,\qquad\xi\sim\mathcal N(0,1).
    $$

3. **The score can be learned by least squares.** The density of $y_t$ is a mixture of Gaussians centred at the possible $y_0$. Differentiating under the integral,

    $$
    \nabla\log p_t(y\mid x)=\mathbb E\Bigl[-\frac{y_t-y_0}{\sigma_t^2}\,\Big|\,y_t=y,x\Bigr]=\frac1{\sigma_t}\,\mathbb E[-z\mid y_t=y,x].
    $$

    A conditional expectation is what least-squares regression estimates. So it is enough to regress $-z$ on $(y_t,x,t)$ and divide by $\sigma_t$. Any regressor will do, including boosted trees. That is the whole trick of Beltran-Velez et al. (2024).

### Guarantee

With the exact score, infinitely many steps and infinite final noise, the samples follow the true distribution exactly. With a learned score and 50 steps there is no finite-sample guarantee.

### Worked example

Suppose $Y$ given $x$ is $\mathcal N(0,0.25)$ in standardised units and $t=0.5$, so $\sigma_t=0.447$ and $\sigma_t^2=0.2$. Then $y_t\sim\mathcal N(0,0.45)$ and the score at $y_t=0.6$ is $-0.6/0.45=-1.33$. One backward step with $\Delta=0.02$ has $g_t^2\Delta=0.0608$:
the point moves to $0.6-0.081=0.519$ and receives fresh noise of size 0.25.

### Reading and failure

On these datasets Treeffuser usually **over-covers with wide intervals**. Facts about the setup that bear on this:

* The trees must learn a function of $x$ **and** of $(y_t,t)$, but they use the hyperparameters tuned for predicting the mean from $x$ alone.
* Each training row is repeated with only 10 noise draws, and 10% of the rows are held out.
* An imprecise score does not pull the samples fully back to the data, which leaves extra spread. This is a plausible reason for the width; the stored outputs do not isolate it.

The notebook reduces the 200 samples per row to a mean and a standard deviation and builds a **Gaussian** interval from them. Skewness or several peaks, the main advantage of a diffusion model, do not reach the tables.

## When to trust which

| Method | $\hat\sigma$ is estimated from | Typical error |
|---|---|---|
| NGBoost | training residuals, through the likelihood | too small |
| PGBM | wobble of the leaf values | too small, depends on the learning rate |
| IBUG | targets of similar rows, calibrated on held-out rows | slightly too large |
| Treeffuser | samples from a learned score | too large here |

## References

Duan et al. (2020), *NGBoost*, ICML. Sprangers, Schelter & de Rijke (2021), *Probabilistic gradient boosting machines*, KDD. Brophy & Lowd (2022), *Instance-based uncertainty estimation for gradient-boosted regression trees*, NeurIPS. Beltran-Velez et al. (2024), *Treeffuser*, NeurIPS. Song et al. (2021),
*Score-based generative modeling through stochastic differential equations*, ICLR. Anderson (1982), *Reverse-time diffusion equation models*, Stochastic Processes and their Applications 12(3). PGBM, IBUG and Treeffuser details were read from their released source code.
