> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# When a second latent direction changes the intervention budget

Two redundant directions let a fitted matrix explain a change in one entry while still missing an entire independent component. The dominant competitor can therefore change during an experiment. This note gives the sample size for the actual Bayesian posterior mean to move past that competitor. The main result allows heterogeneous noisy anchors and a fixed true rank $d$ fitted with rank cap $d+2$. The block experiment observes the full missing panel each time in independent isotropic Gaussian noise. Printable research note (`two_extra_budget.pdf`) · [Model and proof](theorem.md) · [Equal-strength components](ties.md)

## How many new readings?

Let $\ell_1$ be the log cost for one redundant direction to have a macroscopic loading. Let $\ell_2$ be the additional log cost for a second such direction. The anchor geometry gives both quantities. In the equal-precision case let $n$ be the precision, $p$ the number of lower rows, and $q=k-d$ the number of complete anchor columns beyond those spanning the observed upper rows. Up to bounded terms,
\[
\begin{aligned}
 \ell_1&=\tfrac12(q-p-1)_+\log n+{\bf1}_{q=p+1}\log\log n,\\
 \ell_2&=\tfrac12(q-p+1)_+\log n+{\bf1}_{q=p-1}\log\log n .
\end{aligned}
\]
Unequal precisions and weakening signals use two one-dimensional integrals of the same measured anchor geometry. Their radial exponents are $p+1$ and $p-1$. With fixed profiles the sorted-count formula in the proof gives both costs explicitly.

For miss probability $\delta$, fixed change, noise standard deviation $\sigma$ and the accuracy margins below, the minimum deterministic count has the form
\[
 m_\delta=\frac{L+\sqrt{2L}\,z_{1-\delta}+o(\sqrt L)}{D}.
\]

| Target | Cost $L$ | Information $D$ per acquisition | Confidence quantile |
|---|---:|---:|---|
| A scalar change of size $\Delta$ | $\ell_1$ | $\Delta^2/(2\sigma^2)$ | Standard normal |
| A whole block with different nonzero singular values $s_1>s_2$ | $\ell_2$ | $s_2^2/(2\sigma^2)$ | Standard normal |
| A whole block with two equal singular values $s$ | $\ell_2$ | $s^2/(2\sigma^2)$ | Largest eigenvalue of a symmetrized $2\times2$ Gaussian matrix |

A scalar acquisition reads one entry. A block acquisition reads every entry once; its cost unit is one complete panel. The scalar tolerance is strictly less than $|\Delta|$; the block Frobenius tolerance is strictly less than $s_2$. The global minimum-count statements require a diverging first cost, fixed dimensions, sufficiently precise spanning anchors, and the prior/noise conditions in the proof. For the distinct case, a stopping rule using prefixes of the same repeated direct experiment has the same two terms under the stated assumptions. The tied result is for deterministic counts. Distinct-case stopping argument and bounded-cost caveat (`geometry.md`)

With distinct singular values, the rank-one posterior fits the stronger component before the experiment has established the weaker one. At the last transition the relevant evidence compares the full truth with its best rank-one approximation. For equal strengths there is a continuum of equally good rank-one approximations. Experimental noise selects one; the weaker evidence direction sets the crossing. At the central leading count $m=L/D$, the limiting success drops from $0.500$ at a fixed gap to $(1-1/\sqrt2)/2=0.14645$ at an exact tie. Achieving 50% confidence at a tie takes a **positive** correction with $z_{0.5}=0.87113$. The theorem treats a fixed gap or an exact tie. Gaps shrinking on the experimental noise scale would require a crossover formula.

## Numerical evidence

| Continuous posterior calculation | Prediction | Observed |
|---|---|---|
| Two ordered radii, heterogeneous anchors | First cost slope 0.50; incremental cost slope 1.40 per unit $\log N$ | 0.50257 and 1.40000. The first cost also has a $\log\log N$ term. |
| Recover $\operatorname{diag}(2,1)$ at $\log N=4096$ | Central recovery about 50% at 11,469 full panels | 52.3% across 384 transcripts. At the 3,113 panels obtained by comparing with zero alone, 0/384 recovered both components. |
| Recover the $2\times2$ identity at $\log N=16384$ | Central recovery 14.6% | 13.9% across 1,024 transcripts, Monte Carlo SE 1.1 percentage points. |
| One nonzero entry, known upper profiles, two spare factors | Bounded, $\log\log N$ and $\tfrac12\log N$ costs in three anchor designs | All three regimes reproduced. In the two diverging cases central success reached 45.2% and 45.6% at log cost 512. |
| One nonzero entry in a $4\times7$ matrix fitted at rank at most three | $0.2\log N+\log\log N+O(1)$ from the heterogeneous anchors | Leading slope 0.20011 and residual log-log slope 0.99909. At three projected confidence offsets the probabilities were 0.144, 0.470 and 0.825. |

The numerical estimators integrate both continuous singular radii and the right-factor uncertainty. They condition on a specified set of centered anchor observations and known upper profiles. The strict rank cap in the four-row check distinguishes a constrained matrix model from the two-lower-row block calculation, where the singular factor prior still operates even though the rank cap equals the number of rows. Extreme $N$ values were represented on log scales to test the asymptotics. These tests quantify conditional numerical behavior. They do not estimate field performance. Scalar checks (`check/README.md`) · Strict rank-cap check (`strict_check/README.md`) · Two-component posterior (`block_check/README.md`)

Numerical check of anchor costs and block recovery probabilities (`figure.png`)

## What existing theorems imply

Aoyagi and Watanabe already give the homogeneous reduced-rank evidence coefficient. Factoring out one macroscopic loading and applying their theorem to the residual rank-one product gives the equal-precision shell costs above, including the log-log cases. Eckart–Young supplies the optimal rank-one competitor, and Eaton–Tyler supplies the local singular-value fluctuation at a tied signal. Gaussian switching of Bayesian model probabilities also has precedents. The additional work here obtains **relative** masses under unequal and weakening anchor information, lower bounds the continuous mass near each candidate prediction, and proves when the actual posterior mean reaches the final target. I found no checked theorem giving this complete two-stage budget directly. Detailed literature audit (`literature.md`) · [Aoyagi and Watanabe](https://doi.org/10.1016/j.neunet.2005.03.014) · [Eckart and Young](https://doi.org/10.1007/BF02288367) · [Eaton and Tyler](https://doi.org/10.1006/jmva.1994.1041)

## Applying and reproducing the calculation

From this directory the following examples use an externally calibrated pair of log costs, with the second argument interpreted as the *incremental* cost. The first example is for a distinct-signal block and the second is for a tied block.

~~~sh
python3 panel_budget.py --log-costs 100 300 --signals 2 1 --sigma 1 --miss 0.5
python3 panel_budget.py --log-costs 100 300 --signals 1 1 --sigma 1 --miss 0.5
~~~

Alternatively, pass an anchor file using the option shown below. The JSON object contains the list of effective precisions, one upper profile vector per column and the number of lower rows. Upper estimates must obey the measurement assumptions. The implementation reuses the preceding project's small-panel minor calculation. An externally supplied cost or a computed anchor cost must be large enough for asymptotic calibration. The count is rounded after solving the standardized crossing equation; its bounded-order terms have no general finite-confidence guarantee.

~~~sh
python3 panel_budget.py --anchors panel.json --signals 0.8 --miss 0.1
~~~

For example, a valid small-panel input is

~~~json
{"lower_rows":2,"counts":[1e20,1e20,1e20,1e16,1e13,1e7],
 "profiles":[[1],[0],[0],[0],[0],[0]]}
~~~

Run the source-only numerical replay in the project checkout with Python, NumPy and SciPy:

~~~sh
python3 direction_a/two_extra/replay.py
~~~

The clean replay verified five frozen protocols, passed ten tests, and regenerated all ten result tables (164 rows) byte for byte. The full project test suite passed 58 tests. All calculations ran locally on CPU.

The target is the specified posterior after a long observational history. A sample mean that uses only the new panels can learn a fixed change with many fewer observations. Open problems include general linear measurement menus for a genuinely rank-two change, anisotropic noise under Frobenius loss, and confidence laws for nearly tied components.
