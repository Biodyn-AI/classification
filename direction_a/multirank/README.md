> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# How many interventions change a posterior prediction?

**17 December 2026 · Direction A · Research results and reproducible calculations**

The strongest design result is that **feedback can increase recovery at a fixed deadline even when the best advance allocation is already known**. With three equal directions, the best fixed allocation has limiting success of 2.49% at the leading threshold. A controller that rebalances row precision using earlier observations reaches 50%. In the paired simulation the posterior mean succeeded on **17 versus 239 of 512 trials**, a gain of 43.36 percentage points (Monte Carlo SE 2.19). All nine entries were read in every intervention. Both policies used the same number of interventions and total precision.

Four-page research brief (`output/pdf/intervention_budgets.pdf`) · [Proof of the feedback optimum](feedback/theorem.md) · [Three-direction experiment](three_check/feedback.md) · [Prior-art assessment](literature.md)

## Main results

An initial set of observations called anchors is consistent with several possible changes in a missing matrix block. The model uses a continuous low-rank factor prior. We ask how many new observations are needed for its posterior mean to predict the changed block within Frobenius error $h$ with probability at least $1-\delta$. Counts are pointwise at a specified alternative. A measurement is one whole panel unless otherwise stated.

| Question | Answer and proof |
|---|---|
| Can we go past two spare factors? | [Theorem 1](theorem.md) gives every intermediate and final rank threshold in fixed dimensions. One spectrum computes all incremental anchor costs, including uneven precisions and weak or noisy profiles. |
| What if two or more strengths nearly coincide? | [Theorem 1](theorem.md) gives a shifted Gaussian eigenvalue law. [Two-direction calculation and planner](crossover/README.md) show that a nominal 90% design reached 75.0% at half a standard error of separation. Correcting for the gap gave 88.3%. |
| Can adjusting the experiment help? | [Row precision theorem](feedback/theorem.md) gives matching adaptive lower and upper bounds. Floor constraints (`feedback/floor.md`) cover compulsory allocations and the confidence law at equality. The policy can learn the signal and rank given a deadline. |
| What if the readings are correlated or non-Gaussian? | [Theorem 2](correlated.md) compares all lower ranks in the observation law's own loss. A correlated Gaussian example skips rank one. Fixed canonical binary and Poisson panels are included. |
| Can we choose among available sensors? | [Theorem 3](feedback/menu.md) gives a second-order optimum over predictable choices from a finite menu of positive definite Gaussian sensors with a unique optimizing precision. For two preset diagonal sensors at a tie the central success is 25%. |
| Can the controller take one row projection at a time? | [Theorem 5](feedback/projections.md) gives the sharp optimum with no compulsory exploration for full row rank and comparable incremental costs. A schedule generator (`feedback/projections.py`) implements any batch of $n\ge p$ panels with at most $2p$ distinct projection settings, matching Gaussian information exactly at variance $\sigma^2/p$ per projected entry. |
| What if increasingly precise values are required? | [Theorem 4](accuracy.md) gives the maximum of the rank and estimation budgets with a joint confidence law when both matter. It uses additional regularity and known-profile assumptions. |
| Can we stop early? | All ranks (`crossover/multiple.md`) retain the same minimum available budget under a stated accuracy cutoff, including equality, or comparable log costs. [Two tied components](crossover/stopping.md) exhibit a different budget at loose tolerance. Rectangular blocks and shrinking gaps (`crossover/loose.md`) give the more general law and a critical case. |

## Using the budget

For isotropic Gaussian panels, let $s_1\ge\cdots\ge s_t>0$ be the singular strengths of the change and $\sigma$ the standard deviation per entry. Choose the first rank $j$ for which the norm of the remaining strengths is below $h$, excluding exact equality. With incremental cost $\ell_j$ from the anchors and confidence quantile $z$, the asymptotic prescription is
\[
 m=\frac{2\sigma^2}{s_j^2}
       \big[\ell_j+\sqrt{2\ell_j}\,z+o(\sqrt{\ell_j})\big].
\]
The cost is incremental because a lower-rank competitor can explain some of the data. A separated strength uses the ordinary normal quantile. In a tie, noise determines the most convincing lower-rank approximation. The ordered eigenvalue of a symmetrized Gaussian matrix supplies the relevant quantile. For fixed isotropic panels with complete recovery the central success falls from 50% to 14.64% to 2.49% as the weakest group grows from one to two to three.

For example, with $p=r=2$, one spanning profile and five zero profiles at equal precision $e^{40}$, the costs to bounded additive accuracy are 40 and 80. The second direction of a $(2,1)$ change controls at tolerance 0.5. The leading prediction is 160 panels. Adding the 95% correction gives 202 after rounding. From this directory use

```python
import numpy as np
from budget import incremental_costs, isotropic_budget

costs = incremental_costs(np.eye(1, 6), np.full(6, np.exp(40.)), p=2, r=2)
plan = isotropic_budget(costs, [2., 1.], noise=1., tolerance=.5, confidence=.95)
print(plan.panels)
```

The calculator (`budget.py`) uses a seeded simulation for exact ties. Use the [local gap calculation](crossover/README.md) for a pair close on the noise scale. The calculator rejects unresolved numerical spectra. The expansion omits lower-order shifts and is not a finite-sample confidence guarantee.

## How large were the effects?

| Comparison | Fixed budget | Empirical recovery |
|---|---:|---:|
| [Three tied directions, fixed identity vs repeated feedback](three_check/feedback.md) | 31,130 | 3.32% vs 46.68% |
| Two tied directions, fixed vs diagonal feedback vs free rotation (`feedback/README.md`) | 22,938 | 13.35% vs 23.44% vs 44.27% |
| [Three distinct directions, tolerance .45 vs .01700](accuracy.md) | 31,130 | 50.15% vs 28.86% |
| [Two tied directions, fixed end vs early stopping at tolerance .9](crossover/stopping.md) | 65,536 available | 0% vs 38.33% |

Each row is a separate comparison. The first three use centered initial readings and log N of 8,192. The last uses a different, more extreme anchor design. We evaluate the continuous posterior by numerical integration. Some additional diagnostics use likelihood scores alone and are identified separately. The first feedback diagnostic (`feedback/README.md`) missed its criterion. A separately specified follow-up with more frequent updates improved it. At finite counts the two-direction rotating controller was still 5.8 percentage points below its limiting forecast. The [primary three-direction study](three_check/README.md) also checks the anchor exponents under a strict rank cap and compares two integration methods. Its original 512 trials and the later feedback comparison use different seeds.

For loose tolerances there is a further distinction between predicting adequately and identifying the last component. At two equal strengths of one, a tolerance strictly between $1/\sqrt2$ and 1 allows the midpoint of competing rank-one fits to succeed. In the equal-precision example the log of the minimum stopping budget divided by log log log N tends to the reciprocal miss probability. The fixed-count requirement is of order log N. This is a pointwise asymptotic result about a forced posterior-mean report. It gives no practical assurance of an early stop at ordinary sample sizes.

## Prior work and limitations

[Treisman's December 2026 preprint](https://arxiv.org/abs/2612.21638) gives the homogeneous local rank costs directly. The singular-value perturbation law and the idea of balancing competing hypotheses adaptively also have prior theorems. [Kartik, Nayyar and Mitra](https://arxiv.org/abs/2005.07696) are a close precedent for a confidence threshold in active anomaly testing. The results to assess for novelty are the heterogeneous posterior mass bounds, the resulting prediction thresholds, the second-order feedback optima and the loss-dependent stopping transition. The [comparison](literature.md) explains why the reviewed statements alone do not supply those conclusions. Priority remains open.

The baseline hypotheses include a stable set of spanning anchors, positive diverging first cost, a specified factor prior and fixed dimensions. A field experiment may charge differently for a rotated precision, a partial panel or a separate sensor. The conclusions are for this posterior mean. They do not lower-bound what an estimator can do if it ignores the anchor odds. The simulations provide no new field validation. The projection theorem uses one row combination across all columns. It does not cover fully unrestricted single-entry sampling. Increasing dimensions and uniformly calibrated finite-budget guarantees remain open.

## Verify the package

From this directory run

```sh
python3 -B replay.py
```

The clean replay checks nine local SHA-256 protocol digests, the planning example and 43 tests. It regenerates 16 CSV tables containing 202 rows in a fresh temporary copy, using the prior two-direction kernel. The local run reproduced all 16 tables byte for byte with Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1 and pytest 8.4.2. The protocols distinguish primary comparisons and later diagnostic studies. Their digests do not supply an external timestamp. The full direction_a test suite passed 101 tests. These are small CPU jobs using sufficient statistics, so no RunPod instance was used. To rebuild the optional printable brief use python3 build_brief.py with ReportLab installed.
