> **Historical study.** The [data guide](../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Which experiments resolve a prediction in a singular model?

**Research result, 27 November 2026.** In a rank-constrained regression with a nonzero target, two experiments with identical nonzero local Fisher information give target errors differing by a factor of order √M at the same budget M. The more informative experiment attains a matching lower bound over adaptive measurements. The prediction survived held-out numerical checks. The archived biological evaluation reached its stopping rule: its grouped comparisons did not establish an acquisition advantage over Fisher or predictive variance. Printable research brief (`output/pdf/interventional_sample_complexity.pdf`)

**Posterior-mean follow-up.** For the point prediction at a nonzero rank-one truth, the direct fixed-confidence and expected-error budgets differ by a logarithmic factor. The two equal-Fisher probes reverse their expected-error ranking. A second theorem gives the optimal adaptive intervention count for learning a fixed departure from the observed relation. [Posterior-mean budgets, proofs and prior-art comparison](mean_budget/README.md)

**Generalizations.** The cost of learning a change can now be calculated for higher-rank matrices, unequal and noisy anchors, binary or count responses, and a menu of sensors with different costs. An adaptive pilot can recover an unknown direction at the oracle budget. The package includes a field replay against an independent air-quality reference. [Results, proofs and tools](generalization/README.md)

**Two extra latent directions.** In a fitted rank-$d+2$ model, recovering an entire rank-two change requires enough evidence for its weaker component. At equal component strengths the confidence correction has a different law. Direct numerical posterior integration checks both regimes. [Two-direction budgets, proofs and experiments](two_extra/README.md)

**Arbitrary fixed ranks and adaptive measurement.** The new results cover every rank threshold, near ties, correlated sensors, shrinking tolerances and optional stopping. In a three-direction tie, rebalancing precision raised posterior-mean recovery from 17 to 239 successes in 512 paired simulations at the same deadline. The [research overview](multirank/README.md) includes the proofs, fixed-panel calculator, conditional numerical tests, prior-art assessment and printable brief (`multirank/output/pdf/intervention_budgets.pdf`).

**Real datasets and neural networks, 17 December 2026.** On CIFAR-100, reallocating 128 labels raised the weaker task's ViT accuracy from 70.14% to 71.69%. A split learned on a separate stream achieved 71.75%. BERT did not corroborate the gain, and feedback failed to improve prediction on real handwriting and motion data. The near-tie formula improved budget calibration on empirical handwriting contrasts but still undershot 80% recovery. [Experiments and reproduction](transfer/README.md) · Three-page brief (`transfer/output/pdf/real_data.pdf`)

**Practical machine learning, 21 December 2026.** Choosing which images to review raised accuracy from 79.22% to 82.32% at fixed cost on ImageNet-16H. A learned selector for new classifiers beat MaxHerding by 0.49 percentage points on three datasets. Two fresh datasets showed savings over random sampling but no clear advantage over strong selection rules. Eight selected movie ratings also slightly outperformed twelve random ratings on MovieLens 10M. Tools, comparisons and limitations (`practical/README.md`) · Three-page brief (`practical/output/pdf/targeted_labels.pdf`)

**Testing against stronger ML baselines, 21 December 2026.** A classifier that can predict a class before seeing its first label averaged 59.76% across 16 datasets with five random labels. A simple missing-class threshold reached 58.01%. The comparison was exploratory. When we could choose the labels, strong coverage and clustering methods remained competitive. Reallocating movie questions also reduced error in two later cohorts. Results, comparison protocols and usable models (`frontier/README.md`)

**Few-shot classification with incomplete coverage, 21 December 2026.** On three new datasets with five labels across five possible classes, the residual classifier reached 46.05% versus 45.42% for the strongest of 28 planned alternatives. It made fewer false alarms and missed more unfamiliar examples. It led the planned alternatives by mean on 15 of 17 datasets including exploratory tests. [Results, CPU predictor and replication](incomplete/README.md)

**Improving accuracy and missing-class recall, 21 December 2026.** On four new datasets the graph and pair classifier reached 71.34% versus 69.08% for the strongest accuracy comparison. Missing-class detection rose from 72.25% to 77.94% against that same comparison. [Report, CPU model and replay](incomplete/advance/README.md)

**Beyond five classes, 21 December 2026.** The variable-class model led the comparisons at 10, 20, 30 and 50 classes. On five new datasets at 20 classes and 20 random labels, it reached 43.05% versus 41.87%. In an exploratory test, choosing 30 examples with MaxHerding reached 60.12% versus 56.99% with 40 random labels. [Results, CPU selector and classifier](incomplete/many/README.md)

## The minimum budget

In the main example a 3 × 5 matrix is represented by rank-two factors, and its true matrix has rank one. Three complete anchor columns and the upper row are measured N times per entry. The quantity of interest is a missing raw entry whose true value is 0.2. Two experimental probes have the same unit measurement norm, the same true mean, and the same nonzero Fisher matrix at the specified fitted representation. They measure a lower-minus-upper contrast in different missing columns. Define \(G=1+\log(N/M)\), with \(1\le M\le N\).

| Experiment | Target posterior-draw excess MSE at fixed high probability |
|---|---:|
| Repeated contrast in the target's column | \(\asymp 1/(M G)\) |
| Repeated contrast in the other column | \(\asymp 1/(\sqrt M G)\) |

For target MSE \(N^{-b}\), fixed \(0<b<1\), the optimal acquisition count is of order \(N^b/\log N\). This is a target-MSE law for the stated factor prior, empirical Gaussian likelihood and truth. It includes both shrinkage and uncertainty in a posterior draw. The lower bound covers any adaptive sequence of unit-Frobenius-norm matrix measurements with the same observational data and total budget. A separate fixed-pool result gives an optimal-order schedule using two nonparallel projections when the raw target is unavailable. [Nonzero rank-one theorem and matched-Fisher construction](nonzero_rank.md) · [Fixed-pool rule and adaptive proof](rectangular.md)

At the nonzero target, the measured exponent of the other-column/direct-column risk ratio was **0.49968**, against a frozen prediction of **0.5**. At \(M=2^{30}\) and \(N=2^{60}\) the ratio was 14,131. These are small quadrature jobs using Gaussian sufficient statistics. Independent finite-difference and dense Gaussian checks verify the Fisher tie and the conditioning formula. Held-out nonzero cases (`nonzero_rank_check/README.md`) · [Matched-Fisher results](nonzero_rank_check/contrast.csv)

## How changing the original data changes the answer

At the zero truth, two jointly observed anchor columns give the polynomial gap above in a 3 × 4 matrix. A third complete anchor changes the gap to order \(1+\log M\) in a 3 × 5 matrix. All **54 frozen numerical comparisons** passed across 144 configurations. At a nonzero rank-one truth with one informative upper anchor, one column is used to learn the row slopes and the effective anchor count falls by one. Two additional nonzero-target cases passed all 16 prespecified checks. [Zero-truth regimes](rectangular.md) · Numerical checks and plot (`rectangular_check/README.md`)

The third anchor can itself have a different budget. Give it K observations per lower entry and let \(H=1+\log[N/\max(K,M)]\). Direct target acquisition has risk of order \(1/[H\sqrt{M\max(K,M)}]\). Acquisition of the other missing entry has risk of order \((1+\log\min(K,M))/[H\sqrt{MK}]\). This joint law fixes the anchor budget before the final M experiments. It also has an adaptive lower bound. Across five values of \(\log K/\log N\), the largest absolute held-out slope after dividing by the predicted order was 0.0086, within the frozen 0.035 tolerance. [Joint-budget proof and numerical protocol](multirate/theory.md)

The original scalar example reproduces the population constant \(1/(4\sqrt{NM})\). Rare empirical Gaussian scores matter when comparing risks averaged over repeated datasets. For \(M=N^\alpha\) with fixed \(0<\alpha<1\), expected draw MSE divided by expected posterior-mean MSE is asymptotic to \(\log(N/M)\). The package gives the separate typical-dataset and averaged results. [Scalar seed and empirical likelihood](seed/README.md) · [Rare-score derivation](seed/annealed.md)

## Does this improve an acquisition decision in practice?

In a separate controlled model, the theorem-guided spanning schedule and output-coordinate Fisher design made exactly the same choices. At 192 measurements their mean draw MSE was 0.04277 across 64 datasets. The susceptibility rule achieved 0.03447 at this null truth. Projected SGD also behaved differently from posterior averaging: under an orthogonal-only probe its predictions were identical for two observationally indistinguishable truths, and initialization affected their size. Some finite-time SGD fits missed the declared optimization tolerance and were retained. [Seven-policy controlled experiment](rotation/README.md) · [Paired SGD comparison](optimizer/README.md) · Supporting triangular calculation (`triangular_check/README.md`)

The primary archival pilot used the original Norman K562 count matrix, 105 single conditions and 84 candidate pairs, with 42 other complete combinations evaluated in four held-out technical libraries. Acquisition costs, predictors and a decision rule were fixed before inspecting the expression outcomes. At 16 acquisitions the paired target-aware minus Fisher MSE difference was **−0.00210** (95% whole-pair bootstrap interval **−0.00579 to +0.00103**). Additive prediction from singles alone achieved 0.01371, below every queried bilinear interaction model. An ordinary main-effects ridge model on the target-aware selections achieved 0.01253. [Primary archive report and data provenance](archive/README.md) · [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6746554/)

The exploratory follow-up fitted a rank-factor posterior to two training-derived response scores on that same split. Its target-aware selector gave MSE **0.7492** against **0.7213** under Fisher selection with the same predictor. Their paired difference was **+0.0279** (95% interval **−0.0218 to +0.0876**). Predictive variance and random selection also lay within the paired uncertainty. This follow-up used the best linear update to score prospective candidates and recomputed the full posterior after each observed response. Its two-score MSE and the primary transcript-wise MSE have different units. [Factor-posterior follow-up](archive_rank/README.md)

The combination-level intervals and technical libraries come from one cell line, and pairs share constituent genes. The evidence supports a restricted sample-complexity result. The original archival pilot stopped before foundation-model adaptation. Even the largest data operation, aggregating the 1.13 GB compressed sparse matrix, fit on a single CPU. That archival pilot used no RunPod time.

## Reproduction and research status

The proofs specify the prior, truth class, measurement access, risk and range of counts. Exact identification, posterior-draw contraction and accuracy of a posterior-mean or SGD predictor can give different answers. Existing work covers low-rank design, partial identification, shrinkage and singular learning under distribution shift. Priority for this combination of sharp rate changes and adaptive lower bounds remains open. The full pasted brief supplied the project specification; its private linked portfolio PDF did not resolve through the public link. [Primary-source literature comparison](literature.md)

The package includes locally frozen protocols and SHA-256 digests, numerical tolerances, held-out outcomes and a compact normalized archival panel. The digests record local freezes without an external registration timestamp. From this directory run the offline replay below; the archive report also documents how to rebuild the panel from GEO. Python 3.9, NumPy, SciPy, pandas, Matplotlib and Pillow were used for the experiments. ReportLab builds the optional printable brief.

```sh
python3 replay.py
```

A clean temporary-copy replay regenerated 22 experiment outputs, compared 7,268 CSV rows and the two grouped score archives, verified 13 frozen protocol digests, and passed 19 unit tests. The public raw GEO files separately reproduced the compact panel.
