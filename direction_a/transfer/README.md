> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Do targeted experiments help on real data?

**One practical win, with a narrower explanation than the simulation suggested.** On CIFAR-100, the vision transformer learned the weaker of two image tasks better when we spent more of a fixed budget on the harder task. Giving it the split chosen on a different run worked equally well. The repeated decisions do not appear to need information specific to that run. The language study was inconclusive and neither handwriting nor motion forecasting benefited.

Three-page research brief (`output/pdf/real_data.pdf`) · [Theory and its assumptions](../multirank/README.md) · Background and relevant baselines (`related.md`)

## Experiments and decisions

The motivating [three-direction simulation](../multirank/three_check/feedback.md) had known, tied signals, Gaussian panels and a severe prior penalty for adding a direction. Three questions separate the parts likely to matter in applications.

1. **Can the theory set an actual count?** Estimate two strengths from one set of people. Use the predicted count on different people. Check both the posterior mean and the raw average at that count. This is the closest test of the [budget theorem](../multirank/theorem.md).
2. **Do sequential choices improve real predictions?** Request additional observations from one of two queues. Use an actual continuous factor posterior and independent test observations. Check whether apparent evidence on chosen observations also improves prediction on fresh observations.
3. **Can the idea guide neural labeling?** Allow coarse groups to be known, buy fine labels, and train a shared neural adapter. Give each rule identical deployment budgets and candidate orders. A decisive control gives each run the label split chosen on a separate stream of the same tasks. It tests whether the current examples contain useful guidance beyond stable differences between tasks.

We ran all three designs. We prioritized these over training a large model from scratch because they allow matched repeated comparisons, strong alternatives and tests of the proposed mechanism. They are retrospective acquisition studies. All outcomes are from real records. The tasks, query costs, access to grouping information and model assumptions are experimental choices. No result establishes the effect of an intervention that physically changes the source of the records.

## What happened at equal cost

| Study and evaluation unit | Per-run budget | Equal | Feedback | Difference in percentage points, 95% interval |
|---|---:|---:|---:|---:|
| [CIFAR-100, ViT-B/16](vision/README.md), 10 task pairs | 128 labels | 70.14% | 71.69% | **+1.55 [+0.15, +2.95]** |
| [CLINC150, BERT-base](language/README.md), 5 domain pairs | 256 labels | 79.28% | 79.51% | +0.23 [−0.35, +0.81] |
| [FEMNIST](posterior/README.md), 1,299 unseen writers | 8 images | 37.57% | 36.49% | −1.08 [−2.93, +0.77] |
| [WISDM phone gyroscope](field/README.md), 27 unseen people | 12 windows | 39.55% | 35.80% | **−3.76 [−7.00, −0.46]** |

Neural outcomes are the lower of two test accuracies per draw, averaged over 32 draws per pair and then over pairs. Intervals use the paired task means, with exact sign-flip checks. The last two outcomes are posterior-mean predictions within a prespecified calibration-based tolerance on separate observations. Those intervals resample paired people or writers. The handwriting primary comparator was a calibrated 5/3 split. Feedback scored +0.92 points against it [−1.00, +2.85]. Its comparison to an equal split was a secondary audit. Read each row separately. These outcomes, error units and populations differ.

### Why the vision result is interesting

The image gain appeared in eight of ten pairs. The mean across both tasks changed by just −0.05 points. On the same data, the gain over equal sampling also appeared with ViT heads alone (+1.52 points) and frozen ResNet-50 with ridge (+1.23). A retrospective decomposition found that the three pairs with the largest difficulty differences supplied 79.5% of the net gain. The measured label curve (`vision/price_comparison.csv`) put feedback at 128 between equal splits at 144 and 160. Neither difference was conclusive. We cannot promise a particular label saving.

The key control **swapped the final counts** between runs on disjoint streams. Swapped counts reached 71.75%. Feedback minus swapped was −0.05 points [−0.16, +0.05]. A simple leave-one-out loss rule reached 71.79%. A fixed split learned from 500 extra historical labels per group reached 72.35%. The latter has a different information budget. The results support trying unequal allocation when tasks vary greatly in difficulty. They provide no compelling reason to keep responding to a particular stream once a good split is known.

Both neural experiments trained **rank-four updates in the last transformer block and two task-specific heads**. Most weights in ViT-B/16 (85.8 million in the backbone) and BERT-base (109.5 million) stayed frozen. ResNet-50 was a fixed feature extractor. All assumed group identity before purchase and at evaluation. The numerical criterion for allocating labels is a proxy for class separation. The posterior theorem does not apply directly to this training algorithm. Ridge on BERT features with equal sampling reached 82.49%, higher than all of the BERT adapter results on this task.

### Does the count formula transfer?

The [handwriting budget study](budget/README.md) used 649 calibration and 650 evaluation writers from a repartition of the same FEMNIST archive. Each panel draws four images with replacement from screened populations. The degree of prior concentration is imposed. The original nominal 80% plans achieved **36.1%, 59.0% and 70.0%** as that concentration increased. The strongest setting barely cleared a broad 70–90% diagnostic range. Its entire Monte Carlo interval fell below 80%.

A [follow-up](budget/gap.csv) applied the existing [near-tie correction](../multirank/crossover/README.md) on new random paths through those same evaluation pools. The original and corrected plans both targeted 80%.

| Imposed log N | Original panels and recovery | Corrected panels and recovery | Assume equal strengths |
|---:|---:|---:|---:|
| 8 | 14 / 37.5% | 18 / 63.7% | 20 / 73.2% |
| 32 | 47 / 55.0% | 52 / 74.8% | 56 / 84.1% |
| 128 | 173 / 67.4% | 178 / 76.3% | 188 / 87.8% |

Accounting for similar strengths recommended four or five more panels and moved recovery closer to 80% each time. This comparison varies cost and measures calibration. The unshrunk average already reached 100% in the largest setting at 173 panels. The steep transition describes this model's resistance to revising its prediction. The underlying data can support other estimators much earlier. These resampling experiments use real empirical variation with unequal covariances, a working Gaussian likelihood, imposed prior strengths and no screening charge. The formulas are asymptotic and the empirical checks are conditional on this archive.

### When the chosen evidence is misleading

In both the [writer audit](posterior/audit.csv) and [phone audit](field/evidence.csv), the controller raised the evidence it measured on the very observations it selected. Rescoring the same allocations on independent images or later sensor readings removed that apparent benefit. Prediction MSE increased. Two further motion channels on the same people also had higher MSE. The watch gyroscope retained a positive evidence difference even on future observations. A better score need not imply better prediction. All 153 sensor source files used passed length and CRC checks. Both archive transfers ended early and the incompletely available watch accelerometer channel was omitted.

## Implications and further tests

* When labeled history exists, benchmark a fixed task split chosen on separate data. Keep track of those extra labels. When history is absent, a short pilot can be useful on uneven tasks. Use an independent audit sample to decide whether updating again adds value.
* The most informative next neural test would give different runs **different underlying task difficulties** through naturally changing domains or time periods, with future examples held out by time. Compare feedback to a historical policy, a paid pilot, and counts swapped within the same pair across periods. A benefit against all three at a matched cost would identify a reason to update. The present experiments have stable group distributions.
* For posterior budgets, the priority is finite-sample confidence calibration under unequal noise. Evaluate future refinements on a fresh population with actual measurement costs. A comparison to the sample mean or a simple random-effects predictor is essential.

## Verification and compute

Plans and hashes are local records, without independent registration timestamps. The first vision comparison was specified before classification results. Additional vision budgets were planned during feature extraction. The dense label grid, the explanation based on task gaps, and the handwriting correction are exploratory. The text study was planned after seeing CIFAR and before scoring text. The individual reports describe the remaining decision rules and departures.

One temporary RunPod NVIDIA A40 ran the large neural jobs on 17 December 2026. Provisioning to removal took about 15 minutes. At the observed rate of $0.59/hour this is **about $0.15** in compute, an estimate rather than an invoice. The pod was removed after retrieval and checksum verification. The local package includes scripts, model and input digests, frozen schedules, neural outcomes, posterior feature arrays and all analysis tables. We did not retain the large model checkpoints or feature caches.

From this directory run the command below for a clean, offline reproduction using Python 3.9, NumPy 1.26.4, pandas 2.3.3, SciPy 1.13.1 and pytest 8.4.2. It creates a temporary copy, runs focused tests, evaluates the posterior studies from the compact public-data summaries, and rebuilds the neural analyses from archived model outcomes. It compares all 47 derived CSVs byte for byte on this platform. Different linear algebra libraries can change final digits. The per-study reports describe raw-data and GPU reproduction. A second 128-label vision training pass reproduced every archived correctness bit. The project-wide CPU suite passed all 130 tests. The GPU-specific checks ran separately on RunPod.

~~~sh
python3 -B replay.py
~~~

The brief generator (`build_brief.py`) additionally uses ReportLab. The [vision](vision/README.md), [language](language/README.md), [handwriting](posterior/README.md), [budget](budget/README.md) and [motion](field/README.md) reports give source attribution, preprocessing, uncertainty estimates, protocols and executable commands.
