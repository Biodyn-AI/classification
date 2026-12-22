# Few-shot classification with 10 to 50 classes

**The classifier generalized beyond five classes. Choosing which examples to label had the larger practical effect.** On five new datasets with 20 possible classes, the new model reached **43.05%** accuracy with 20 random labels. The best comparator reached **41.87%**. With the same 20 examples chosen by Gaussian MaxHerding, those figures rose to **55.41%** and **54.17%**. The second comparison uses the best rival on the selected examples.

[CPU predictor and selector](predict.py) · [Usage](usage.md) · [Full overview](overview.csv) · [20-class scores](main20_report.csv) · [Label budgets](savings.csv) · [Reproduction](reproduce.md)

![Paired accuracy differences at five class counts and two labeling budgets](effects.png)

The two panels answer different questions. On the left every classifier sees the same labels and at least one class has no example. On the right every policy sees the same candidates and we count all draws, including those in which selection finds every class. A draw is a fresh pool and label allocation within a group of classes.

## What generalized

The [primary plan](plan.md) fixed 20 classes and 20 random labels before scoring. The proposed model averages three graph networks and three pair networks trained on earlier datasets. The graph estimates how much evidence can pass between neighbors. The pair networks also learn whether two examples have the same label. We made the operations independent of the order of the class IDs, scaled counts by the expected number of examples per class, and supplied the class count, relative pool size and label budget during training. Training used 5, 8, 10, 12, 15, 20, 25 and 30 classes. The 50-class evaluation tests extrapolation.

Each row below averages five dataset means equally. The pool contains 120 examples, or 60 at five classes. Every query is evaluated independently. The known set of possible IDs carries no semantic information. All methods can predict a class without a labeled example. At K labels, we have one label per class **on average**. Some classes receive multiple labels and others none.

| Classes | Accuracy at K labels | Best comparison | Gain in points [paired 95% interval] | Accuracy at 2K labels | Best comparison | Gain in points |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 68.07% | 68.76% | −0.68 [−0.83, −0.53] | 78.63% | 79.21% | −0.58 |
| 10 | 53.89% | 52.27% | +1.62 [1.47, 1.77] | 68.35% | 66.32% | +2.02 |
| **20** | **43.05%** | **41.87%** | **+1.18 [1.05, 1.30]** | **56.87%** | **55.31%** | **+1.56** |
| 30 | 37.98% | 37.12% | +0.86 [0.73, 0.99] | 50.98% | 49.79% | +1.18 |
| 50 | 32.77% | 32.07% | +0.70 [0.61, 0.79] | 44.41% | 43.50% | +0.91 |

The fixed model led all 42 comparison settings on pooled accuracy for each class count above five at both budgets. It led the best comparison within **39 of the 40 dataset, budget and class-count combinations** above five. The exception was ImageNet-A at 50 labels and 50 classes, where OSLO led by 0.06 points in two class groups. At five classes the [previous specialist](../advance/README.md) without a missing-class adjustment won on all five datasets. Use that specialist for five-class problems like these.

## Harder cases

| 20 classes, 20 random labels | Groups | Draws | Best comparison | New model | Gain in points |
|---|---:|---:|---:|---:|---:|
| ImageNet-A | 5 | 160 | 26.89% | 27.95% | +1.06 |
| Tiny ImageNet | 10 | 320 | 57.60% | 59.01% | +1.41 |
| NABirds | 22 | 704 | 50.86% | 51.58% | +0.72 |
| HUPD patent subclasses | 9 | 288 | 31.85% | 33.08% | +1.23 |
| AmazonCat product category sets | 12 | 384 | 42.33% | 43.61% | +1.29 |

For each row, the rival is chosen by its highest accuracy on that row. The strongest comparison pooled over the five datasets was a six-model network trained on the same historical bank, using residual similarities without learned message passing. The strongest standalone published adaptation was [OSLO](https://arxiv.org/abs/2301.08390) at 40.57%. Extending the previous specialist without retraining reached only 37.62% at its prior decision setting. Training the new architecture on fewer historical classes and only 5 to 15 classes per task already reached 42.94%. The wide graph alone reached 43.11%, a small edge over the fixed ensemble, with slightly lower detection recall.

* [Similar classes grouped together](hard20_report.csv) reduced accuracy by about ten points. The fixed model led 32.92% to 31.80%, a gain of 1.12 points [0.95, 1.30]. Only candidate-side means determined similarity. This grouping reuses the same datasets.
* Excluding both ImageNet-derived sets gave 42.76% versus 41.66%, a gain of 1.10 points [0.91, 1.29].
* On the [four previously studied datasets](prior20_report.csv) the gap was 45.88% versus 43.95%, or 1.92 points [1.77, 2.07]. All differences in the report are computed before rounding.

## Detecting a missing class and naming it

| 20 classes, 20 random labels | Accuracy | Detect any missing class | Correct missing ID | False alarm on represented classes |
|---|---:|---:|---:|---:|
| Previous specialist extended to 20 classes | 37.62% | 7.90% | 1.07% | 1.87% |
| Matched six-network comparison | 41.87% | 23.06% | 3.22% | 2.07% |
| **Fixed model** | **43.05%** | **30.35%** | **4.26%** | **3.35%** |
| Same model, larger missing-ID offset of 0.6 | 42.58% | 43.58% | 6.12% | 8.72% |

The first three rows use the same +0.1 adjustment. Against the matched comparison the planned gains were +7.29 points [6.84, 7.75] in detection and +1.03 [0.97, 1.10] in naming. False alarms rose by 1.28 points [1.13, 1.42]. Some alternatives also detected more than the fixed model by accepting more false alarms. For instance, the smaller residual model at +0.6 reached 43.58% detection and 10.73% false alarms.

We gave the rival access to test answers to check how much could be achieved by changing thresholds. At the fixed model's false alarm rate within each dataset and missing count, the matched comparison detected 28.02%, against our fixed 30.35%. Even with accuracy-maximizing thresholds in each stratum it reached 41.93%. These [diagnostics](operating_summary.csv) are retrospective. Within-task detection AUROC was 0.797 versus 0.786.

**The ID limit is severe.** If seven interchangeable names are missing, even perfect detection identifies the right one only one time in seven on average. The mean missing count was 7.30 at 20 classes and 18.78 at 50. At 50 the model chose a missing ID on just 6.82% of missing-class queries and named 0.37% correctly. Flagging a query for review whenever the total unadjusted missing mass exceeded one half detected 45.28%, with 18.60% false alarms. That review rule does not recover the name. [Decision analysis](reproduce.md#why-the-class-count-matters)

## Choosing which examples to label

The largest gain came from pairing the new classifier with a published batch selection rule. [MaxHerding](https://arxiv.org/abs/2407.12212) buys examples that best cover the remaining pool. We tested Gaussian widths 0.25, 0.5 and 1, plus farthest-first, facility location, k-means representatives and a [TypiClust adaptation](acquisition.md). We also trained a selector to predict how a purchase would change nearest-neighbor accuracy and how likely it was to cover a new class. None sees any labels before choosing the entire batch.

On the five new datasets, our selector left **4.43 IDs missing** and reached **54.68%** with 20 labels. MaxHerding at width 0.5 left **4.74 missing** and scored **55.41%**. The learned rule covered 0.31 more classes [0.22, 0.39] but lost 0.74 accuracy points [0.51, 0.96]. The learned rule was competitive at 10 and 50 classes, with neither accuracy margin clearly positive. [All selection results](purchases.csv)

We kept width 0.5 for the [budget follow-up](savings_plan.md). Twenty-five and thirty purchases use respectively 37.5% and 25% fewer labels than forty. Every cell includes all draws, including complete coverage. Only the numbers of labels and their placement change.

| 20 classes | 20 random | 20 selected | 25 selected | 30 selected | 40 random |
|---|---:|---:|---:|---:|---:|
| Five new datasets | 43.05% | 55.41% | 58.37% | **60.12%** | 56.99% |
| Similar classes grouped together | 32.92% | 40.86% | 43.34% | **44.91%** | 43.79% |
| Four earlier datasets | 45.88% | 58.91% | 63.20% | **65.66%** | 61.74% |
| Three DINOv2 test splits | 56.63% | 76.28% | 80.31% | **81.75%** | 75.96% |

**Thirty selected labels were the more reliable choice.** Compared with 40 random labels, the gains were 3.13 points [2.77, 3.49] on the five new datasets, 1.11 [0.66, 1.57] on similar classes, and 3.91 [3.40, 4.43] on the earlier four. Some individual similar-class tests still favored 40 random labels. Twenty-five selected labels won on average for the ordinary groups, but fell behind on ImageNet-A, patents, TU-Berlin and the pooled similar-class test. These are exploratory comparisons of specific budgets. They do not identify the minimum number of labels required.

The selected-label comparison separates the contributions. On identical MaxHerding purchases at 20 labels the new model beat the best of the 42 settings by **1.24 points [1.10, 1.38]** on the five new datasets and **2.02 [1.81, 2.22]** on the earlier four. Most of the gain over randomly supplied labels belongs to selection. Width 0.5 was chosen after the first selection comparison on the five new datasets. The earlier four had no purchase results in this study when the follow-up was fixed. [Budget results and checks](savings.csv)

## Different image encoder and open-set tasks

On the test classes of CIFAR-FS, FC100 and miniImageNet we used frozen DINOv2 features. With twenty random labels and missing classes the result was 56.63% versus 55.78%. When the pool contained **only** one labeled example of each of the 20 classes, the new model trailed EOL by 0.05 points, 73.89% versus 73.94%. At five balanced shots it led ridge by 0.10 points. With the extra unlabeled pool the gains were 0.38 and 0.27 points at one and five shots. The practical case for the new model is strongest with incomplete coverage. [All six conditions](dino20_report.csv)

**Historical diagnostic.** Use the matched [full-batch](../../paa/standard.csv) and [held-out](../../paa/fold.csv) results for comparisons in the paper.

A separate exploratory [open-set test](open_summary.csv) supplied labels for ten classes and left ten classes entirely unfamiliar. It gave [EOL](https://arxiv.org/abs/2408.02052), OSLO and [OSTIM](https://arxiv.org/abs/2206.09236) access to the entire unlabeled query batch. The fixed networks predicted one fifth of the queries using the other four fifths as the unlabeled pool, without retraining. The joint metric credits a known example only when correctly classified and ranked as more familiar than a random unknown example. This is the area under the open-set classification rate curve.

| Shots per known class | Method | Known accuracy | Detection AUROC | Joint area |
|---:|---|---:|---:|---:|
| 1 | Strongest published control per metric | 85.54% | 89.04% | 78.18% |
| 1 | Matched six-network comparison | 84.91% | 90.51% | 79.15% |
| 1 | **Fixed model** | **86.20%** | **91.20%** | **80.60%** |
| 5 | Strongest published control per metric | 92.63% | 94.33% | 88.28% |
| 5 | Matched six-network comparison | 92.38% | 94.76% | 88.75% |
| 5 | **Fixed model** | **92.87%** | **95.15%** | **89.39%** |

The fixed model led all three metrics for each split at both shot counts. There were 640 episodes per split at each shot count, using the same 20 classes repeatedly. These numbers are descriptive. CIFAR-FS and FC100 both draw from CIFAR-100 and may share examples. FC100 was particularly challenging, with 69.91% known accuracy and 79.74% detection AUROC at one shot.

## Scope of the evidence

These are custom tasks on fixed embeddings. The 42 comparator settings include related model sizes, decision thresholds and detector swaps. Several published methods were adapted to the independent-query protocol. The comparisons exclude methods that need meaningful class names, a differently trained backbone or joint access to queries in the primary test. This study cannot establish a universal leaderboard ranking.

The primary intervals cluster repeated draws by disjoint class group and hold domains, trained weights and encoders fixed. They are marginal intervals. Repeated pools and test examples are dependent. Treat intervals for greedily constructed similar-class groups cautiously. No class-group intervals are reported for the three DINOv2 splits, each with a single group. [Image sources](vision.md) · [Text sources](text.md) · [Baseline implementations](rivals.md) · [Audit and analysis](reproduce.md)
