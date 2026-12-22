> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Predicting a class before seeing its first example

CPU bundle (`classifier.zip`) · Predictor (`predict_missing.py`) · All comparisons (`summary.csv`) · [Closest methods](literature.md) · [Data, training and replay](reproduce.md)


**Follow-up on accuracy and recall.** The [new graph and pair model](advance/README.md) reached 71.34% accuracy on four additional datasets, compared with 68.66% for the recall-adjusted version of this classifier on the same draws. Missing-class detection rose from 70.22% to 77.94%. Download the newer model (`advance/classifier.zip`)

**A small, repeatable gain in five-way classification.** With five inherited labels and incomplete class coverage, our second classifier reached **46.05%** on three previously unscored datasets. The strongest of 28 planned alternatives reached **45.42%** and the earlier hybrid reached **43.68%**. The closest competitor used the same training examples, episodes and three-model averaging as our method. The paired gain over it was **0.62 percentage points** with a 95% interval of **0.46 to 0.78**.

The gain is reliable on average for this panel. It is small enough to disappear on a particular dataset. The default model is also more conservative about predicting a missing name. If missed unfamiliar examples are costly, see [the operating points](#when-recall-matters).

## What held up on new data

The [second study plan](plan2.md) fixed the method and comparisons before transfer scores were seen. The strongest planned competitor in each of these three datasets was the previous neural architecture retrained on the same diverse source tasks. Its column is labeled **Matched**. Pooled means weight each dataset equally, so the largest dataset does not determine the result.

| Five labels with incomplete coverage | Class groups | Eligible draws | Matched | New | Gain and paired 95% interval in points |
|---|---:|---:|---:|---:|---:|
| ImageNet-Sketch | 193 | 8,885 | 64.61% | **65.61%** | +1.00 [0.85, 1.15] |
| Country211 | 42 | 1,921 | 27.61% | **27.71%** | +0.09 [−0.03, 0.21] |
| Reddit titles | 10 | 454 | 44.04% | **44.83%** | +0.78 [0.32, 1.24] |
| Equal-domain mean | 245 | 11,260 | 45.42% | **46.05%** | +0.62 [0.46, 0.78] |

All 28 pooled paired intervals had positive lower bounds. The new method led all 28 means on each dataset. The stricter requirement of a positive lower bound for every comparison on every dataset failed for **one of 84 comparisons**, the matched model on Country211. That dataset is difficult for all methods with this frozen encoder. Chance is 20%. The independent class groups and the selected domains matter more for inference than the raw number of repeated draws.

[Full transfer results](transfer_effects.csv) · [Errors](transfer_errors.csv) · [Eligibility correction](eligibility.md)

| Comparison on the same three datasets | Accuracy | Gain for the new model in points |
|---|---:|---:|
| Earlier hybrid | 43.68% | +2.37 |
| Strongest adapted detector, recalibrated OSTIM plus matched neural classifier | 44.42% | +1.62 |
| First study's new model trained on CIFAR | 44.58% | +1.47 |
| Matched previous architecture | 45.42% | +0.62 |
| Same diverse training, without residual features | 45.69% | +0.35 |
| Residual model | **46.05%** | — |

The version without residual features was prespecified as a mechanism check. It came closer than any of the 28 competitors. The residual features added **0.35 points** [0.30, 0.41] in the pooled comparison, including +0.48 on sketches and +0.59 on Reddit. They gave up 0.013 points on Country211. These results concern the eight features together. They cannot establish that the projection alone explains the full gain.

**By coverage and label count**, the matched comparison yielded the following. Ten and fifteen labels are secondary tests. The eligible draws differ as more labels are revealed.

| Incomplete condition | Draws | Matched | New | Gain and paired 95% interval in points |
|---|---:|---:|---:|---:|
| Five labels, one class missing | 4,641 | 48.90% | 49.76% | +0.86 [0.66, 1.06] |
| Five labels, several classes missing | 6,619 | 42.98% | 43.44% | +0.46 [0.27, 0.64] |
| Ten labels | 5,356 | 53.51% | 54.27% | +0.76 [0.56, 0.96] |
| Fifteen labels | 1,725 | 57.59% | 58.33% | +0.73 [0.55, 0.92] |

Without conditioning on coverage, all 11,760 five-label draws gave 46.35% versus 45.70%. No favorable restart was allowed. Exact duplicate exclusion removed all queries in eight sketch categories, so seven original groups were ineligible. A guard that previously recognized only one historical dataset stopped the first execution. We corrected it before any transfer scores were saved or inspected. [The record](eligibility.md) gives the affected groups. Screening against 109,319 distinct historical train embeddings found zero exact matches (`overlap.log`) in the eleven additional evaluation datasets. Related categories, near duplicates and backbone pretraining overlap remain possible.

## How consistent was it?

The second model led all 28 planned competitors by mean in **15 of 17 datasets** and had positive lower bounds against all of them in **10 of 17**. Counting the five additional diagnostics as competitors lowers the first count to **14 of 17**, because the simpler version very slightly led in Country211. Across the four rows below there were 21,450 eligible draws. Only the first row is the second study's primary test. The totals across datasets are descriptive.

| Evidence | New | Highest pooled competitor | Gain in points | Datasets leading all 28 by mean |
|---|---:|---:|---:|---:|
| [Three new datasets](transfer_effects.csv) | 46.05% | 45.42% | +0.62 | 3/3 |
| Five datasets that motivated the second design (`repeat_effects.csv`) | 56.55% | 55.73% | +0.83 | 5/5 |
| Six previously studied datasets excluded from training (`historical_summary.csv`) | 63.20% | 62.40% | +0.81 | 5/6 |
| Three small stress tests (`small_effects.csv`) | 58.96% | 58.44% | +0.51 | 2/3 |

Traffic signs fell short by 0.11 points and Fashion-MNIST by 0.37. The intervals for those two differences include zero. The small stress tests use only two groups per dataset and the pooled interval is wide [−0.48, 1.51]. The six historical tests were added after seeing the transfer result. All intervals are conditional on fixed datasets, frozen weights, the chosen partitions and the training seeds. We use a paired ratio estimate and cluster by disjoint five-class group. Each interval is marginal. Requiring every interval to be positive tests the joint claim about all competitors. A count of successes is descriptive and carries no simultaneous confidence guarantee. Gains are computed before rounding.

## When recall matters

The new classifier is better at ranking missing-class examples by novelty, with an AUROC of **0.722 versus 0.717** for the matched architecture. At the default decision threshold it sends fewer familiar examples to a missing name and misses more genuinely unfamiliar examples. Swapping only the missing-name decision into the matched model adds 0.24 points of accuracy. Swapping only its ranking of represented classes adds 0.27. The two effects can interact.

| Three transfer datasets, five labels | Accuracy | Missing-class detection recall | False alarm rate on represented classes |
|---|---:|---:|---:|
| Matched previous architecture | 45.42% | 49.10% | 19.70% |
| New default | 46.05% | 45.79% | **16.66%** |
| New with +0.1 | 46.06% | 49.15% | 18.99% |
| New with +0.3 | 45.89% | 55.99% | 24.24% |
| New with +0.6 | 45.24% | 65.92% | 32.78% |

Detection recall measures identifying an example as belonging to any missing class. Accuracy still requires the correct class ID. The offsets add to every unrepresented logit. We tried +0.1 after inspecting the other two offsets to approximate the matched false alarm rate. It restored similar recall on this panel. Treat this as a candidate for independent validation, especially if missing a novel example is costly. Exploratory design (`diagnostics.md`) · [All results](mechanism.csv)

## Try the frozen model on CPU

Use NumPy and PyTorch from this directory or unpack the CPU bundle (`classifier.zip`). Keep the same frozen encoder for the pool and queries. The tested setting has 60 candidates, IDs 0 through 4 and 5, 10 or 15 uniformly supplied labels. The implementation uses three small networks. Its scores are estimates with no calibration guarantee. The decision function breaks ties uniformly. An ordinary argmax would systematically choose the lowest ID in a tie.

~~~python
import numpy as np
from predict_missing import fit, decide

# E contains 60 embeddings. idx and y contain only the supplied indices and labels.
# Q contains one row per new example.
forecast = fit(E, idx, y)
scores = forecast(Q)
predicted = decide(scores, np.random.default_rng(42))
# Exploratory option for testing recall on a separate validation set.
adjusted = forecast(Q, missing_offset=0.1)
~~~

The supplied CPU replay (`audit.log`) checks the first draw from each of the eight larger datasets against the original GPU scores. The audit (`audit.py`) also verifies that the rerun on the first five datasets reproduces all 22 earlier method and diagnostic outputs. The classifier expects a known vocabulary. It does not infer a new class name from a label description, choose what to label, or estimate how many classes exist.

## The decision we can make

A five-class vocabulary is known in advance. We receive the labels of five random items in a pool of 60 embeddings. Each new example must receive a class ID independently. We give each class equal weight and average the resulting accuracies equally across datasets. The primary condition includes every draw where at least one class has no label. The zero-label classes are allowed predictions for every competitor.

With four names observed, deciding that a query belongs to an unfamiliar class also tells us its name. With three observed and two missing, even perfect detection earns only half credit on the unfamiliar examples if the names are interchangeable. A detector can be useful while still choosing an unfamiliar name too often.

The [earlier result](../frontier/selection/README.md) applies when the unobserved names are exchangeable given all accessible information. If the total probability of novelty is *u*, and *r* names are missing, the model should predict an absent name when *u/r* exceeds the largest individual probability for any represented name. Under equal class weights, the accuracy ceiling for *r* positive is *(6 − r)/5* even for perfect recognition of the known classes and perfect novelty detection. This bound depends on the symmetry assumption. A class description, an external classifier or a known ID-specific prior could break it.

## Ideas we tested

1. **Look at the neighbors of an unfamiliar query.** Does it sit inside an unlabeled cluster, or on the edge of a class we have seen? The first network (`missing_net.py`) passes tentative labels between points in the candidate pool. It leaves out a point's own vote when scoring that point and evaluates two levels of prior support for unrepresented classes. A shared scorer gives each name a score. Permuting class IDs permutes the output and all unobserved names tie.
2. **Train across more kinds of tasks.** The first network learned from 60 classes of CIFAR-100. The second study draws from ten historical image and text domains with 15 classes apiece. Both use 7,200 labeled examples for training, separate from the new downstream tasks. We also change the simulated imbalance and noise. The difference between studies cannot isolate the effect of training diversity.
3. **Measure similarity after removing familiar directions.** Stack the normalized labeled centroids as columns of H. For unit query z and pool point x, compute the residual similarity zᵀ[I − H(HᵀH + 0.20 I)⁻¹Hᵀ]x. The second network (`diverse.py`) uses eight additional features including that residual neighborhood and the amount explained by the labeled directions. The operation needs only a five-by-five solve. The design is motivated by the role of measured directions in [the theory](../multirank/README.md). Its accuracy is an empirical question.

The comparison includes a matched training run of the earlier neural architecture, the old hybrid (`../frontier/selection/hybrid.py`), a directional mixture (`mixture.md`), a distance rule (`novelty.md`), and adaptations of OSLO, OSTIM and nearest-neighbor detectors. Each detector can be paired with a strong neural classifier for the represented classes. Thresholds maximize classification credit on historical tasks. The second study also recalibrates the detectors separately for their matched neural classifiers. The original open-set algorithms can adapt jointly to test queries. Our [adaptations](literature.md) use the candidate pool and classify each query in isolation. We make no claim to reproduce published scores or to cover every open-set method.

## The first study is part of the evidence

The [first plan](plan.md) specified 17 competitors. On [five new domains](fresh_effects.csv) the first model averaged **54.18%** versus the earlier hybrid's 53.51%, a gain of 0.66 points [0.40, 0.93]. It led all 17 means when pooled but only 15 intervals excluded zero in its favor. The difference versus the strongest matched retraining was +0.14 [−0.02, 0.30]. The first model led all competitors by mean on three domains, with clear losses to the OSTIM and neural combination on EMNIST and arXiv. At ten and fifteen labels it trailed the strongest method by 0.56 and 1.65 points respectively.

The first classifier did better on the 16 historical domains (`archive_effects.csv`), averaging 61.12% versus 60.41% for the directional mixture. These were previously explored datasets. The first five new domains then motivated the follow-up, so the second model's performance on them is exploratory. The three subsequent datasets supply the separate test.
