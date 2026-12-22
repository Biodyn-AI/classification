> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Better accuracy and recall when a class has no labels

**Follow-up for larger tasks.** The [variable-class classifier and labeling study](../many/README.md) covers 10 to 50 classes, including tasks with groups of similar classes. This five-class specialist remained the better choice at five classes.

**The new classifier improved both outcomes at the same five-label budget.** Across four new image and text datasets, it reached **71.34%** balanced accuracy. The strongest comparison by accuracy reached **69.08%**. The gain was **2.26 percentage points** with a paired 95% interval of **2.05 to 2.47**. Missing-class detection improved by 5.69 points, correct identification of the missing class improved by 3.91 points, and false alarms fell by 0.34 points against that same comparison.

Download the CPU model (`classifier.zip`) · Run it (`usage.md`) · [Results by dataset](consistency.csv) · [All primary comparisons](confirm_five.csv) · [Reproduce the study](reproduce.md)

## What the numbers mean

There are five possible class IDs, 60 candidate embeddings and five uniformly supplied labels. At least one ID is absent from the labels. Every method can still predict any of the five IDs. Each test example is classified independently. The new classifier uses the same 7,200 historical training examples and frozen encoders as the [previous classifier](../README.md).

Imagine the labeled examples account for three of the five IDs. Detecting that a new example belongs to one of the two remaining classes is useful, but assigning its name is harder. If the two names are interchangeable, even perfect detection gets the name right half the time on those examples. We therefore track both forms of recall.

| Four new datasets, five labels | Balanced accuracy | Detect any missing class | Correct missing ID | False alarm on represented classes |
|---|---:|---:|---:|---:|
| Previous classifier with its original decision | 68.65% | 68.29% | 45.85% | 6.98% |
| Previous classifier with +0.1 for recall | 68.66% | 70.22% | 47.21% | 7.83% |
| Retrained six-model comparison, highest rival accuracy | 69.08% | 72.25% | 48.42% | 7.48% |
| Same six models with +0.1 | 69.05% | 73.88% | 49.58% | 8.28% |
| Retrained three-model comparison on more data with +0.3, highest rival recall | 68.85% | 77.27% | 51.93% | 10.20% |
| **New six-model classifier with +0.1** | **71.34%** | **77.94%** | **52.33%** | **7.14%** |

The strongest rivals for accuracy and recall differ. The new classifier narrowly exceeded the highest pooled detection recall by 0.67 points [0.16, 1.18] and correct-name recall by 0.40 points [0.02, 0.77], with 3.06 points fewer false alarms. Relative to the previous unadjusted default, the new false alarm rate is 0.17 points **higher**. Relative to the previous recall setting, it is 0.68 points lower.

The [plan](plan.md) fixed the primary decision after a development pilot and before scoring the four new datasets. We chose practical targets of at least one point more accuracy, three more points of detection recall and a positive gain in correct-name recall. All three paired lower bounds also had to exceed zero. Both planned comparisons passed.

| Reference with +0.1 | Accuracy gain | Detection gain | Correct-name gain | False alarm change |
|---|---:|---:|---:|---:|
| Previous model | +2.68 [2.44, 2.91] | +7.72 [7.14, 8.31] | +5.11 [4.68, 5.55] | −0.68 [−0.93, −0.44] |
| Six-model retraining | +2.29 [2.08, 2.50] | +4.06 [3.57, 4.54] | +2.75 [2.37, 3.12] | −1.14 [−1.33, −0.95] |

All differences are percentage points computed before rounding. Each bracket is a marginal paired 95% interval. The 8,544 eligible draws come from 185 disjoint five-class groups, with 48 draws per group before conditioning. Queries and candidates recur across draws. The uncertainty calculation clusters by group and weights each dataset equally. It holds training, embeddings and datasets fixed. It does not estimate variability across arbitrary future domains.

## How consistent was it?

| Dataset | Groups | Eligible draws | Best rival accuracy | New accuracy | Gain | Detection gain vs previous +0.1 |
|---|---:|---:|---:|---:|---:|---:|
| DBpedia descriptions | 43 | 1,989 | 82.37% | **83.63%** | +1.26 | +4.34 |
| LEDGAR contract provisions | 19 | 882 | 61.17% | **64.73%** | +3.56 | +11.59 |
| TU-Berlin drawings | 50 | 2,307 | 63.68% | **66.43%** | +2.76 | +10.92 |
| Places365 scenes | 73 | 3,366 | 69.23% | **70.56%** | +1.33 | +4.05 |

The table picks the highest rival accuracy separately for each dataset with hindsight. All 63 paired accuracy lower bounds were positive within each new dataset. Some rivals achieved higher recall on individual datasets. For example, a nearest-neighbor detector flagged 84.42% of missing-class examples on Places365 versus our 77.59%. Class accuracy remains the primary task.

The [full comparison](confirm_report.csv) includes the previous classifier and all 33 other entries in its benchmark, five additional decision settings for the previous classifier, and 24 matched retrainings or decision variants. Several share models or differ only by a threshold. They include [adaptations of published detectors](../literature.md) under a common independent-query protocol. The new graph, pair and combined variants are reported separately as ablations. The 63 comparisons do not represent 63 independent algorithms or a universal ranking of open-set methods.

[The broader replay](consistency.csv) covers **29,994 eligible draws across 21 datasets**. The new classifier led all 63 comparisons by mean accuracy on 21 datasets. All 63 lower bounds were positive on 15. The gain over the highest rival on Country211 was only 0.013 points. Both forms of recall improved over the previous +0.1 classifier on 20 of 21 datasets. Detection on ImageNet-R dropped 0.80 points. False alarms rose by over two points on MASSIVE, Stanford Cars, Reddit and KMNIST. The 17 earlier datasets include development data and are exploratory.

The same three datasets from the previous primary test offer a direct comparison. The previous +0.1 model averaged 46.06% accuracy and 49.15% detection. On those exact draws the new model reached **48.47% accuracy and 54.59% detection**, with false alarms dropping from 18.99% to 18.78%. The 71.34% figure above is for a different panel.

## What changed

1. **Use realistic training pools.** The previous generator could erase a class from the entire candidate pool. With random labels, a class absent from the labeled prefix often has many unlabeled examples in the pool. The revised training sampler (`train_graph.py`) keeps some imbalance but sharply reduces extreme skews. We retrained the previous architecture with this sampler and the same random batches. Changes to augmentation accompany the new sampler.
2. **Learn how evidence travels between neighbors.** The graph model (`challenger.md`) learns which candidate points can explain each other. It uses both original similarity and similarity remaining after removing directions supported by represented classes. Three rounds of updates keep paid labels fixed while refining the evidence for other points.
3. **Learn which examples belong together before assigning names.** The [pair model](pairs.py) compares how two examples relate to the other candidates. During historical training it receives an additional objective for predicting whether two examples have the same class. This supplies a learning signal even when a class has no labeled representative in the episode. At prediction time it sees no unpaid labels.
4. **Combine their scores.** At +0.1, the graph model alone achieved 70.90%, the pair model 70.97%, and their combination 71.34%. Each component averages three seeds. The matched six-model retraining uses the original architecture on the same training examples. The new six networks together have 96,435 learned parameters, excluding the frozen encoder. The ensemble trained with 32,304 historical rows instead of 7,200 reached 71.28% and detected 77.21%. More historical labels did not help on this panel.

### How much could changing the threshold alone accomplish?

As a diagnostic we let each comparison choose the accuracy-maximizing threshold using the actual test answers separately by dataset and number of absent names. The previous classifier reached 68.74%, and the matched six-model retraining reached 69.11%. Even with that advantage, neither reached the fixed model's 71.34%. At a matched false alarm rate, those two detected 68.43% and 71.26% of unfamiliar examples respectively, against 77.94% for the new model. The AUROCs were 0.899, 0.907 and 0.924. These [diagnostics](operating_summary.csv) use test labels to measure attainable tradeoffs. The deployed predictor has one fixed setting.

The new classifier without the +0.1 offset had marginally higher accuracy (71.35%), lower detection recall (76.34%) and fewer false alarms (6.41%). The offset gives up 0.017 points of accuracy for 1.60 points of recall. The tested default keeps the offset because the objective includes recall.

## Limits and checks

* With one missing ID, accuracy was 81.13% versus the strongest rival's 78.31%. With several missing, it was 64.76% versus 62.87%. The score respects the [symmetry limit](../README.md#the-decision-we-can-make). Names cannot be reassigned to maximize performance after seeing query labels.
* At 10 and 15 labels, conditioning on incomplete coverage gave 83.43% and 86.66% versus 81.10% and 84.58% for the highest respective rivals. Eligible tasks differ at each budget. All 8,880 five-label draws including complete coverage gave 71.79% versus 69.55%.
* No example in the 7,200-row training bank matched any new evaluation embedding exactly. The larger bank contained one exact match to a DBpedia candidate, never a query. It appeared in five pools. [Removing its entire class group](sensitivity.csv) gave 71.33% versus 69.06% for the strongest pooled comparison. Near duplicates and pretraining overlap remain possible.
* These are custom fixed-ID tasks on frozen ViT and BERT embeddings. The [data notes](data.md) explain the splits, reuse of validation data and duplicate checks. The findings do not establish the same gains under semantic names, actively chosen labels, other class counts or joint adaptation on test queries.
