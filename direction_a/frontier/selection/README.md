> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Predicting a class before its first label

**The clearest use case is a small label set inherited from another process.** Assume five known class names, a frozen encoder, 60 candidate embeddings and five uniformly sampled labels. A name missing from the labels could still be the right answer on a future input. This is especially useful when four names have appeared. The fifth is then the only possible name for any new class.

Hybrid classifier (`hybrid.py`) · Lightweight classifier (`sparse/portable.py`) · [Frozen three-domain study](inherited_effects.csv) · [Sixteen-domain follow-up](hybrid_effects.csv) · [Ablations](extension_effects.csv) · [How to reproduce](reproduce.md)

## Try it

Run from this directory. The hybrid needs NumPy, SciPy and PyTorch. The lightweight version uses only NumPy, SciPy and the eleven fitted coefficients (`sparse/reject.json`). Both run on CPU. Keep the same encoder throughout. Use integer class IDs from 0 to 4, pay for every label and provide only purchased indices and their answers.

~~~python
import numpy as np
from hybrid import classify
from predict import decisions
from sparse.portable import predict as lightweight

# E has 60 candidate embeddings. Q contains independent query embeddings.
# idx and y contain only the indices and labels supplied by the initial sample.
distribution = classify(E, idx, y, Q)
predicted_labels = decisions(distribution, np.random.default_rng(42))
alternative = lightweight(E, idx, y, Q)
~~~

The return value gives probabilities for breaking ties between winning labels. It does **not** give calibrated probabilities of correctness. A plain argmax always favors the lowest index in a tie. Use the sampling function, especially when several names are absent. When label names themselves have meaning or the task allows abstention, a user may prefer a different rule.

## Why the number of missing classes matters

The [earlier theory](../../multirank/README.md) distinguishes establishing another direction from improving the estimate of an existing one. For a matrix of purchased one-hot labels the rank is exactly the number of represented classes. This gives a simpler, exact result about classification under a separate symmetry assumption.

Condition on all admissible information, including the query, observed labels, unlabeled embeddings and sampling policy. Suppose the joint law is invariant to permuting the unrepresented names. For balanced accuracy take the distribution in which the test class is uniform before drawing the query. Write *r* for the number of missing names, *u* for the posterior probability of belonging to any missing class, and *v* for the largest posterior probability among observed names.

For *r* positive, permuting any two missing names leaves the observations unchanged and exchanges their posterior probabilities. Each must therefore have probability *u/r*. The best possible gain in conditional accuracy over being forced to predict a represented class is exactly

    max(0, u/r − v).

This gain vanishes when all classes are represented. It can be large if only one name remains. If the estimated values of both competing scores have absolute error at most ε, the regret of choosing the wrong branch is at most 2ε, by adding the two errors across the estimated tie. This bound concerns the branch choice for a fixed represented-class expert. Its own mistakes can add further regret. Exchangeability can fail with informative class names, unequal known priors, prior labeled examples or asymmetric sampling. The theorem concerns exact probabilities. Estimated probabilities need empirical checks.

The hybrid (`hybrid.py`) keeps the neural classifier's best represented label. An independent logistic model estimates the odds of a missing label versus that represented prediction being correct. Its training excludes errors on other represented names, since neither branch would be correct there. The rule switches when log odds exceed log *r*. Features include prototype similarity, the nearest support, the top-two gap, their scale within the pool, counts and a bias. The [training code](sparse/incomplete.py) used only the same earlier CIFAR-100 source classes. The portable variant (`sparse/portable.py`) uses the identical switch with three soft k-means updates for represented names. Transferring the switch to another expert is a heuristic. The hybrid reuses the portable decision and replaces its represented winner with the neural one.

## What held up, in order

### 1. Choosing training labels

[Plan](protocol.md) · [Fixed budgets](comparisons.csv) · Shared budgets (`shared.csv`) · Acquisition network (`selector.py`) · Baseline audit (`../baselines.md`)

We trained two graph networks on identical states from 7,200 previously labeled CIFAR images. On each historical task we calculated the exact accuracy change of adding each candidate, scoring different source images. The first network estimates the probability of discovering a new class and the gain in each case separately. The second learns the overall gain directly. Both use local similarities, coverage and class evidence. Three seeds were averaged per network. The selection step sees only features in the candidate pool and answers it buys. We held the predictive classifier fixed for the primary test.

**The primary selector failed to beat the strongest methods.** At ten labels on MASSIVE English, aircraft, Caltech101 and Oxford pets, it scored 78.14%. The earlier reduced selector scored 78.38%, weighted coverage 78.30%, MaxHerding 77.81% and uniform sampling 67.66%. The gain over the direct neural control was 0.272 points, 95% interval −0.004 to +0.548. The additional mechanism is unproven. Sharing a quota across tasks by estimated gain also missed the target, with 78.04% versus 78.14% under equal division. Five previously evaluated domains were analyzed separately.

A secondary finding was that learning how to classify a new example (`readout.py`) with the same labels improved accuracy on 25 of the 27 combinations of nine datasets and three costs. The five-label aircraft result fell by 1.30 points. All nine datasets used a five-class problem with a uniformly drawn pool and separate test features.

### 2. Improving prediction with the same purchased labels

[Plan](followup.md) · [Comparisons](readout_effects.csv) · Implementation (`replication.py`)

On four new domains, CUB birds, Food101, Omniglot and 20 Newsgroups, the frozen network with ten weighted-coverage purchases scored 79.55%, compared with 78.25% for normalized prototypes. It lost to soft k-means at 80.02%. At five actively chosen labels, allowing predictions of unobserved classes improved accuracy by 0.15 points [−0.14, +0.43] over masking those classes. **Both criteria failed.**

A secondary comparison with five randomly supplied labels gave a much larger 4.93-point benefit over masking [4.48, 5.38]. That led to a new test with a different practical question.

### 3. Starting with labels supplied by somebody else

[Plan](sparse/inherited.md) · [Three-domain results](inherited_effects.csv) · [Frozen scores](sparse/inherited.npz)

We froze the new comparison before scoring Stanford Cars, RESISC45 aerial scenes and sentences from FewRel. At five inherited labels, 96.66% of pools lacked at least one class. The neural classifier scored **57.06%**, beating all eleven conventional baselines and its own restricted version at **52.80%**. The gain over masking was 4.26 points [3.63, 4.89]. The strongest pooled conventional method reached 52.45%.

The stricter criterion failed. Our logistic challenger with the neural expert achieved **57.62%**, ahead of the neural classifier alone by 0.56 points [0.27, 0.85]. It was a specified challenger, and the choice to recommend it followed this comparison. With five labels selected actively instead, the neural classifier reached 69.11% and the portable variant reached 70.31%. Buying good labels was worth more than improving predictions on a random set.

### 4. Exploratory extension to all sixteen domains

[Hybrid comparisons](hybrid_effects.csv) · [Portable comparisons](extension_effects.csv) · Archived decisions and scores (`sparse/extension.npz`) · Paired analysis (`extension_analysis.py`)

This analysis reuses the datasets above. It covers 395 disjoint class groups within datasets and 10,728 pool draws. The last three datasets' repeated scores match the separate study. Each row averages domains equally. The best conventional column allows hindsight selection among eleven methods separately in each domain, with identical labels. The threshold method estimates one maximum-similarity cutoff per missing-class count on CIFAR and otherwise uses soft clustering.

| Labels supplied | Hybrid | Neural alone | Portable | Simple threshold | Best conventional | Hybrid wins vs best conventional |
|---|---:|---:|---:|---:|---:|---:|
| 5 random | 59.76% | 59.40% | 58.21% | 58.01% | 53.20% | 16/16 |
| 10 random | 73.18% | 72.61% | 72.71% | 72.42% | 70.36% | 15/16 |
| 15 random | 78.14% | 77.85% | 77.60% | 77.39% | 77.35% | 13/16 |
| 5 active | 72.11% | 72.17% | 72.67% | 72.61% | 72.65% | 5/16 |
| 10 active | 79.46% | 79.52% | 78.71% | 78.75% | 79.88% | 2/16 |
| 15 active | 82.13% | 82.18% | 80.67% | 80.68% | 82.54% | 6/16 |

With five inherited labels the hybrid beat the simple threshold by **1.75 points** [1.58, 1.92]. The mean was higher in all 16 domains, with positive marginal lower limits in 15. The gain over the original neural model was only 0.36 points [0.20, 0.51], with nine domain wins. Ridge with zero logits for unseen names reached 54.92% and won in one domain. These comparisons caution against a universal performance claim.

Applying the learned switch to the exact same soft-clustering classifier improved its mean in **48 of 48** inherited comparisons, with positive marginal lower limits in 43. The simple threshold also improved the mean in all 48. Most of the gain comes from allowing a missing class to win. Compared directly, the portable rule beat the simpler threshold in 34 of 48 cells. These cells reuse data across budgets. The 48 comparisons are correlated.

At ten actively purchased labels the portable change averaged +0.055 points [−0.072, +0.182]. For active collection we would compare weighted coverage and k-means with soft clustering on local validation data.

## Scope of the evidence

All tests use offline five-class tasks, fixed encoders and a pool of 60. The reported accuracy is the mean of per-class accuracies on separate examples. For exact ties we integrate over a uniform decision. Average draws within each class group and groups within a domain. A paired Welch interval treats group means as units and domains as fixed. Inference is conditional on the grouping, source training, embeddings and evaluation archive. Comparisons are marginal and exploratory unless explicitly specified in the corresponding protocol. There is no independent registration timestamp or multiplicity adjustment. The best conventional reference is a descriptive maximum with no fixed-method interval.

The eleven conventional implementations are normalized class means, ridge, soft k-means at inverse temperatures 5, 10 and 20 with one or three updates, and graph diffusion at the same three temperatures. The earlier prototypes are related to [SimpleShot](https://arxiv.org/abs/1911.04623). Refining prototypes using an unlabeled pool has a direct precedent in [Ren et al.](https://arxiv.org/abs/1803.00676). All use a common frozen encoder and never pool test features. These are matched implementations. We did not reproduce complete published training systems. The neural and logistic models have historical supervision. Pooled gains do not establish priority, live performance or savings against the best available policy on an arbitrary new dataset.
