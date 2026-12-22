# How label coverage became the central question

This record accompanies Section 4 of Online Resource 1. It traces the sequence of questions in the [research archive](../README.md) up to the five-class specialist. The later many-class evaluation has its own analysis in the paper. A common question connects the studies. Given a fixed number of observations, what can change the decision on the next example?

**How to read the record.** A locally fixed plan states which comparison the investigators chose before scoring a panel. It supplies no independent registration timestamp. A panel called new below was new at that step. Several later experiments use the same datasets, classes or encoders. Results on them cannot be counted again as independent replications. All purchases outside the Gaussian experiments are offline replays with assumed costs. Numbers here come from the linked archive, including unfavorable comparisons. None are pooled across tasks. Accuracy differences are in percentage points, computed before rounding. Intervals are paired 95% intervals unless specified. The acquisition-by-masking interaction below was computed for this paper after the individual comparisons were known.

## 1. Why the unit counted matters

The following calculations concern specified priors, losses and observation models. They motivate controls for the classification paper. They give no numerical label guarantee for a neural network.

- **Scalar gate.** With independent bounded latent variables, a shared scale multiplies two observed coordinates and an intervention coordinate. At the zero truth with Gaussian noise of variance 1/2, M intervention samples and N replicates per observed coordinate, M = ⌊N^α⌋ for 0 < α < 1, the typical squared error scales as 1/√(NM) for a posterior draw and 1/N for its mean. Averaging over datasets changes both orders. Their ratio approaches log(N/M) in relative terms because rare intervention scores matter. See [model and fixed-score limit](../seed/README.md) and [Gaussian tail integration](../seed/annealed.md).
- **Missing entry.** A rank-two model with six observed entries and two missing entries separates a direct probe from an orthogonal one by a factor of order 1 + log M in draw error. A rectangular version imposes a genuine rank constraint. In the zero-truth 3 × 5 model, measure an extra anchor K times while the first two anchors have precision N. Write B = max(K,M), A = min(K,M) and H = 1 + log(N/B). The direct and orthogonal draw errors have orders 1/(H√(MB)) and (1 + log A)/(H√(MK)), respectively, for 1 ≤ M,K ≤ N. A spanning pair at fixed positive proportions attains the direct order. See [coupled model](../theory_coupled.md), [rectangular factor prior](../rectangular.md) and [unequal counts](../multirate/theory.md).
- **Does spanning suffice in practice?** In a rotating example at a zero target, one oblique probe gives inverse-logarithmic draw error, while a spanning pair gives inverse-count error. Across 64 simulated datasets at N = 4,096 and 192 new measurements, a fixed spanning policy and output Fisher log determinant tied at 0.04277. A rule using target susceptibility obtained 0.03447. The order result alone gives no finite-budget ranking. In a separate projected SGD study of 32 paired blocks, changing just the unobserved target from zero to one left all orthogonal-only predictions unchanged. At truth one, final direct-probe MSE ranged from 0.0122 to 0.0671 across configurations against 0.9354 to 0.9942 for orthogonal acquisition. Several fits had sizable training residuals. See [rotating experiment](../rotation/README.md), [policy estimates](../rotation/policies.csv), [optimizer design](../optimizer/README.md) and [optimizer contrasts](../optimizer/summary.csv).

### A reversal at a nonzero prediction

For the common 3 × 5 example take upper truth (1, 0, 0, 1, 1) and lower slopes (0.2, −0.15). All five upper entries and three complete anchor columns are measured with precision N. Each new unit contrast compares the first lower row with 0.2 times the upper row in column 4 or 5. At a specified rank-one factorization the two contrast gradients coincide and are nonzero. The raw target is the first lower entry of column 4. With G = 1 + log(N/M), repeated measurement of the column 4 contrast gives posterior draw error of order 1/(MG), versus 1/(√M G) for column 5. The final row pair of the [conditional quadrature](../nonzero_rank_check/contrast.csv) gives a ratio of about 14,131 at M = 2³⁰ and N = 2⁶⁰. See [nonzero truth and Fisher calculation](../nonzero_rank.md).

At M = ⌊N^α⌋, the repeated-data squared errors of the posterior means both have order 1/(MG). The limiting column-5/column-4 ratio lies between 1/4 and 1/4 + (log(7/3)/(2π))² ≈ 0.2682. This advantage can disappear if the target changes while column 5 stays fixed. The [conditional integration](../mean_budget/matched_check/averages.csv) at one fixed set of anchor scores gives 0.24855 at the largest count. That finite conditional calculation cannot verify the unconditional limit by itself. A further pair of normalized mixtures both include the target, (1,−2)/√5 and (−2,1)/√5. The leading signed experimental response cancels for the first. Its conditional risk relative to the second fell to 0.00336 at log₂N = 96. See the [matched proof](../mean_budget/matched.md), [mixtures](../generalization/contrasts.md) and [numerical limitations](../generalization/contrast_check/README.md).

### Three different intervention budgets

For direct readings of the raw target, the same prior and a nonzero rank-one truth, fix squared tolerance N^(−β), 0 < β < 1. Let z be the standard normal quantile at 1 − δ/2. For deterministic counts, the minimum for success probability 1 − δ is asymptotic to

$$
\frac{2\pi(1-\delta)^2 e^{z^2}}{(1-\beta)^2}\,\frac{N^\beta}{(\log N)^2}.
$$

The minimum for expected squared error at most the same tolerance is asymptotic to

$$
\frac{2}{1-\beta}\,\frac{N^\beta}{\log N}.
$$

The observational mean alone cannot meet this polynomial tolerance with fixed positive probability in this example. The predictor, prior and deterministic-count restriction matter. An estimator told the true rank can extrapolate directly, and an adaptive stopping rule can exploit a pointwise target. See [summary](../mean_budget/README.md), [zero-count proof](../mean_budget/no_probe.md), [risk integration and inversion](../mean_budget/full_average.md) and [stopping caveat](../mean_budget/critical.md).

If the raw truth instead changes by a fixed Δ ≠ 0, retaining a nonzero target, the anchors carry no evidence of the change. For fixed absolute tolerance strictly between zero and |Δ|, the leading count is 2ℓ/Δ². Here ℓ is the negative log mass the observational posterior leaves near the changed value. Three complete anchors give ℓ = log log N + O(1), while adding a complete all-zero fourth anchor gives ℓ = (log N)/2 + O(1). The extra anchor makes the change harder to learn. See [fixed departures](../mean_budget/departures.md).

## 2. Generalizations and boundaries

The [intervention design overview](../generalization/README.md) separates how strongly the observations favor an explanation from how quickly a new experiment supplies counterevidence.

1. With [one extra direction at any fixed true rank](../generalization/higher_rank.md), the log cost depends on anchor geometry including [weak signals and unequal precisions](../generalization/weak_anchors.md). A [finite Gaussian sensor menu](../generalization/design/theorem.md) can learn the unknown change direction with a small spanning pilot and then use the estimated best evidence per unit cost. Identification by the pilot matters if the most discriminating sensor leaves other directions invisible.
2. In [direct regular non-Gaussian experiments](../generalization/outcomes.md), with log likelihood ratio mean D > 0 and variance V > 0 per reading at the changed truth, the confidence correction to ℓ/D is the standard normal quantile at 1 − δ times √(Vℓ/D³). In a [binary two-sensor construction](../generalization/volatility.md) both choices have equal expected evidence. At the leading count, fixed schedules succeed with limiting probability 0.500, one data-dependent choice gives 0.623 and repeated adaptation attains 0.848. The variance of accumulated evidence affects a deadline.
3. For [two extra directions](../two_extra/README.md), full recovery must defeat the best one-direction approximation. With a diagonal change (2,1), unit noise, log N = 4,096 and a Frobenius tolerance of 0.45, the conditional simulation gave 201/384 successes near the second threshold at 11,469 panels and 0/384 at the 3,113 suggested by comparing truth with zero. See [derivation](../two_extra/theorem.md), [numerical series](../two_extra/block_check/recovery.csv), [equal strengths](../two_extra/ties.md) and [tie series](../two_extra/block_check/tied_recovery.csv).

### A common formula for several directions

Use the [fixed-dimensional anchor theorem](../multirank/theorem.md) with p lower rows, r spare directions and k complete columns. Let X stack their bounded upper profiles as columns, n_j denote their lower precisions and c_l be the nonnegative parts of minus half the log eigenvalues of diag(1/n_j) + XᵀX, ordered from largest c_l to smallest and padded with zeros. Write a_i = p + r + 1 − 2i. Up to bounded additive terms the incremental log costs are

$$
\ell_i = \sum_{l>a_i} c_l + \log(1+c_{a_i}-c_{a_i+1}).
$$

With a well-conditioned spanning set at precision at least n₀ → ∞, ℓ₁ → ∞, ℓ_t = O(log n₀) and the stated factor prior, let s₁ ≥ ⋯ ≥ s_t > 0 be the singular values of a fixed change to the missing block. Each new panel reads the full block with independent Gaussian variance σ². For tolerance h strictly between the residual norms after keeping j and j−1 components, set d_j = s_j²/(2σ²). The deterministic count is

$$
m = \big[\ell_j + \sqrt{2\ell_j}\, F^{-1}_{g,b}(1-\delta)+o(\sqrt{\ell_j})\big]/d_j.
$$

Here j is position b in a tie of size g. For a standard iid Gaussian g × g matrix G, F at x is the probability that the bth largest eigenvalue of (G + Gᵀ)/2 exceeds −x. Full recovery at the leading center has limiting success 0.5000, 0.1464 or 0.0249 for one, two or three tied final components. A [three-way check](../multirank/three_check/README.md) and [paired feedback study](../multirank/three_check/feedback.md) used simulated sufficient statistics. With a 3 × 3 identity change, centered anchors, log N = 8,192 and 31,130 whole panels, rotating precision raised successes from 17 to 239 out of 512, with trace three per column and a 0.1 eigenvalue floor. The paired Monte Carlo standard error of the gain was 2.19 points. See [policy outcomes](../multirank/three_check/feedback.csv).

The [general rank overview](../multirank/README.md) also distinguishes [correlated or non-Gaussian panels](../multirank/correlated.md), [shrinking tolerances](../multirank/accuracy.md), [near ties](../multirank/crossover/README.md) and [earlier stopping under loose tolerance](../multirank/crossover/stopping.md). Shrinking error can require extra measurements to estimate the identified matrix, controlled in the stated regular case by t(p + K − t) coordinates for K missing columns. [Adaptive full panels](../multirank/feedback/theorem.md), [positive-definite sensor menus](../multirank/feedback/menu.md) and [single-row projections](../multirank/feedback/projections.md) have different admissible actions. A class label is none of these Gaussian experiments.

**Scope of originality.** The [initial literature review](../literature.md), [posterior-mean comparison](../mean_budget/literature.md) and [multiple-direction comparison](../multirank/literature.md) identify precedents for explicit sparse-prior thresholds, homogeneous learning exponents, eigenvalue perturbation and adaptive design. The narrower question was how the anchor-induced continuous posterior sets a confidence budget. This history makes no priority claim for a threshold, a learning exponent or an acquisition principle in isolation.

## 3. Where transfer failed, and where task allocation helped

These studies used real measurements or labels in replay. Different queue definitions, priors, cost units and performance criteria preclude a single average. [Transfer overview](../transfer/README.md).

| Setting and endpoint | Observed result and decision | Evidence |
| --- | --- | --- |
| Archived K562 responses, 42 withheld combinations, 16 observations | With the interaction predictor, target selection scored 0.01891 MSE versus 0.02101 for predictive variance. The paired difference −0.00210 [−0.00579, 0.00103] included zero. The additive prediction without extra observations scored 0.01371. A subsequent two-score analysis on the same panel gave 0.7492 versus 0.7213 for Fisher selection. Neither transfer criterion passed. | [Initial report](../archive/README.md), [scores](../archive/scores.csv), [second analysis](../archive_rank/README.md), [scores](../archive_rank/scores.csv) |
| Air quality, two sensor readings per hour, 3,082 chronological holdout hours in 21 weeks | A mixture policy chose the same two channels every time. Equally weighted weekly CO MSE was 0.40079 versus 0.34826 for a calibration-selected pair, a 15.1% increase. Only four weeks improved. | [Design and intervals](../generalization/field/README.md), [scores](../generalization/field/summary.csv) |
| FEMNIST handwriting, continuous style target, eight samples per held-out writer | Among 1,299 writers, feedback recovered 474 within tolerance, the calibration-selected fixed split 462 and equal allocation 488. The primary gain versus the selected split was 0.92 points [−1.00, 2.85]. An exploratory audit versus equal allocation found a selection-score gain of 0.188 on acquired samples and −0.0045 on separate samples. | [Design](../transfer/posterior/README.md), [outcomes](../transfer/posterior/results.csv), [audit](../transfer/posterior/audit.csv) |
| WISDM motion, 27 participants, 12 windows, prediction of a later phone gyroscope profile | Recovery declined from 39.55% with balanced acquisition to 35.80% with feedback. The participant bootstrap gave −3.76 points [−7.00, −0.46]. The acquisition criterion itself improved. | [Design](../transfer/field/README.md), [outcomes](../transfer/field/scores.csv), [criterion](../transfer/field/evidence.csv) |
| Exploratory count calibration on new cohorts drawn from the existing FEMNIST archive | Imposing a factor posterior and asking for 80% recovery produced 36.1%, 59.0% and 70.0% at the three main counts. In a separate diagnostic at imposed log N = 128, raising the recommendation from 173 to 178 panels to account for a narrow strength gap increased recovery from 67.38% to 76.27% in 1,024 simulations. The unshrunk average already reached 100% in those trials at 173. | [Main evaluation](../transfer/budget/README.md), [separate diagnostic](../transfer/budget/gap.csv) |
| CIFAR-100, ten pairs of coarse groups, rank-four vision transformer adapter, 128 fine labels | The average lower accuracy within a pair was 70.14% with equal allocation, 71.69% with feedback and 71.75% when the counts came from a different run on disjoint streams of the same tasks. The primary gain was 1.55 points [0.15, 2.95]. Mean accuracy over both tasks changed by −0.05. This supports adapting to persistent task difficulty. Run-specific feedback remains unproven. | [Vision protocol](../transfer/vision/README.md), [task means](../transfer/vision/tasks.csv), [contrasts](../transfer/vision/contrasts.csv) |
| CLINC150, five domain pairs, shared BERT adapter and 256 intent labels | Weaker-domain accuracy changed from 79.28% to 79.51%, a gain of 0.23 points [−0.35, 0.81]. The average across both tasks fell by 0.28. The corroboration criterion failed. Domain identity was available before buying the finer label in both neural studies. | [Language protocol](../transfer/language/README.md), [task means](../transfer/language/tasks.csv), [contrasts](../transfer/language/contrasts.csv) |

These checks motivated evaluation on independent queries. They also show why reporting a comparison with uniform allocation alone would overstate the role of feedback.

## 4. Three decisions that can be confused

### Which cases deserve more answers?

The [review study](../practical/votes/README.md) scored agreement with benchmark labels. A review revealed one archived human response and, where available, confidence. Each batch had 20 images. Calibration was specific to the dataset. At 20 reviews, adaptive allocation reached 82.32% versus 79.22% for one per image on ImageNet-16H, a gain of 3.10 points [2.42, 3.77]. Swapping counts across runs gave 80.43%, but a simple Bayesian policy reached 82.22%. CIFAR-10H improved from 98.10% to 98.99%. See [ImageNet-16H contrasts](../practical/votes/contrasts_imagenet.csv) and [CIFAR-10H contrasts](../practical/votes/contrasts_cifar.csv).

A [follow-up](../frontier/review/README.md) modeled systematic class bias and looked ahead to a possible second answer. At the same budget, accuracy on ImageNet-16H rose to 82.79%, yet the matched one-step rule using the revised worker model reached 82.84%. On CIFAR-10H the follow-up fell to 98.92%. Modeling the responses accounted for much of the apparent gain. See [matched contrasts](../frontier/review/contrasts.csv).

### Which ratings should a user provide, and how many?

In [MovieLens 10M](../practical/ratings/README.md), a user had to bring a known ordered list of 32 films they could rate. On 5,928 later users, selected eight-rating MSE was 0.756745 against 0.778526 for eight random ratings and 0.760148 for twelve random ratings. The latter advantage was 0.003403 [0.000860, 0.005968] in user-averaged squared error. Random sixteen did better at 0.747553. Adapting the order after each answer gave no clear extra benefit. See [cost curve](../practical/ratings/later_cost.csv).

A [shared quota follow-up](../frontier/ratings/README.md) allowed between 4 and 12 questions per person in batches of 32. Relative to the same within-user order and a fixed count of eight, feedback at an average of eight reduced MSE from 0.825627 to 0.822272 in [20M](../frontier/ratings/twenty.csv) and from 0.808999 to 0.806231 in [32M](../frontier/ratings/thirtytwo.csv). This is a small gain from changing how many questions each person receives. It does not show that changing the question order was useful.

### Which examples should receive a first label?

In [active selection](../practical/active/README.md), a tree-based model trained on 7,200 historical CIFAR-100 labels with 2,400 more for development estimated gains on other examples. Each evaluation group had five possible class IDs, 60 candidate embeddings and ten purchases.

- The [primary protocol](../practical/active/protocol.json) used Flowers102, DTD and CLINC150. On 59 disjoint groups the selected set achieved 87.58% macro accuracy compared with 87.09% for MaxHerding and 75.08% for random labels. The 0.49-point paired gain over MaxHerding [0.15, 0.83] concentrated in skewed pools (+1.04 versus −0.07 in balanced pools). Removing the covariance features gave 87.59%. On a vision transformer adapter subset the comparison was 80.79% versus 79.69%. See [frozen-feature tasks](../practical/active/tasks.csv), [contrasts](../practical/active/contrasts.csv) and [adapter tasks](../practical/active/adapter.csv).
- On Banking77 and GTSRB the follow-up gain was 0.70 points [−0.47, 1.88]. Ten selected labels reached 65.34%, between fifteen random labels at 63.59% and twenty at 67.12%. Both primary replication criteria failed. See [follow-up tasks](../practical/active/natural_tasks.csv) and [contrasts](../practical/active/natural_contrasts.csv).
- On MASSIVE English, FGVC Aircraft, Caltech101 and Oxford pets a neural selector scored 78.14% versus 78.38% for the reduced tree selector, 78.30% for weighted coverage and 67.66% for random. The learned classifier improved on its prototype in 25 of 27 comparisons across nine domains and three budgets. That secondary observation motivated testing prediction under identical supplied labels. See the [selection plan](../frontier/selection/protocol.md), [contrasts](../frontier/selection/comparisons.csv) and [interpretation](../frontier/selection/README.md).

## 5. The same readout mattered much more after random sampling

In both studies the network had been trained on 60 CIFAR-100 classes and frozen. Frozen encoders supply embeddings for a random pool of 60 examples and independent future queries from five possible IDs. The network gets the pool and selected labels. Scores give equal class weight and fractional credit when several IDs tie. For each policy the masking comparison holds the selected labels and all network logits fixed. Masking prevents an absent ID from winning. A complete prefix contributes exactly zero to the gain. No conditional filtering is used here.

The first [readout plan](../frontier/selection/followup.md) used CUB-200-2011, Food101, Omniglot and 20 Newsgroups. Five-class groups had 32 draws each, except Omniglot with eight. At ten weighted-coverage labels the network reached 79.55%, better than normalized prototypes at 78.25% and behind soft k-means at 80.02%. The five-label masking benefit under active selection was inconclusive. The 4.93-point benefit under random sampling was a secondary observation. [Paired readout effects](../frontier/selection/readout_effects.csv).

The [subsequent three-domain plan](../frontier/selection/sparse/inherited.md) used 48 draws per group on Stanford Cars, RESISC45 and FewRel without entity markers. The latter is a sentence-only task. Under five random labels, 96.66% of draws omitted an ID. The full network reached 57.06% versus 52.80% with missing names masked and 52.45% for the strongest pooled conventional method. A planned logistic gate with the neural expert reached 57.62%, so the stricter criterion failed. The same network reached 69.11% with active labels. The sampling decision and the value of the gate are separate comparisons. [Inherited-label effects](../frontier/selection/inherited_effects.csv).

### Added paired interaction

Let G be the gain from allowing absent IDs over masking them within a draw and policy. We estimated the average of G(uniform) − G(weighted coverage) on matched pools, with equal domain weights. Each disjoint group is the sampling unit within a fixed domain. Averaging over draws first avoids treating repeated queries as independent. The independent-group variance contributions are combined with a Welch approximation. Intervals describe these domains and fitted models, with no adjustment for examining multiple outcomes. Four groups for 20 Newsgroups provide little information about its between-group variance.

| Domain | Groups | Gain with five random labels | Gain with five active labels | Paired interaction |
| --- | ---: | ---: | ---: | ---: |
| CUB-200-2011 | 40 | 7.35 | 0.06 | 7.30 |
| Food101 | 20 | 4.57 | 0.27 | 4.30 |
| Omniglot | 131 | 6.11 | 0.10 | 6.01 |
| 20 Newsgroups | 4 | 1.69 | 0.16 | 1.53 |
| **First panel, 3,096 draws** | **195** | **4.93 [4.48, 5.38]** | **0.15 [−0.14, 0.43]** | **4.78 [4.31, 5.26]** |
| Stanford Cars | 39 | 2.98 | 0.04 | 2.93 |
| RESISC45 | 9 | 4.62 | 0.14 | 4.48 |
| FewRel | 12 | 5.17 | 1.73 | 3.44 |
| **Second panel, 2,880 draws** | **60** | **4.26 [3.63, 4.89]** | **0.64 [0.40, 0.88]** | **3.62 [3.00, 4.24]** |

The interaction is descriptive. Both the frequency of missing IDs and the geometry of the chosen examples can change under weighted coverage. The contrast cannot separate these pathways.

Run the following with Python, NumPy and SciPy from the folder containing this file. The arrays for the [first panel](../frontier/selection/followup.npz) and [second panel](../frontier/selection/sparse/inherited.npz) store group scores. The [first analysis](../frontier/selection/followup_analysis.py) and [second generator](../frontier/selection/sparse/incomplete.py) define selector order. Indices 9 and 0 in the first array and 0 and 3 in the second select the five-label columns.

~~~python
from pathlib import Path
import numpy as np
from scipy.stats import t

base = Path("../frontier/selection")
panels = [
    ("followup.npz", ["birds", "food", "glyphs", "news"], 9, 0, 3096),
    ("sparse/inherited.npz", ["cars", "land", "relations"], 0, 3, 2880),
]

for file, domains, uniform, active, expected_draws in panels:
    group_gains = []
    draws = 0
    with np.load(base / file, allow_pickle=False) as scores:
        heads = scores["heads"].tolist()
        for domain in domains:
            rows = [scores[k] for k in scores if k.startswith(domain + "_")]
            # Group, draw, policy with budget, classifier
            accuracy = np.stack(rows).astype(float)
            draws += accuracy.shape[0] * accuracy.shape[1]
            gains = accuracy[..., heads.index("full")] - accuracy[..., heads.index("seen")]
            group_gains.append(100 * gains[:, :, [uniform, active]].mean(axis=1))
    assert draws == expected_draws
    n = np.asarray([len(g) for g in group_gains])
    print(file, n.sum(), draws)
    for contrast in ([1, 0], [0, 1], [1, -1]):
        paired = [g @ contrast for g in group_gains]
        mean = np.mean([v.mean() for v in paired])
        # Each fixed domain contributes an equal weight to the average
        variances = np.array([v.var(ddof=1) for v in paired]) / n / len(domains)**2
        se = np.sqrt(variances.sum())
        df = se**4 / np.sum(variances**2 / (n - 1))
        half = t.ppf(0.975, df) * se
        print(contrast, np.round([mean, mean - half, mean + half], 3))
~~~

### How much did a simple switch explain?

An exploratory replay over 16 previously scored domains used 395 disjoint groups and 10,728 draws. With five uniform labels, a logistic switch paired with the neural expert reached 59.76%, the neural expert with its own missing scores 59.40%, a portable logistic switch on soft clustering 58.21%, and a simple threshold on soft clustering 58.01%. The hybrid gained 1.75 points [1.58, 1.92] over the simple threshold but only 0.36 [0.20, 0.51] over the original network.

On the same soft-clustering base both the simple threshold and portable logistic rule increased mean accuracy in all 48 domain × budget cells for random labels (5, 10 and 15). The logistic rule beat the threshold in 34. With ten actively purchased labels the portable change averaged +0.055 [−0.072, 0.182]. These correlated repeats motivated stronger controls that can already predict a missing class. See [hybrid comparisons](../frontier/selection/hybrid_effects.csv) and [component contrasts](../frontier/selection/extension_effects.csv).

## 6. Stronger five-class comparisons

All three stages below used a five-ID vocabulary and a uniformly shuffled pool of 60. The first five labels were given, and the primary subset had at least one ID missing. Each study began with 48 draws per disjoint class group. All eligible draws were retained. Scores weight classes equally within draws, eligible draws equally within domains, and domains equally. The paired intervals use cluster influence values for the ratio of summed performance to eligible counts, with class group as cluster. These conditional comparisons differ from the all-draw masking studies.

1. **Message passing.** The [first plan](../incomplete/plan.md) used ImageNet-R illustrations, balanced EMNIST, Quick Draw sketches, Stack Exchange titles and arXiv abstracts. Training used 60 CIFAR-100 classes × 120 examples. In 6,116 eligible draws across 132 groups, the model scored 54.18% versus 53.51% for the earlier hybrid, a gain of 0.66 points [0.40, 0.93]. The strongest matched retraining scored 54.04%, leaving +0.14 [−0.02, 0.30]. Only 15 of 17 pooled lower limits were positive. The full success criterion failed. At ten and fifteen labels it trailed the strongest control by 0.56 and 1.65 points. [Original effects](../incomplete/fresh_effects.csv).
2. **Residual geometry.** The [second plan](../incomplete/plan2.md) used ImageNet-Sketch, Country211 and Reddit titles. Ten historical domains × 15 classes × 48 examples kept the training bank at 7,200. Changes to augmentation and imbalance prevent attributing the cross-study difference solely to diversity. Removing exact query duplicates left eight sketch categories empty. The [eligibility correction](../incomplete/eligibility.md) excluded seven original groups without replacement before saving outcomes. The result on 245 groups and 11,260 eligible draws was 46.05% versus 45.42% for the strongest of 28 competitors, +0.62 [0.46, 0.78]. All 28 pooled lower limits exceeded zero, while one of 84 domain-specific comparisons did not. The matched gain was +0.86 with one missing ID versus +0.46 with several. See [effects](../incomplete/transfer_effects.csv) and [error decomposition](../incomplete/transfer_errors.csv).
3. **Graph and pair specialist.** The [third plan](../incomplete/advance/plan.md) fixed a six-network ensemble and +0.1 missing-logit offset after development. It used the same 7,200 historical records as stage two. Three graph networks propagate evidence while keeping supplied labels fixed. Three pair networks have an auxiliary same-class training objective. The shared training sampler reduces extreme skew. All missing logits are equal at prediction. DBpedia, LEDGAR, TU-Berlin and Places365 supplied 185 disjoint groups and 8,544 eligible draws. See [five-label comparisons](../incomplete/advance/confirm_five.csv) and [all reported settings](../incomplete/advance/confirm_report.csv).

### Which changes mattered?

The residual model discounted directions spanned by the observed classes. With unit labeled centroids as columns of H and normalized query z and pool point x, one similarity is

$$
z^\top [I-H(H^\top H+0.20I)^{-1}H^\top]x .
$$

At stage two a matched model without the eight added features reached 45.69%. The full feature gain was +0.35 [0.30, 0.41]. This is a joint ablation. The default increased novelty AUROC from 0.717 to 0.722 yet lowered missing-class detection from 49.10% to 45.79% and false alarms from 19.70% to 16.66%. Trying +0.1 on missing logits after examining results gave 46.06% accuracy, 49.15% detection and 18.99% false alarms. That tuning was exploratory on stage two and fixed for stage three. See [mechanism checks](../incomplete/mechanism.csv) and [operating points](../incomplete/README.md).

| Stage three setting | Accuracy | Detect any absent ID | Correct absent ID | False alarm |
| --- | ---: | ---: | ---: | ---: |
| Previous model, default | 68.65% | 68.29% | 45.85% | 6.98% |
| Previous model, +0.1 | 68.66% | 70.22% | 47.21% | 7.83% |
| Matched six, highest rival accuracy | 69.08% | 72.25% | 48.42% | 7.48% |
| Matched six, +0.1 | 69.05% | 73.88% | 49.58% | 8.28% |
| Wider training bank, three-model rival with +0.3 | 68.85% | 77.27% | 51.93% | 10.20% |
| **Graph and pair, +0.1** | **71.34%** | **77.94%** | **52.33%** | **7.14%** |

The stage-three practical targets were gains of at least one point in accuracy, three points in detection and a positive change in correct identification, with positive paired lower limits against two designated +0.1 comparisons. Both passed. The gain against the highest pooled rival accuracy was +2.26 [2.05, 2.47]. Against the strongest pooled detection rival the recall gain was smaller at +0.67 [0.16, 1.18] and correct-ID recall gained +0.40 [0.02, 0.77]. False alarms were 0.17 points **higher** than the previous default. These are separate comparisons.

- The graph and pair components alone gave 70.90% and 70.97%. Removing the +0.1 offset from the ensemble gave 71.35% accuracy, 76.34% detection and 6.41% false alarms. Allowing test answers to choose thresholds retrospectively took the matched six to 69.11%. This is a diagnostic upper comparison for that threshold family. [Operating summaries](../incomplete/advance/operating_summary.csv).
- The wider 32,304-example model gave 71.28% accuracy. One exact DBpedia candidate match occurred in the wider bank, with none in the primary bank. Removing that whole group left 71.33% versus 69.06%. This check cannot exclude near duplicates or encoder pretraining overlap. [Sensitivity analysis](../incomplete/advance/sensitivity.csv).
- On the four domains, one missing name gave 81.13% accuracy against a best rival at 78.31%. Several missing names gave 64.76% versus 62.87%. The [21-domain replay](../incomplete/advance/consistency.csv) includes those four domains and 17 older ones, totaling 29,994 eligible draws. The specialist led all 63 settings by mean on 21 datasets, with positive lower limits against all settings on 15. Many settings share architectures. The lead on Country211 was only 0.013 points. Detection fell 0.80 points on ImageNet-R versus the previous +0.1 model. See [specialist report and caveats](../incomplete/advance/README.md).

The important distinction for the larger tasks is between detecting an absent class and assigning an arbitrary ID. If r absent IDs are exchangeable, then conditional on correct detection the chance of identifying the right one is 1/r in expectation. Thus a detector's contribution depends on the distribution of r under the actual acquisition policy. Comparing the five-class specialist to the larger-task classifier requires the same groups and labels. Contrasting pooled accuracies from different stages would confound method and domain mix.

## Archive scope and checks

[The file manifest](history_files.txt) lists paths relative to the research archive root. The subset contains the proof notes, score tables and anonymous group-score arrays used above. Some original notes link onward to larger caches, training scripts or reports outside the subset. The subset supports checking reported quantities and the added interaction. Retraining requires the original datasets and environments described in the linked study records.

Checks for this synthesis included recomputing the contrast risk ratio, aggregating paired vision and language task rows, checking active-selection and rating summaries, reconstructing the seven masking differences from group arrays, and counting the specialist's positive means and lower bounds from the per-domain table. The calculations use archived outputs. They supply no new independent test domains.
