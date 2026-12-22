> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Which images deserve another human review?

**At the same cost, feedback helped on two archives.** On noisy ImageNet-16H, spending 20 reviews across 20 images raised top-1 accuracy from **79.22% to 82.32%**. The increase was 3.10 percentage points, paired 95% interval 2.42 to 3.77. On CIFAR-10H the same rule with calibration specific to that dataset raised accuracy from **98.10% to 98.99%**. A fixed split learned from past images was weaker on both. The advantage over a simple adaptive Bayesian rule was inconclusive.

Locked comparison (`protocol.json`) · Study implementation (`vote_selection.py`) · Online review function (`review.py`) · [ImageNet-16H contrasts](contrasts_imagenet.csv) · [CIFAR-10H contrasts](contrasts_cifar.csv) · Robustness checks (`stress.csv`)

## What is the practical decision?

Suppose a classifier can issue a prediction automatically and humans can review some cases. A review reveals one class label and, when available, the person's confidence. Should we review a new case or get another opinion on a contested case? A wrong answer counts equally for every image. We want maximum agreement with the benchmark labels under a hard review count. Each additional judgment costs one unit, regardless of time. The same vote order and classifier are used for each policy in a comparison.

The earlier [intervention theory](../../multirank/README.md) suggests measuring how much evidence could change a decision. A case with many plausible answers can be less useful to review than a closer contest that the next vote could resolve. We estimate the chance of **correcting an error minus creating one**, per additional review. This is a practical transfer of the evidence threshold idea. The Gaussian low-rank theorem makes no optimality prediction here. [Chen, Lin and Zhou](https://www.jmlr.org/papers/v16/chen15a.html) and [Hu and Frazier](https://proceedings.mlr.press/v51/hu16a.html) study adaptive crowd allocation and index policies. [Kerrigan, Smyth and Steyvers](https://proceedings.neurips.cc/paper/2021/file/234b941e88b755b7a72a1c1dd5022f30-Paper.pdf) study human and machine prediction fusion. The positive finding here is an empirical comparison under specified access and cost assumptions. It establishes no general priority claim.

## What was measured?

* **ImageNet-16H**, the primary study. We used the [Steyvers et al. dataset](https://www.pnas.org/doi/10.1073/pnas.2111547119) and the [OSF human-only trials and normalized baseline outputs](https://osf.io/2ntrf/). The 1,200 original images each have four phase-noise versions. Average the five available normalized baseline neural forecasts over the 16 benchmark classes. Noise level is supplied as metadata. Image names link the records but are withheld from the model. There were 28,997 recorded judgments from 145 people. We retained the first judgment per person and image version, removing six duplicates. This leaves five to seven unique votes per version. We used class choice and the low, medium or high confidence elicited alongside it. Every policy sees confidence under identical terms.
* **CIFAR-10H**, the secondary study. We used [Peterson et al.'s raw data](https://github.com/jcpeterson/cifar-10h/tree/389f22d9d300ec71a4c44735d46f550c94b957ab) after excluding attention checks, and [Kerrigan et al.'s DenseNet forecasts](https://github.com/GavinKerrigan/conf_matrix_and_calibration/blob/3b9cf13df58861a87549fe5d36017c1387aceb08/cifar10h/densenet-bc-L190-k40.csv). The raw archive contains 514,200 judgments by 2,571 people for 10,000 images with 50 to 63 votes per image and no repeated annotators within an image. The older aggregate counts in the model CSV total 511,000. We ignored those counts entirely, used only the neural forecasts and checked that all 10,000 reference classes agreed with the raw release. There is one common confidence category here.

No new neural training was needed. All votes and network outputs came from actual measurements. We simulated their order and which votes were revealed. Scores measure label recovery for the batch itself. There is no claim about downstream training gains or a live deployment. Published network training is taken as given. Deployment cost counts human requests only, excluding model inference, historical calibration and fitting costs.

| Dataset | Historical fit | Development | Final test | Independent image blocks |
|---|---:|---:|---:|---:|
| ImageNet-16H | 400 originals | 160 | 640, giving 2,560 versions | 32 |
| CIFAR-10H | 2,000 images | 800 | 7,200 | 360 |

We split by original image, shuffled with seed 232404. Fitting required the reference label and five historical votes per training version, totaling 8,000 and 10,000 past votes respectively. We used separate development batches to compare policies. Those reference labels and votes are extra historical information. The shared policy weight was chosen by development accuracy at 20 reviews on ImageNet-16H. We retained the same weight for CIFAR-10H after inspecting development results on both datasets. Historical predictors were fit separately. The development tables (`dev_imagenet.csv`) and secondary development table (`dev_cifar.csv`) use the midpoint blend for the swapped and pilot controls. The final study uses the selected blend throughout. Local hashes were recorded before held-out scoring. They have no third-party registration timestamp.

For ImageNet-16H a block contains 20 original images. We rotate through their four versions in four separate decision batches, with five examples of each noise level per batch. The policy sees no duplicate original inside a batch, and it has no memory or updating across batches. CIFAR-10H has one batch per block. Each item supports at most five requests without replacement. We replay 24 random orderings of the available votes, always using common orderings across strategies. Workers may appear on several images or in different splits. No identifier or per-worker statistic enters either fitted model.

## How the policy works

1. **Calibrate the final prediction.** Fit a multiclass softmax shared across candidate classes, separately for each known noise stratum. Class features are log neural probability, a piecewise-linear tail adjustment, presence of any vote, vote count clipped at two, and counts by confidence level. We fit all prefix lengths jointly by regularized log loss on eight reorderings of each historical set of five votes. Thus even a case without reviews can get a model prediction.
2. **Estimate how many votes can make a difference.** Within historical data we fit four folds held out by original image. For each prefix length, regress the realized change in correctness per vote on features observable so far. The outcome for horizon h is (correct after h more votes minus correct now) / h. The inputs describe current probabilities, disagreement, noise, prior confidence and the vote lead. We fit 48 extremely randomized trees per prefix with minimum leaf size 160. Take the maximum predicted change across feasible horizons. This allows spending a vote even when a single additional vote alone may not resolve a tie.
3. **Calculate a simpler one-step value.** Given current calibrated class probabilities p, use the historical frequencies of correct and incorrect votes by confidence level within stratum. Assume incorrect responses are spread uniformly over other classes. The expected gain is the sum, over possible next labels and confidences, of the largest joint probability of that response and a class, minus the largest current class probability. Under the assumed model this prices the probability mass that a vote can move across a decision boundary. Correlation between workers and class-specific confusion can invalidate that model.
4. **Allocate one vote.** Rank cases by 75% of the empirical gain and 25% of the simple one-step value. Request a response on the highest-ranked eligible case. Refresh the prediction and value only on that case, and repeat until the budget is spent. The score need not be positive because the experiment always spends the exact budget. All acquisitions use the same fixed classifier at the end.

The online function (`review.py`) takes the fitted model, a batch of normalized class probabilities, stratum IDs, the integer budget and a callable returning an actual response for the requested image index. It needs no reference labels or future responses. The historical replay (`vote_run.py`) precomputes states at every prefix to run many comparisons efficiently. Its chooser only reads the current prefix. Replacing unrevealed labels in tests left all decisions unchanged. An independent streaming check reproduced every final count and prediction for all 2,560 primary held-out image versions on the first order.

## One review per image on average

| Allocation and predictor | ImageNet-16H | CIFAR-10H |
|---|---:|---:|
| Network only, zero reviews | 49.18% | 96.74% |
| Equal, pure human vote | 78.39% | 94.90% |
| Equal, shared calibrated fusion | 79.22% | 98.10% |
| Static plan learned from historical gains | 80.01% | 98.77% |
| Swap review counts across runs | 80.43% | 98.94% |
| Freeze after ten reviews | 81.38% | 98.95% |
| Maximum posterior entropy | 78.62% | 98.97% |
| Lowest posterior confidence | 80.625% | 98.98% |
| Vote lead stopping heuristic | 80.72% | 98.89% |
| Narrowest posterior margin | 81.71% | 98.98% |
| Simple one-step Bayesian value | 82.22% | 98.98% |
| Empirical multi-step value alone | 82.22% | 98.93% |
| **Selected blend with feedback** | **82.32%** | **98.99%** |

The static plan takes the predicted gains at zero reviews and greedily buys the best remaining forward slope without new information. The pilot has the same first ten decisions as the selected blend, then freezes the remaining gain curves. The swapped control exchanges each item's final count with the count chosen for the same item on another independently permuted vote sequence. Reorders draw from the same finite pool and can share votes. Swapping preserves the exact count distribution across the pair while breaking the link to the current prefix. It is an informational control requiring a second run. The stopping heuristic subtracts 0.35 from the uncertainty priority when the top human label leads by at least two votes. The margin is the difference between the two largest calibrated probabilities. Pure human plurality uses the neural prediction to break ties and handle unreviewed items.

On ImageNet-16H the rule skipped 25.4% of images, gave one vote to 57.6%, and used two to five votes for the remaining 17.0%. The realized allocation differed from its swapped partner for 20.0% of images. On CIFAR-10H it skipped 52.1% and the allocation differed from its partner on 13.4%. ImageNet audit (`audit_imagenet.csv`) · CIFAR audit (`audit_cifar.csv`)

| Targeted blend minus comparator | ImageNet-16H, percentage points with 95% interval | CIFAR-10H, same units |
|---|---:|---:|
| Equal, matched predictor | +3.10 [2.42, 3.77] | +0.895 [0.732, 1.057] |
| Static plan | +2.30 [1.94, 2.67] | +0.220 [0.139, 0.302] |
| Swap across runs | +1.89 [1.67, 2.11] | +0.054 [0.028, 0.079] |
| Freeze at ten | +0.93 [0.67, 1.20] | +0.038 [0.005, 0.070] |
| Narrowest margin | +0.60 [0.21, 0.99] | +0.008 [−0.008, 0.023] |
| Simple one-step Bayesian value | +0.10 [−0.09, 0.29] | +0.008 [−0.004, 0.020] |

The primary equal-allocation comparison and the additional feedback criterion passed on both datasets. The stricter superiority criterion failed on both. In particular, we cannot attribute the main advantage to fitting a complicated policy. For mixed-noise image batches, a simple adaptive rule already captures most of the benefit. The apparent precision in CIFAR-10H comes from averaging many reorders. Some gains are tiny in practice.

Paired t intervals operate on image-block means after averaging all orders and versions. The [ImageNet](contrasts_imagenet.csv) and [CIFAR](contrasts_cifar.csv) contrast files also give 20,000-resample block bootstrap intervals. Results condition on these archives, workers, fitted rules and splits. Repeated workers and shared calibration can induce dependence across blocks. Neither interval measures transport to different populations. Secondary intervals are unadjusted.

## What can be saved?

* On ImageNet-16H, **20 targeted reviews beat 30 evenly spread** by 1.32 points [0.69, 1.94]. With 40 even reviews, the equal policy led by 0.74 points [0.23, 1.25]. A 15-review targeted allocation versus 20 even reviews gave +0.68 points [−0.06, 1.42]. This last comparison is inconclusive.
* On CIFAR-10H, **10 targeted reviews beat 20 even reviews** by 0.78 points [0.64, 0.92]. A 20-review targeted allocation also outperformed 60 even reviews by 0.29 points [0.20, 0.37]. Other simple adaptive policies performed similarly.
* In the original replay, incomplete equal rounds use a fixed prefix of each randomly ordered batch. An exploratory analysis (`stress.csv`) averages over all ways to break these ties. The 30-review ImageNet comparison changed from 81.00% to 81.14% for equal sampling. The targeted 20-review result remained higher by 1.18 points [0.64, 1.72]. These are observed review-count comparisons. They do not give a guarantee for future queues or a cost advantage after historical labels, staff time and neural computation.

All ImageNet-16H budgets (`holdout_imagenet.csv`) · All CIFAR-10H budgets (`holdout_cifar.csv`). CSV budgets count total votes per 20 items. The key names mix25, mix50, mix75 give the empirical percentage. The myopic variant uses only the first predicted horizon. The first variant uses initial entropy minus the number of votes already spent on that item.

## Robustness and limitations

After inspecting the main results we recorded a separate audit plan (`stress_protocol.json`). The results (`stress.csv`) explain an important qualification.

* Holding the ImageNet noise level constant within each batch removed the ability to redirect reviews between noise levels. The blend still beat equal allocation by 2.32 points and swapping by 1.15. However, the simple margin rule now **beat the blend** by 0.21 points [0.05, 0.37], and one-step Bayesian value beat it by 0.19 points [0.03, 0.36].
* Separating the CIFAR-10H worker pool into disjoint fit and test halves and refitting retained a +0.77 point advantage over equal allocation [0.60, 0.93]. Every item had at least 13 people in each worker pool. The comparison to a frozen pilot became inconclusive.
* The ImageNet experiment depends on access to pretrained forecasts and known distortion strata. CIFAR-10H uses neither distortion information nor reported confidence. The two datasets have different error profiles. Neither experiment models scheduling delays or nonrandom assignment of an individual human to a hard case.

## Reproduction

The archived ImageNet (`blocks_imagenet.csv`) and CIFAR (`blocks_cifar.csv`) counts support an offline analysis. Run these commands from this folder. The software used Python 3.9.6, NumPy 1.26.4, pandas 2.3.3, SciPy 1.13.1 and scikit-learn 1.6.1 on CPU. The analysis regenerates the contrast tables in place.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider test_vote_selection.py
python3 -B vote_analysis.py
shasum -a 256 -c results.sha256
~~~

For a full replay use a separate copy of this folder. The loader (`vote_sources.py`) fetches approximately 40 MB of public tables into tmp, checks the pinned source hashes (`sources.json`), and omits worker identifiers from model inputs and saved tables. The public human data contain survey metadata. Only aggregate outputs are bundled here. Replaying all scripts regenerates all study CSVs. Floating-point libraries can affect last digits.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B vote_run.py
shasum -a 256 -c pre_score.sha256
python3 -B vote_run.py --final
python3 -B vote_analysis.py
python3 -B vote_stress.py
shasum -a 256 -c results.sha256
~~~

A separate clean replay using the checked raw source tables reproduced all 13 CSV files byte for byte. All seven focused tests passed.
