> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Can an extra human review cross the classifier's decision threshold?

Protocol (`protocol.json`) · Local lock (`lock.sha256`) · Review callback (`stream.py`) · Policy implementation (`threshold.py`) · [All paired comparisons](contrasts.csv)

## Results on ImageNet-16H

**The original comparison passed. The stricter comparison failed.** At 20 reviews for 20 images the new rule reached 82.79% versus 82.32% for our earlier learned allocation and 82.22% for its one-step Bayesian competitor. The gains were 0.48 percentage points (paired 95% interval 0.14 to 0.82) and 0.58 points (0.20 to 0.96). Applying the learned bias adjustment to every method's final classifier while preserving the original selections left a 0.46-point lead over the prior rule (0.11 to 0.81).

The new rule had a higher average than **every allocation in the earlier study at each tested budget** on this archive. The best previous column allows a different previous winner at each budget, chosen after seeing results. The advantage over our previous rule was inconclusive at 10, 15 and 60.

| Reviews | Best previous | New rule | New rule minus previous mix75, points | New rule minus same model without lookahead, points |
|---:|---:|---:|---:|---:|
| 10 | 73.74% | 74.24% | +0.49 [−0.35, +1.34] | +0.003 [−0.003, +0.010] |
| 15 | 79.90% | 79.93% | +0.03 [−0.43, +0.48] | +0.03 [−0.01, +0.06] |
| 20 | 82.32% | 82.79% | +0.48 [+0.14, +0.82] | −0.04 [−0.09, +0.01] |
| 30 | 85.02% | 85.35% | +0.35 [+0.09, +0.62] | +0.15 [+0.03, +0.28] |
| 40 | 86.44% | 86.70% | +0.26 [+0.02, +0.50] | +0.23 [+0.07, +0.40] |
| 60 | 87.02% | 87.07% | +0.05 [−0.11, +0.22] | +0.35 [+0.17, +0.54] |

**What helped?** At 20 reviews, adjusting for persistent class bias raised accuracy by 0.69 points (0.37 to 1.01). A one-step Bayesian rule using that same bias adjustment but a symmetric worker model scored 82.20%. Using the full new worker model gave 82.83% with the one-step Bayesian rule and 82.84% with the one-step fixed-classifier rule. Neither differed conclusively from the two-step rule. Looking ahead helped relative to the fixed-classifier one-step rule at the three larger budgets. Against the newly calibrated Bayesian rule, no individual budget showed a clear advantage. The data support modeling which votes and mistakes are likely. They give narrower support for looking ahead when the budget allows a second review.

Previous results (`../../practical/votes/holdout_imagenet.csv`) · New results (`test_imagenet.csv`) · Batch counts (`blocks_imagenet.csv`) · Readout sensitivity (`decoder_imagenet.csv`)

## Transfer to CIFAR-10H

**The transfer test failed.** At 20 reviews, accuracy was 98.92% versus 98.99% for the previous allocation, a drop of 0.07 points (−0.12 to −0.02). The symmetric Bayesian policy scored 98.98%. Applying the bias adjustment to all final predictions also left the new rule behind. No tested budget beat the previous rule on this archive. We would keep the previous policy here.

The conditional second vote improved accuracy over the same fixed-classifier rule without lookahead at all six budgets. At 20 reviews it gained 0.19 points (0.11 to 0.28). This comparison isolates a useful mechanism but is insufficient for superiority over other ways to allocate reviews. The development results had already warned that this network was close to its accuracy ceiling and the new policy was weaker. A post hoc fallback based on those scores would need a new test.

Previous results (`../../practical/votes/holdout_cifar.csv`) · New results (`test_cifar.csv`) · Batch counts (`blocks_cifar.csv`) · Readout sensitivity (`decoder_cifar.csv`)

## Why try this rule?

The [earlier analysis](../../multirank/README.md) showed that a purchase can be valuable because it moves a prediction across a threshold and because feedback can redirect later purchases. A classifier has an observable threshold. A human response has to move a competing class's score above the current winner. On some images a single vote cannot do this, yet two votes can. Other images may be sufficiently obvious that extra votes would mostly risk mistakes.

We gave each policy the same network forecasts, noise metadata, votes, confidences and calibrated classifier as in the [original experiment](../../practical/votes/README.md). Only the choice of which image to review changed. The new policy estimates whether a review will change the actual classifier's decision, how likely this is to help, and whether a further vote can break a remaining tie. The Gaussian low-rank result inspired the design. Its optimality conclusions do not apply to human voting.

## A local two-vote calculation

Let the present prediction be \(a\), the estimated distribution of truth be \(p_y\), and the fitted probability of the next response (class and confidence) be \(q_{yx}\) given truth \(y\). For response \(x\), evaluate the fixed classifier after adding its vote to get \(a_x\). Let \(a_{xr}\) similarly denote the prediction after two responses. For the hypothetical second response we freeze the current worker channel and assume conditional independence given truth. Define

\[
 m_x=\sum_y p_yq_{yx},\qquad
 G=\sum_x p_{a_x}q_{a_x x}-p_a,\qquad
 D_x=\sum_r p_{a_{xr}}q_{a_{xr} x}q_{a_{xr}r}-p_{a_x}q_{a_x x}.
\]

Here \(G\) is the immediate change in accuracy. \(D_x/m_x\) is the further change conditional on observing \(x\). If a second vote is bought only after outcomes in \(S\), expected gain per expected review is

\[
 R(S)=\frac{G+\sum_{x\in S}D_x}{1+\sum_{x\in S}m_x}.
\]

**Local optimum.** The largest ratio is the unique root of \(G-\lambda+\sum_x (D_x-\lambda m_x)_+=0\). Indeed, subtracting price times expected cost makes each branch an independent decision. The maximized surplus decreases continuously and strictly with price, and changes sign at the largest attainable ratio. Equivalently, visit positive-mass outcomes in descending order of \(D_x/m_x\), adding them while their conditional gain exceeds the current ratio. Tests (`test_threshold.py`) compare this with exhaustive enumeration of all continuation sets. One example with binary answers has zero immediate gain yet a strictly positive two-vote rate.

The policy buys one review for the image with the largest local ratio, then recomputes after seeing the response. It can switch images. At a last available review, locally or globally, it uses \(G\). The ratio is exact for a single image under the frozen channel. Choosing the largest ratio across images is a heuristic under a hard shared budget. Negative values remain possible because evidence can induce an incorrect switch and all methods must spend the same number of reviews.

## What was fitted and compared?

The original calibrated softmax still makes the final predictions. For planning we fit two adjustments on the same historical data.

* A logistic model predicts correctness and confidence jointly given the possible truth, network probabilities, stratum and earlier votes. Given an error, a regularized softmax allocates mass among alternative classes using a smoothed confusion table and class-specific evidence. We refit neither model during testing.
* A regularized correction to the original logits estimates residual bias by class, noise level, network probability and top rank. Each historical image-version contributes one unit of weight across its six prefixes. This separates the planner's estimate of truth from what the fixed classifier will predict.

We first tried expected one-vote gain (`flip`), the upper value of a one-step Bayes decoder (`envelope`), and the optional second vote (`index0`). We tried mixing the index with 25%, 50% or 75% of our previous policy. We then added the residual correction to those rules (`shift` variants). On ImageNet development, `shift0` led at the original 20-review budget with 81.75% against 81.13% for the previous rule. CIFAR development reached 98.88% versus 98.91%. The ImageNet (`dev_imagenet.csv`) and CIFAR (`dev_cifar.csv`) development tables include all candidates. We froze `shift0` for both datasets and added two controls using the corrected belief to rank by margin or symmetric Bayesian gain.

The same archives and prior split were reused. Older benchmark scores and stress tests were already known before this follow-up. This is a new algorithmic comparison on a familiar benchmark. No independent replication is implied. Five historical votes and a reference class were available per training image-version. Each test group had 20 images and allowed up to five reviews apiece. All 24 vote permutations and the four ImageNet noise versions were averaged within each original image batch. Paired 95% t intervals use 32 ImageNet blocks and 360 CIFAR blocks conditional on the fitted models, split and archived votes. Secondary intervals have no multiplicity correction. Cost counts human requests and omits historical data collection and response time.

## Reproduction

Run in this directory using Python 3, NumPy, pandas, SciPy, scikit-learn, Numba and pytest. The local run used Python 3.9.6 with versions 1.26.4, 2.3.3, 1.13.1, 1.6.1 and 0.60.0 of the first five packages. The driver (`review_experiment.py`) uses the original public data checksums (`../../practical/votes/sources.json`) and a separate cache in `~/.cache/devinterp/review`. No GPU is needed. The lock is local and lacks an independent registration timestamp.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
shasum -a 256 -c lock.sha256
python3 -B -m pytest -q -p no:cacheprovider
python3 -B review_experiment.py --final
python3 -B compare_reviews.py
```

The paired comparisons (`compare_reviews.py`) can also be regenerated offline from the saved block counts alone. The rerun matched the original results for every image block, every budget and both datasets for all four recomputed prior controls (mix75, Bayes, learned and margin). Remaining prior controls are read directly from the original archives. To redo development run `python3 -B review_experiment.py` without `--final`. This includes the two extra controls added after selection. The streaming callback review (`stream.py`) takes the original fitted calibration, current channel and bias, a batch of forecasts with strata, a hard review count and a callback that returns one class and confidence index. A synthetic replay (`test_stream.py`) tests that requesting one response at a time gives the same decisions as the vectorized evaluator at all six budgets.

The driver was renamed to `review_experiment.py` after the run to avoid a project test import collision. Its source hash is unchanged. The lock lists the new path. Only imports in the callback and tests changed.
