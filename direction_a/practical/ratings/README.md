> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Which eight movies should we ask about?

On **5,928 new MovieLens users**, asking about eight carefully selected films gave lower prediction error on their later ratings than asking about twelve random films. User-averaged squared error was **0.756745 versus 0.760148**. The paired difference favoring deliberate selection was 0.003403, with a 95% bootstrap interval of [0.000860, 0.005968]. At the same eight-rating budget, random selection scored 0.778526. The selected order cut that error by **2.80%**.

This result assumes access to a list of **32 movies the person can already rate**, ordered by prior activity. It concerns a specific offline replay with historical calibration data. Selection helped. Updating which film to ask about based on the answers gave no clear additional advantage.

Original 1M design (`protocol.json`) · Later-period 10M replication plan (`replication.json`) · Code (`ratings_acquisition.py`) · Learned acquisition (`rating_policy.py`) · Analysis (`trial_ratings.py`)

## What is the practical decision?

Suppose a user brings a viewing history to a new service and is willing to rate only a few films. We know the film IDs and their order. The service chooses which films to ask about. It must predict ratings for other films later. Our replay uses the first 32 rating submissions to simulate that history, with their stars hidden. The original archive records submission time, which can differ from viewing time. The simulation assumes every request receives an answer. We do not observe ratings for unwatched or unsubmitted films, ask users to watch new films, or measure user satisfaction or ranking quality.

Users are assigned by **time of first rating**. We censor each user's records at their cohort's end. No user appears across training, calibration and evaluation windows within a release. Sort by timestamp then movie ID, skip any later entries tied in time to submission 32, and require at least eight strictly later observations. All later eligible ratings enter the test loss. The learner sees future movie IDs only when making predictions, after the query order is determined. The only prospective information used to define the sample is eligibility for evaluation.

| Release | Training ratings | Calibration users | New evaluation users | Later ratings scored |
|---|---:|---:|---:|---:|
| MovieLens 1M | 460,799 | 706 | 1,565 | 278,866 |
| Later MovieLens 10M cohort | 2,184,891 | 2,818 | 5,928 | 976,559 |

The first run uses Unix cut times 970504609 and 974673380, based on the 3,021st and 4,021st arrival. The second uses separate periods, 2003–05 for training, 2006 for calibration and 2007 onward for evaluation, in UTC. All earlier arrivals were excluded from the second experiment. The evaluation periods are separate. Both archives come from the same platform, so this tests transfer across time within that platform. The replay does not test a different company or observe how people respond online.

**Calendar correction.** The frozen replication plan (`replication.json`) incorrectly states that the training period starts after the last timestamp in the first archive. The latest first rating in the 1M release was 19 November 2002. Existing users continued submitting ratings through 28 February 2003 at 17:49:50 UTC. The 10M training period begins 1 January 2003. The shared dates cover 3,348 raw 1M records from 178 users, including 1,051 scored later ratings from 76 evaluation users, and 100,778 of the 2,184,891 later training records. An independent check of movie ID, Unix timestamp and stars found no exact event matches in this overlap. The releases have anonymized IDs, so we cannot establish that the users across releases are distinct. Neither the 2006 calibration window nor the 2007 onward evaluation window overlaps the original archive. The protocol file, implemented cutoffs and reported results are unchanged.

## How the strategy works

1. **Learn the common movie structure.** Fit a Gaussian model with eight latent user factors, film-specific intercepts, loadings and residual variances on historical users. The implementation (`ratings_acquisition.py`) uses 20 regularized expectation-maximization iterations. It allows a person's preferences to drift during the 32 submissions, with correlation 0.992 per step. Treat their state at submission 32 as the target state for later films. Every strategy uses exactly this predictor given its selected ratings. Predictions are clipped to the rating scale.
2. **Target the prediction.** On training users only, estimate W, the average outer product of future film loadings, weighting each eligible user equally. Before choosing candidate i, let b be the conditional covariance between its rating and the user's final latent state, and v the predictive variance of that rating. A Gaussian update subtracts bbᵀ/v from the state covariance. The corresponding decrease in expected squared prediction error is bᵀWb/v. Select the largest gain and update the covariances so that nearly redundant questions lose priority. These quantities depend on IDs and positions, so they can be computed without any answers.
3. **Check the predicted benefit against actual future losses.** On separate calibration users, follow the uncorrected rule for eight steps. At each step, try every remaining request separately and record its actual reduction in error on later ratings. Learn a ridge correction to the formula, comparing candidate films within each step. Features multiply the nominal gain by movie mean, mean squared departure from 3.5, estimated noise, remaining uncertainty, position and log popularity terms. Ridge uses a standardized penalty of 0.01. The rating-reactive version adds six terms from the predictions based on earlier answers. Its static counterpart refits the correction using just the first eight features.
4. **Evaluate future users once.** The static calibrated policy, called refit_static in the code, chooses a personalized order using only the early movie list. The posterior still uses every answer to predict the user's ratings. The reactive version, called corrected, also uses answers to change the order. The uncorrected rule, called targeted, estimates the expected reduction directly. Only the corrected rules use the extra calibration outcomes. The uncorrected rule and the strong final-state baselines achieved very similar performance.

This is a loss-specific low-rank implementation of the broader [targeted acquisition idea](../../README.md). Integrated predictive variance reduction and active rating elicitation have substantial precedents, including [Yu et al., Active Learning via Transductive Experimental Design](https://doi.org/10.1145/1143844.1143980) and [Bachman et al., Learning Algorithms for Active Learning](https://proceedings.mlr.press/v70/bachman17a.html). The empirical question here is whether targeting a latent state at a future time helps over estimating the full history. The singular-model asymptotic thresholds do not apply directly to this Gaussian predictor. The choice of correction and the empirical improvements are separate questions.

## What was selected before each evaluation

On 1M development users, we tried stationary factor counts of 4, 10 and 18, then 4 and 8 with four persistence choices. On the chosen eight-factor model the uncorrected time-aware score gave 0.88969 development MSE at eight queries. Twofold cross-calibration on interleaved development users tested ridge penalties 0.001, 0.01 and 0.1. We chose the rating-reactive correction with 0.01, giving 0.88609 in that development comparison. The first plan (`protocol.json`) was hashed before final user scoring. This was an exploratory development process.

The first held-out result favored the simpler static correction by a small, uncertain margin. We made it primary for the second plan (`replication.json`), hashed after seeing the first experiment and **before** scoring any 10M users. The same settings were used, refitting all coefficients on the new training and calibration windows. Predictions were clipped to 1–5 on the first release and 0.5–5 on the second. Both protocols have local checksums without an independent registration timestamp.

## Eight questions at matched cost

The metric averages squared star error within each person, then across people. Lower is better. The last column gives the advantage of the second study's static calibrated rule over the named alternative. Positive means lower error under the static rule.

| Policy | First cohort | Later cohort | Later difference with paired 95% interval |
|---|---:|---:|---:|
| Calibrated, uses earlier answers | **0.92958** | 0.75602 | −0.00072 [−0.00229, +0.00086] |
| Calibrated, order fixed from movie list | 0.92735 | **0.75674** | Reference |
| Uncorrected prediction targeting | 0.93131 | 0.75621 | −0.00053 [−0.00215, +0.00109] |
| D-optimal for final state | 0.93100 | 0.75660 | −0.00014 [−0.00218, +0.00194] |
| A-optimal for final state | 0.93352 | 0.75738 | +0.00063 [−0.00166, +0.00297] |
| D-optimal for full history | 0.93480 | 0.76079 | +0.00405 [+0.00118, +0.00692] |
| Targeting with no temporal drift in selection | 0.93468 | 0.76182 | +0.00508 [+0.00207, +0.00807] |
| Rank once by initial predictive gain | 0.93839 | 0.77019 | +0.01345 [+0.01062, +0.01626] |
| Predictive uncertainty, stationary | 0.94946 | 0.77456 | +0.01782 [+0.01405, +0.02167] |
| Most recent | 0.94588 | 0.77479 | +0.01804 [+0.01478, +0.02138] |
| Most popular | 0.96811 | 0.77748 | +0.02073 [+0.01691, +0.02468] |
| Random, 32 draws per person | 0.95109 | 0.77853 | +0.02178 [+0.01894, +0.02461] |

Bold marks the two primary policies. D-optimal here means greedy information gain. For the full latent trajectory it chooses largest conditional rating variance divided by noise. For the final state it maximizes reduction of log determinant of the final covariance. A-optimal maximizes reduction of its trace. Predictive uncertainty ranks remaining movies by their conditional rating variance under a stationary model. The static corrected order still updates covariances as each movie is scheduled. Ranking once omits that update. All 1M outcomes (`results.csv`) · All 10M outcomes (`later_results.csv`)

* **First study.** The primary method beat random, popularity, recency and uncertainty. Its MSE advantage of 0.00523 over full-history D-optimal had interval [−0.00048, +0.01102]. It missed the strict criterion requiring a positive lower endpoint on all five. There was no clear advantage over the nonreactive rule.
* **Later study.** The prespecified static policy beat all five primary alternatives, including full-history D-optimal. Against random, the root of user-balanced MSE fell from 0.8823 to 0.8699 stars and mean absolute error from 0.6759 to 0.6633. The stronger criterion against other final-state designs failed. The simpler uncorrected target rule needs no extra calibration labels and has a slightly better point estimate here.

Intervals use 10,000 paired user bootstrap resamples, conditional on the fitted historical models, dates and random comparisons. All intervals are pointwise, without multiplicity adjustment. Both tests compare the same predictor with different purchases. The three calibration-based variants benefit from historical development data compared with the uncorrected baselines. No general superiority over other recommenders is established.

## How many random questions are comparable?

| Eight chosen questions | 8 random | 12 random | 16 random | Advantage vs 12 random, 95% interval |
|---|---:|---:|---:|---:|
| 1M reactive, 0.92958 | 0.95109 | 0.93063 | 0.91554 | +0.00105 [−0.00374, +0.00596] |
| Later static, 0.75674 | 0.77853 | 0.76015 | 0.74755 | +0.00340 [+0.00086, +0.00597] |

The second study shows a one-third reduction in questions **relative to the tested twelve-question random alternative**. The sixteen-question alternative was better in both studies. The exact minimum count and the cost of obtaining the initial movie list remain unknown. First comparison (`cost.csv`) · [Later comparison](later_cost.csv)

## Reproduction and attribution

Data from the GroupLens Research Project at the University of Minnesota. We used [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) and [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/). F. Maxwell Harper and Joseph A. Konstan, 2015, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM Transactions on Interactive Intelligent Systems 5(4), article 19. Please follow the [1M terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) and [10M terms](https://files.grouplens.org/datasets/movielens/ml-10m-README.html). This research use implies no endorsement. The project includes anonymized, shuffled, per-user losses only. No raw ratings, identities, or movie IDs are redistributed.

From this directory, the first commands verify the protocol and loss checksums, run the focused tests, and regenerate all tables without any external data or network access. The checked environment used Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1 and pytest 8.4.2. Loss files contain one array per policy, indexed by shuffled user, query count (1, 2, 4, 8, 12, 16), and metric (MSE, MAE). The no-query estimate is constant across the count index.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider
python3 -B trial_ratings.py
python3 -B trial_ratings.py --later
~~~

To independently refit on the public data, run the commands below. They download files to the local user cache on demand, validate SHA-256, refit on CPU and compare all archived score arrays before regenerating the summaries. Substitute --refit for --download when the two archives already exist in ~/.cache/devinterp/ratings. The optional --output argument sends CSVs to a separate directory.

~~~sh
python3 -B trial_ratings.py --download
python3 -B trial_ratings.py --download --later
~~~

Verification passed 13 tests, including brute-force posterior covariance and Cholesky comparisons, chronological ties, hidden-answer independence, both rating scales and the fixed-eight budget comparison. Refitting on both original source archives reproduced the archived per-user losses to tolerance and all four CSVs byte for byte. The two plan digests and both loss digests passed independently.
