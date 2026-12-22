> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# How many movie ratings should each person supply?

The [earlier replay](../../practical/ratings/README.md) asked each person to rate eight films from a known list of 32. Using the answers to change which film came next gave no clear advantage. Here we give a service a shared quota, for example 256 questions for a batch of 32 people. Everyone supplies at least four ratings and at most twelve. Which person should receive the next request?

Locked comparison (`protocol.json`) · Decision rule (`evaluate.py`) · Online callback (`live.py`) · 10M development (`ten.csv`) · [20M follow-up](twenty.csv) · [32M follow-up](thirtytwo.csv)

## What changed on 25,503 new users?

**The feedback rule beat all five fixed-count methods and all three optimized advance plans in both follow-ups.** At eight questions per person on average it reduced error by 0.41% and 0.34% against the same within-user order with eight questions each. The benefits were small but consistent across the two evaluation periods. We scored 4,555,830 later ratings.

| Mean squared error at eight questions on average | 20M | 32M |
|---|---:|---:|
| Feedback using estimated personal scale | **0.822272** | **0.806231** |
| Same order, eight questions each | 0.825627 | 0.808999 |
| Same order, counts optimized in advance | 0.826559 | 0.808780 |
| Same greedy schedule without personal scale | 0.826549 | 0.808776 |
| Estimate scale once after four answers | 0.823376 | 0.806593 |
| Best fixed-count method in each cohort | 0.825627 | 0.808077 |
| Lowest error among other orders with our multiplier | 0.821919 | 0.806167 |

The paired error reductions versus eight questions each were 0.00336 (95% interval 0.00080 to 0.00591) and 0.00277 (0.00193 to 0.00360). Against exact advance allocation for the same nominal gains they were 0.00429 (0.00173 to 0.00685) and 0.00255 (0.00170 to 0.00340). Both comparisons also favored feedback with positive lower bounds at six and ten questions on average on both follow-ups. The 10M development data showed no clear advantage at ten.

**The core criterion passed. The stronger criterion failed.** At eight questions, 9 of 17 comparisons on 20M and 14 of 17 on 32M had positive lower bounds. The lowest errors came from applying our feedback multiplier to an A-optimal movie order on 20M and the earlier calibrated static order on 32M. Both differences from the primary rule were inconclusive. The pilot-only estimate was also competitive. These comparisons support adapting the split between people. They do not establish an advantage for a particular movie order or for continuous updates over a single pilot.

At the primary cost, 11.7% and 8.2% of people reached twelve requests. About 0.6% received only four in each cohort. The fixed-count policies distribute the burden more evenly. The experiment has no measurement of fatigue or refusal rates.

## Why earlier answers can matter

The [feedback theorem](../../multirank/feedback/theorem.md) motivates adapting a resource split after seeing early evidence, particularly when several requests have similar expected value. Here we can calculate a concrete reason to do this using a different, regular Gaussian model. There is no singular-rank recovery guarantee for MovieLens.

Let the uncertainty of a person's entire centered rating process have a common unknown multiplier s. Multiply **both** their latent covariance and residual variance by s. Keep all movie intercepts, loadings and the time kernel from the fitted previous predictor (`../../practical/ratings/ratings_acquisition.py`). Given their previous answers and for unit scale, write v for the next answer's conditional variance and b for its covariance vector with the final latent state. The prediction update uses b/v and is independent of s. Its covariance reduction is s bbᵀ/v. W is the user-balanced historical average of outer products of later films' loadings. The one-step reduction of expected squared error for that target mix is therefore s bᵀWb/v.

Use an inverse-gamma prior with shape 7 and scale 6, hence mean one. For each of k observed answers subtract its conditional prediction and divide by the nominal conditional standard deviation. Call these innovations z. Conditional on s they are normal with variance s. Their likelihood in s is proportional to s raised to −k/2 times exp(−Σz²/(2s)). The posterior mean gives the next request's score

    ((12 + Σz²)/(12 + k)) × (bᵀWb/v).

The second factor picks the next movie within a person's queue. The first changes the ranking **between people**. With only one person the multiplier cancels from the choice. When unexpected ratings repeat for a person, the score increases the estimated value of the next answer. The 12 pseudo-observations shrink noisy estimates toward one. We chose this strength in development. The formula is exact for one step with linear, unclipped predictions and the specified target mix. Ratings are bounded and real tastes may violate the shared-scale assumption. Greedy choice over a finite horizon has no global optimality guarantee.

## Matched alternatives

All methods use the same posterior-mean predictor, including clipping to 0.5–5 stars. The later movie IDs are available only when computing test predictions. The service must know which 32 movies the person can rate in submission order, and all requests must receive an answer. Cost counts requests alone. A service unable to vary burden across people cannot use this saving.

* **Fixed counts.** Five comparisons use the existing targeted, calibrated static, calibrated reactive, and final-state A- and D-optimal movie orders. A-optimality rewards trace reduction and D-optimality rewards log determinant reduction. These are greedy within each queue.
* **Advance allocation.** For a given movie order, sum the designated gains through each feasible prefix. Dynamic programming maximizes their total exactly at the batch budget. The target, trace and information objectives each get their own queue. This is optimal over counts with the specified orders and modeled gains. A separate plan updates the scale from four answers then solves the target allocation just once.
* **Continuous feedback.** Compare the primary rule with the same greedy decisions using a constant unit scale or unshrunk squared innovations. Reuse the same posterior multiplier with each of four other orders. We also evaluate trace or log determinant reduction times the multiplier for both within- and between-person choices. The scaled information version is a heuristic.
* **Separation of effects.** Comparing with the fixed targeted queue isolates the effect of shifting requests between people. Comparing with the constant-scale greedy rule isolates adaptation to actual answers while preserving the choice of movie order, quota and greedy schedule. Every variable-count alternative shares the same four-question minimum and twelve-question maximum.

## Design and verification

MovieLens 10M was development data. We examined strengths 0, 4, 8, 12 and 16, alternatives based on the posterior state length, several queue designs, fixed and dynamic allocations, and pilot summaries associated with subsequent improvement. The protocol and implementation checksums (`protocol.sha256`) were recorded locally before evaluating the 20M and 32M cohorts, without a third-party timestamp. The 20M training and calibration models and cohort counts were available before locking. No feedback parameters were adjusted on those tests.

| Cohort | Training years | Calibration year | Evaluation years | Training ratings | Calibration users | Evaluation users | Later ratings |
|---|---|---|---|---:|---:|---:|---:|
| 10M, development | 2003–05 | 2006 | 2007 onward | 2,184,891 | 2,818 | 5,928 | 976,559 |
| 20M, follow-up | 2010–12 | 2013 | 2014–15 | 1,887,140 | 2,642 | 3,563 | 449,913 |
| 32M, follow-up | 2016–17 | 2018 | 2019–23 | 3,181,657 | 3,000 | 21,940 | 4,105,917 |

We use UTC first-rating windows and censor each person's observations at the window end. The 32M calibration sample is capped at 3,000 with a fixed seed. We require at least eight ratings strictly after the 32nd submission, sorting timestamp ties by movie ID. All qualifying later ratings count. The catalog is reindexed by movie ID. User identities cannot be matched across releases. The evaluation periods are separate, all on the same platform. The comparison measures squared rating error among sufficiently active users. It offers no direct evidence for user retention, ranking quality or the cost of collecting lists of answerable films.

After shuffling once, consecutive groups of 32 form independent decision batches. The final partial batch receives the same quota per person on average. Average squared error within each person, then weight people equally. For a paired difference compute residual sums within batches, sum their squares and multiply by the number of batches divided by one less than that number. Divide its square root by total users, then use a two-sided Student t interval with one fewer degree of freedom than batches. The intervals are conditional on training, grouping and the archive. They are pointwise with no multiplicity correction. The primary claim requires both prespecified comparisons on both cohorts. Other costs and individual differences are secondary.

The online question_batch (`live.py`) receives the trained model, movie indices for at most 32 people, target matrix, mean budget and a callback returning one rating. It returns counts and posterior state estimates. A callback audit (`callback_check.py`) reproduced all 3,563 users' counts and losses on 20M at each of three costs, totaling 85,512 requests. The offline simulation computes counterfactual trajectories for speed. Tests mask all unpurchased answers and check that every method keeps the same allocation. On 10M, every fixed method's eight-rating losses matched the prior study after sorting, to less than 2 × 10⁻¹⁵.

## Reproduce

Run from this directory using Python 3.9, NumPy 1.26, SciPy 1.13 and pytest. The first commands verify the tests and recreate the tables offline from scores. The compressed archives contain only shuffled evaluation losses and counts per policy, budget and person. No movie IDs, ratings or user IDs are included.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
shasum -a 256 -c protocol.sha256
python3 -B -m pytest -q -p no:cacheprovider
python3 -B summary.py
shasum -a 256 -c results.sha256
~~~

For full retraining, place the GroupLens ZIP files ml-20m.zip and ml-32m.zip in ~/.cache/devinterp/ratings_frontier, and ml-10m.zip in ~/.cache/devinterp/ratings. The scripts validate archive hashes and compare refitted outcomes with the archived scores.

~~~sh
python3 -B experiment.py ten
python3 -B experiment.py twenty
python3 -B experiment.py thirtytwo
python3 -B callback_check.py
~~~

The data come from the GroupLens Research Project at the University of Minnesota. See [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/), [20M](https://grouplens.org/datasets/movielens/20m/), [32M](https://grouplens.org/datasets/movielens/32m/) and F. Maxwell Harper and Joseph A. Konstan, 2015, [The MovieLens Datasets, History and Context](https://doi.org/10.1145/2827872), ACM Transactions on Interactive Intelligent Systems 5(4), article 19. Research use only under the respective [10M](https://files.grouplens.org/datasets/movielens/ml-10m-README.html), [20M](https://files.grouplens.org/datasets/movielens/ml-20m-README.html) and [32M terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html). No endorsement is implied.
