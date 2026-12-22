# A rank-factor posterior on archived response scores

The target-aware selector failed the exploratory transfer criterion. After 16 queries its posterior-mean squared error was **0.7492**, compared with **0.7213** for Fisher selection using the same predictor. The paired target-aware minus Fisher difference was +0.0279, with a 95% whole-combination bootstrap interval from −0.0218 to +0.0876. The target-aware predictor improved on its zero-query additive baseline, but all three policy comparisons allowed a reversal.

This follow-up uses two standardized expression scores from training singles in the same K562 panel as the initial archive pilot. The earlier 256-transcript results were already known. Before computing these two-score outcomes, the model, score transformation, allocation, policies and uncertainty calculation were fixed in `protocol.md`. Test outcomes comprised 42 untouched combinations measured in each of four held-out technical libraries. [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6746554/)

## Which experiments helped prediction

All four selectors used a 16-feature interaction representation constructed from training singles and an equal-cost pool of 84 candidate pairs. The numbers below are standardized two-score MSE. They use a different unit from the initial pilot's transcript-wise MSE.

| Selector | Factor, 0 queries | Factor, 4 | Factor, 8 | Factor, 16 | Ordinary ridge, 16 | Additive |
|---|---:|---:|---:|---:|---:|---:|
| Target-aware | 0.7776 | 0.7896 | 0.7648 | 0.7492 | 0.7682 | 0.7776 |
| Posterior variance | 0.7776 | 0.8037 | 0.7962 | 0.7596 | 0.8049 | 0.7776 |
| Fisher/log-determinant | 0.7776 | 0.8037 | 0.7962 | 0.7213 | 0.7413 | 0.7776 |
| Random, mean of 32 paths | 0.7776 | 0.7838 | 0.7729 | 0.7623 | 0.7924 | 0.7776 |

At budget 16 the paired difference versus posterior variance was −0.0104 [−0.0679, +0.0461]. The difference versus random was −0.0130 [−0.1035, +0.0739]. Omitting any one held-out library preserved the observed signs in all three comparisons. Technical replicate libraries and overlapping constituent genes constrain interpretation of the pairs bootstrap. `scores.csv` reports every predictor, budget and output axis. `group_scores.npz` contains all squared errors, with axes policy, budget, predictor, test combination, technical library and output PC.

## What the posterior selector used

After subtracting the additive baseline, the model is `Y = X Bᵀ + noise`, with two standardized outputs, unit Gaussian noise, and `B = Q diag(1,s) Vᵀ`. The uniform rotation, uniform shape `s` on [0,1], and Gaussian coefficient matrix define a prior with a rank-loss boundary at zero. For a fixed rotation, each rotated output is an ordinary Gaussian regression with coefficient variance 1 or `s²`. We integrate its coefficient posterior analytically, weight each angle and shape by its marginal likelihood, and combine conditional covariances with the covariance of the conditional means. This uses both parts of the posterior uncertainty.

The target-aware criterion sums expected reductions in test-score variance under the best **linear** update from a new pair. The subsequent response updates the full mixture posterior. The distinction matters because an exact nonlinear one-step value-of-information rule might select other pairs. Fisher selection uses the ordinary ridge design covariance. The other variance baseline uses the rank-factor posterior itself. No model uses a held-out expression value for selection.

Doubling the angle and shape resolutions from 32 × 16 to 64 × 32 yielded the same three deterministic paths and a largest final-MSE change of 1.8 × 10⁻¹². Three tests independently check the empty-data prior, both posterior moments against direct dense Gaussian calculations under the same quadrature, and the acquisition score against a dense one-step covariance update. Run the checks and reproduce the tables from this directory using the existing numeric panel in the sibling `archive` directory.

```sh
shasum -a 256 -c protocol.sha256
python3 -m unittest test_rank.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 experiment.py
```

The model genuinely integrates over a rank-changing factor. The experiment measures exploratory transfer to this finite archive and its working Gaussian likelihood. The theoretical null-target sample-complexity rates were derived for different operators and priors. No prediction about a larger adaptation run follows from these comparisons.
