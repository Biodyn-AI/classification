# What projected SGD predicts at the missing entry

The experiment crosses two observation counts (64 and 256 per observed entry), two experimental budgets (16 and 64), direct and orthogonal probes, two initialization scales, and two truths. There are 32 independent dataset blocks with Gaussian sufficient statistics. Within a block, the comparisons share standardized noise, randomized group schedules, and initialization draws. The first truth has every entry zero. The second differs only at the target, where the entry equals one. Both are representable, and orthogonal-only data have exactly the same law across the two truths. The paired evaluation, numerical predictions, seeds, and optimizer settings were saved in `design.json` and its SHA-256 digest before running the experiment.

Each step samples one of seven measured entry groups at random, evaluates its analytic gradient against the group's empirical mean, and weights by seven times its share of all responses. The expected update before projection is the negative gradient of the full average Gaussian negative log likelihood. The row coordinates are projected onto their parameter domains. All column coordinates are free. The rotation is absorbed into the isotropic column coordinates. The optimizer uses no additional prior penalty. The initialization scales 0.12 and 0.60 apply to the column coordinates and the two lower row-factor coordinates before projection. The upper row scale starts at 1.5. We use a step size of 0.16 and save the 3,500- and 17,500-step fits. This group-sampled implementation uses sufficient statistics, so it has no within-group label sampling noise.

## Held-out outcomes

- At both checkpoints every orthogonal-probe target prediction agreed exactly across the two truths. At truth one, final direct-probe mean squared error across configurations ranged from 0.0122 to 0.0671. Orthogonal-probe error ranged from 0.9354 to 0.9942. Every pointwise paired bootstrap interval for the improvement favored direct acquisition. These numbers characterize a trained point predictor.
- The larger initialization increased the median absolute unmeasured null prediction in all four sample-size cells. For example, at `N=64, M=16`, it increased from 0.0307 to 0.1035. At `N=256, M=64`, it increased from 0.0234 to 0.0593. A zero prediction can score well at the null while missing a behavior that orthogonal data leave unidentified.
- The model can interpolate all seven group means (take `q=0`, `a=1`, then solve for the observed column coordinates). The diagnostic uses the maximum absolute group-mean residual in standard-error units. At `N=256, M=16`, scale 0.60, only 16 of 32 final orthogonal fits cleared the 0.1 threshold. In that cell the nonzero-direct mean squared error fell from 0.2581 to 0.0671 between checkpoints. The finite-time results retain these incomplete fits. They do not estimate an asymptotic training law.

`runs.csv` contains every trained prediction, squared error, and training diagnostic. `summary.csv` includes paired mean differences, pointwise 95% percentile intervals from 4,000 resamples of whole dataset blocks, and fit fractions. `test_optimizer.py` differentiates each of the seven measurement groups numerically to check the implemented gradient. Run the following from the repository root using Python and NumPy.

```sh
shasum -a 256 -c direction_a/optimizer/design.sha256
python3 -m unittest discover -s direction_a/optimizer -p 'test_optimizer.py'
python3 direction_a/optimizer/experiment.py
python3 direction_a/optimizer/summarize.py
```
