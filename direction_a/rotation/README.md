> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# One indirect projection versus a spanning pair

The rotating factor model gives a test where two admissible probes can span an unavailable target. At a null target, a single noncollinear probe reduces posterior-draw MSE only as the inverse logarithm of its count. A fixed spanning pair gives inverse-count MSE. At an observationally equivalent nonzero target the same single probe leaves persistent prediction error. The proof gives separate fixed-truth and minimax statements. Model, proof and assumptions (`theory.md`)

## Frozen scaling experiment

Take four jointly measured anchor columns, a fifth test column, and \(N=M^2\) replicates per observed anchor entry. The calibration proxy was at 45 degrees from the target. The held-out proxy was at 67.5 degrees. The spanning pair used the two signed proxy angles, with equal counts. The calculations integrate the posterior for 96 independent Gaussian score vectors using common random numbers across sizes. Counts index exact Gaussian sufficient statistics. Frozen predictions (`predictions.json`) · All scores and risks (`scores.csv`)

| Design | Predicted null draw MSE | Held-out population log-log slope | Held-out median empirical slope |
|---|---|---:|---:|
| Target itself | Order \(1/M\) | −0.9929 | −0.9942 |
| Single indirect projection | Order \(1/\log M\) | −0.0559 | −0.0554 |
| Two indirect projections | Order \(1/M\) | −1.0000 | −1.0000 |

Slopes use the last three held-out sizes. All six fell inside the frozen ranges. The largest relative draw-risk difference on refinement from quadrature order 48 to 80 was \(3.21\times10^{-9}\). An independent one-dimensional integral also checks the rank-one boundary.

For a nonzero fifth column perpendicular to the single probe, the single-probe observations have the same distribution as they have at zero. The true squared target is 0.54627. At \(M=65{,}536\), median posterior-mean squared error was 0.54654 for that probe and 0.0000521 for the balanced pair. The latter's last-three-size slopes were −1.015 for draw MSE and −1.041 for mean-predictor MSE. An independent output-space quadrature integrated the prior angle analytically with a Bessel function. For the cross-checked configurations its largest relative draw discrepancy was \(4.54\times 10^{-9}\). Nonzero protocol (`nonzero_predictions.json`) · Nonzero outcomes (`nonzero.csv`)

## Which sequential policies achieve this?

On 64 independent null datasets, each policy could acquire batches of eight from a menu at +67.5, −67.5 and 90 degrees. Direct acquisition was unavailable. Fixed anchoring used \(N=4096\). For matched comparisons, each policy saw the same noise for its kth batch at a given projection. The primary endpoint was the posterior-draw MSE at 192 experimental observations. The intervals below are pointwise 95% percentile intervals from 10,000 paired whole-dataset resamples. The difference is the prespecified spanning policy minus the comparison policy. Frozen policy definitions (`policy_protocol.json`) · [Every checkpoint](policies.csv)

| Policy | Mean draw MSE | Difference, 95% interval |
|---|---:|---:|
| Alternating spanning pair | 0.04277 | Reference |
| Uniform random | 0.05564 | −0.01287 [−0.02074, −0.00576] |
| Diversity | 0.05691 | −0.01414 [−0.02802, −0.00284] |
| Output-space Fisher log-determinant | 0.04277 | 0.00000 [0, 0] |
| Maximum posterior predictive variance | 0.03815 | +0.00462 [−0.00008, +0.00966] |
| Target susceptibility | 0.03447 | +0.00830 [+0.00285, +0.01434] |
| Full posterior expected target-variance reduction | 0.03826 | +0.00451 [−0.00022, +0.00955] |

Fisher made the same choices as the spanning rule. The susceptibility policy had lower mean draw risk at this null. The theorem supplies a rate and a budget; its geometric sufficient condition gives no empirical advantage over Fisher here. This null-only comparison cannot rank these policies for general signals. All 48 rechecked full-posterior decisions agreed on increasing both the shape and predictive-outcome quadrature resolutions. The largest draw-risk refinement difference in the checked sequential runs was \(1.39\times10^{-7}\), relative.

Run the following in this directory to reproduce the tables. NumPy and SciPy suffice.

```sh
python3 -m unittest test_rotation.py
python3 run.py
python3 nonzero.py
OPENBLAS_NUM_THREADS=1 python3 policies.py
```
