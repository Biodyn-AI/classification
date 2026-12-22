> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Can an asymptotic formula predict an image budget?

**The nominal 80% budget delivered 36.1%, 59.0% and 70.0% recovery as the imposed anchor strength increased.** The count formula broadly tracked the changing scale of the problem. It overstated the confidence available at the prescribed counts. The direct unshrunk sample mean outperformed the factor posterior throughout the main comparison.

This exploratory experiment uses natural observations to test a **count recommendation**, with the query distribution fixed throughout. It reuses the [FEMNIST image summaries](../posterior/README.md) from the earlier writer-level study. It was designed after that study showed collection-group differences. The local plan (`protocol.json`) and digest (`protocol.sha256`) were recorded before forming the new cohorts, estimating their strengths or evaluating any budget. This is a new task on a previously examined archive.

## One panel and one target

The first examples of zero and one are screening records. Within zeros, divide writers by first-image ink coverage. Within ones, divide by first-image tilt. Use the low and high thirds with thresholds estimated solely from training writers. The remaining nine images per digit supply the outcomes. Each new panel costs four response images. It consists of the following two rows.

* Among zeros, draw one image from the high-ink group and one from the low-ink group. Take the difference of their two measured features, ink coverage and tilt.
* Among ones, do the same for high versus low tilt.

Choose a writer uniformly within each group and a response uniformly within writer, independently with replacement. This is genuine image data with no simulated Gaussian noise. Sampling from fixed empirical pools can repeat an image. The budget counts draws, excludes screening, and does not measure the cost of obtaining new writers. The target is the exact finite-archive contrast in these two features across the four evaluation groups. The target census is unavailable to the estimator and the calibration-only planning rules.

The training row contrast covariances are averaged to define a common right-whitening transform. The Gaussian estimator treats the transformed measurements as unit-noise readings, which is an approximation. On evaluation writers the two covariance matrices have eigenvalues ranging from 0.59 to 1.96. Neither the noise law nor the prior is known to satisfy the theory exactly.

| Collection groups | Writers | Role | Smaller singular strength |
|---|---:|---|---:|
| HSF 0, 1, 2 | 1,146 | Thresholds and whitening | 1.383 |
| HSF 3 | 486 | External calibration | 1.379 |
| Random half within HSF 4, 6, 7 | 649 | Matched calibration | 1.506 |
| Remaining HSF 4, 6, 7 | 650 | Evaluation | 1.517 |

The smallest evaluation cell has 146 writers. Writer membership does not cross the train, calibration or evaluation splits. See cohort properties (`cohorts.csv`) and [Flower Labs' FEMNIST release](https://huggingface.co/datasets/flwrlabs/femnist/blob/df739a2b09df2b5cc1ec93107659b9a9a8566487/README.md).

## Prediction

We impose the continuous factor posterior (`../../two_extra/block_check/block.py`) using three artificial strengths of centered anchor evidence. The archive itself provides no such training intervention. The only parameter varied across anchor conditions is the model's prior, indexed by $\log N$. For each calibration estimate $s_2$ we apply the separated-strength expansion of [Theorem 1](../../multirank/theorem.md), rounded up, with unit noise and a second incremental cost $L=1.4\log N$.
\[
 m=\left\lceil2\big[L+\sqrt{2L}\,\Phi^{-1}(0.8)\big]/s_2^2\right\rceil .
\]
This deliberately checks a simple asymptotic rule without correcting for finite strength gaps. The success margin is half the matched calibration strength, 0.753 in transformed Frobenius units, below the independent evaluation strength. Evaluating with the census strength is a **retrospective diagnostic**. Only the two calibration plans can be used without knowing the target.

The estimates in the complete table (`budgets.csv`) use 1,024 random paths through the empirical pools. Each design uses the corresponding prefix of the same paths. Wilson intervals measure Monte Carlo uncertainty conditional on this archive and the fixed splits. They do not measure transport uncertainty or uncertainty in the fitted calibration signal.

## Results

| Imposed log N | Matched-source panel budget | Posterior success | Monte Carlo 95% interval | Direct mean at this count | External plan and result | Hindsight plan and result |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 14 | 36.1% | 33.2–39.1% | 85.5% | 16 / 51.8% | 14 / 36.1% |
| 32 | 47 | 59.0% | 55.9–62.0% | 99.9% | 56 / 85.5% | 46 / 54.1% |
| 128 | 173 | 70.0% | 67.1–72.7% | 100% | 206 / 98.1% | 170 / 63.9% |

The largest matched-source plan achieved **717/1,024**, or 70.02%. This barely met the prespecified broad range of 70% to 90%, by just one successful path. The estimate and the entire conditional Monte Carlo interval are below the intended 80% confidence. No count hit the cap. A planner with access to the exact evaluation strength would still have underestimated the count. The external source estimated a weaker signal and recommended more panels, overshooting the goal at the largest anchor strength.

At the largest anchor strength, the posterior succeeded on 0% of paths at 78 panels, 37.8% at 156 and 99.9% at 234. The direct sample mean succeeded on all 1,024 paths even at 78 panels. The steep increase therefore describes how much evidence this particular prior needs to accept a change. It does not characterize an unavoidable data requirement for estimating these image contrasts.

Possible causes of the confidence shortfall include finite-count effects and unequal empirical noise. The matched-source gap between singular strengths was only 0.44, 0.87 and 1.75 noise standard errors at the respective leading counts. Even the gap assumption behind the simple normal correction is questionable at these budgets. The table leaves those discrepancies visible. This small, conditional test cannot establish the exact asymptotic law on new writers.

## Reproduce

From this directory use Python 3, NumPy, SciPy and pytest. The evaluator (`empirical_budget.py`) verifies the local protocol and feature archive (`../posterior/features.npz`) digests. It imports the earlier Bessel quadrature (`../../two_extra/block_check/block.py`). It requires no network or GPU.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider
python3 -B empirical_budget.py
~~~

The two tests check split separation, empirical moments, training whitening and count calculations. Increasing radial quadrature order from five to nine on the first 32 records in each of 18 cells changed no decisions. The largest checked coordinate change was below 0.000080.

## Does accounting for a near tie help?

We then applied the [existing near-tie correction](../../multirank/crossover/README.md) to the same populations. The follow-up plan (`gap_protocol.json`) was frozen after inspecting the original results. For an 80% target we estimated both strengths on the matched calibration half and used 1,024 **new resampling paths** through the same evaluation archive. The first column below reruns the original formula on these new paths, so the percentages differ slightly from the table above. This is a paired, exploratory comparison. Each cell gives **panels / recovery**.

| Imposed log N | Original expansion | Normal with exact inversion | Near-tie correction | Assume equal strengths |
|---:|---:|---:|---:|---:|
| 8 | 14 / 37.5% | 15 / 46.0% | 18 / 63.7% | 20 / 73.2% |
| 32 | 47 / 55.0% | 48 / 59.4% | 52 / 74.8% | 56 / 84.1% |
| 128 | 173 / 67.4% | 173 / 67.4% | 178 / 76.3% | 188 / 87.8% |

For the last three columns we solve the equation for the standardized evidence statistic directly. If q is the relevant quantile and L the incremental cost, use the ceiling of (q + √(q² + 2L))² / s₂². The normal quantile corresponds to infinite standardized separation. The near-tie quantile uses the measured separation √(2L)(s₁−s₂)/s₂. The equal-strength plan uses zero separation. Only the quantile changes across these three plans. Exact inversion refers to the displayed equation. Its distributional approximation is still asymptotic.

The near-tie formula reduced the distance to 80% relative to the original expansion in all three settings. It bought four or five extra panels, so **this is a calibration comparison at unequal cost**. It still fell short. At the largest setting it reached 76.3% (conditional Wilson interval 73.6% to 78.8%) versus 67.4% for the original formula, a paired gain of 8.89 points with Monte Carlo standard error 0.89 points. The equal-strength rule spent ten more panels and overshot by 7.8 points. It too undershot at the smallest setting. The unshrunk sample mean reached 100% at 173 panels. We have no evidence here of a universal requirement to spend this many panels.

Run the additional script (`gap_check.py`) with the command below. It imports the earlier near-tie quantile function. Two additional tests verify minimal integer inversion, the original forecasts and the tie limit. Refinement changed no checked success decisions. The [complete results](gap.csv) include direct-mean comparisons, conditional intervals and paired standard errors.

~~~sh
python3 -B gap_check.py
~~~
