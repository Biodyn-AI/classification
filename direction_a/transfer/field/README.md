> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Do extra readings of the weaker motion pattern improve future predictions?

**The predeclared test failed.** At 12 equal-cost motion windows, the adaptive controller improved its own measure of weak-direction evidence but predicted the later phone gyroscope readings less accurately than balanced acquisition. Recovery fell from **39.55% to 35.80%**. The participant-paired difference was **−3.76 percentage points**, with a 95% bootstrap interval of **[−7.00, −0.46]** points. Standardized MSE per coordinate rose from 1.230 to 1.591.

## What was measured

We used [Gary Weiss, WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (2019), UCI](https://doi.org/10.24432/C5HK59), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [collection description](https://archive.ics.uci.edu/ml/machine-learning-databases/00507/WISDM-dataset-description.pdf) lists 51 participants, 18 labeled tasks and nominal 20 Hz sampling. Each participant contributes one sequence per recorded task and sensor if available. Our derived arrays and tables aggregate, transform and split the original measurements. No identities are inferred.

One query buys the next unused 64 three-axis readings of a chosen activity. It returns two real features, log spectral energies in FFT bins 1–5 and 6–32. Both bands sum power across axes. A pair of activities gives a two-row, two-column matrix. Each decision allocates one recording to one row. The goal is to forecast the same participant's later mean profile for both activities. This is a retrospective simulation of choosing which *archived* blocks to pay to reveal. It assumes equal cost in raw samples, known task labels and a fixed ordering within activity. It makes no claim that asking people to repeat tasks causally changes or preserves their motion.

Within an activity, we retain finite records with strictly increasing timestamps in file order. The first 16 nonoverlapping blocks are available for purchase. The next two remain unused. The subsequent eight supply the reference. Eligibility requires 26 complete blocks in both tasks. This conditions the target population on recording completeness. It does not expose future feature values to the policy. There are no synthetic observations.

The nine disjoint task pairs were set before feature extraction.

| Codes | Activities | Codes | Activities | Codes | Activities |
|---|---|---|---|---|---|
| AC | Walking, stairs | BP | Jogging, dribbling | GR | Brushing teeth, clapping |
| HK | Eating soup, drinking | MO | Kicking, playing catch | QS | Writing, folding clothes |
| FJ | Typing, eating pasta | IL | Chips, sandwich | DE | Sitting, standing |

People were randomly partitioned into 14 training, 10 calibration and 27 test participants, disjoint across every pair. The primary phone gyroscope panel retained **239 eligible test person-pairs** across all 27 test participants. Eligibility (`coverage.csv`) · Local protocol (`protocol.json`) · Additional diagnostics (`diagnostics.json`)

## Posterior and acquisition

For each pair we centered each coordinate on its training mean and divided by its root mean within-person sample variance, with a 0.001 scale floor. Training subjects contribute complete 26-block mean profiles. Person $s$ has model profile $A C_s$, with a common real $2\times2$ factor $A$ uniform on the operator-norm ball of radius four and independent standard Gaussian entries in $C_s$. The assumed observation noise per normalized block is independent standard Gaussian. This is a working likelihood on the recorded features.

Conditional on $S=AA^\top$, a training profile contributes two columns of covariance $S+I/26$. We integrate their likelihood and a new participant's observed prefixes over the continuous prior. With $N=\operatorname{diag}(n_1,n_2)$ the query counts, the conditional posterior covariance per column is $V=(S^{-1}+N)^{-1}$ and the mean is $V N Y$ for observed prefix means $Y$. This also handles a completely unobserved row. Periodic angular integration and ordered singular-radius quadrature then yield the posterior mean and total row variances. We use 24 Gauss-Legendre points in each radial coordinate and 64 angles, with a 48 by 48 by 128 refinement. See the implementation (`field.py`) and independent Gaussian and Cartesian tests (`test_wisdm.py`).

Feedback begins with two windows per row. Given observed standardized row means $a,b$, the [diagonal design rule](../../multirank/feedback/menu.md) targets the first-row fraction

$$
 f=\frac{\|b\|^2+|a^\top b|}{\|a\|^2+\|b\|^2+2|a^\top b|}.
$$

Buy the next window bringing the cumulative counts closest to this target. Recompute it after every query. This rule maximizes the continuous, fitted, weakest squared singular value under diagonal precision. No task rotation is allowed. The posterior variance control instead takes the row with larger posterior variance summed over its two coordinates. The reverse control targets $1-f$. All three have identical pilot costs. The offline implementation can enumerate hypothetical counts, but the adaptive policy reads only means or variances at its own revealed prefixes. An explicit test changes unread observations and checks that the controller's decisions stay unchanged.

Balanced splits each budget equally. The calibrated fixed policies exhaustively compare every possible count with the same posterior on calibration participants. They choose either one count per pair or one common count. Random is the exact expectation over independent fair row selections. A separate empirical baseline simply averages balanced raw standardized readings. The zero predictor uses the training means without test adaptation. Calibration decisions (`calibration.csv`)

## Primary results

Success requires normalized Frobenius error at or below 1.27094, the pooled median error on calibration subjects for balanced sampling at 12 queries. This cutoff was then held fixed. Entries average eligible pairs within a person, then give each person equal weight. Intervals use 20,000 paired participant bootstrap draws. They condition on these training and calibration splits.

| Policy | Success at 4 | At 8 | At 12 | At 16 | MSE at 12 |
|---|---:|---:|---:|---:|---:|
| Weak-direction feedback | 19.61% | 28.23% | 35.80% | 41.61% | 1.591 |
| Balanced | 19.61% | 32.98% | 39.55% | 44.08% | 1.230 |
| Pair-calibrated fixed | 20.49% | 34.80% | 39.33% | 42.98% | 1.090 |
| Pooled fixed | 21.02% | 32.98% | 39.55% | 43.77% | 1.230 |
| Posterior variance | 19.61% | 32.11% | 39.55% | 44.08% | 1.227 |
| Random | 19.77% | 29.09% | 37.60% | 43.18% | 1.308 |
| Reverse | 19.61% | 28.23% | 34.87% | 38.68% | 1.346 |
| Balanced empirical mean | 16.32% | 32.69% | 36.21% | 44.26% | 1.301 |
| Training means alone | 7.46% | 7.46% | 7.46% | 7.46% | 4.095 |

The primary criterion required at least a three-point gain over balanced, and positive lower endpoints against balanced, pair-calibrated fixed, pooled fixed and posterior variance. The minimum lower endpoint was −9.05 points. Against pair-calibrated fixed the recovery difference was −3.53 points [−9.05, 2.28]. The data support measuring something rather than relying solely on population means. They do not support prioritizing weaker directions for this forecasting loss. Refinement changed no decisions among **717** final estimates at the primary budget across feedback, balanced and pair-calibrated fixed. The largest prediction change was 0.00035 in normalized Frobenius norm. Refinement held policy choices fixed.

Decision checks (`checks.csv`) · [All scores, intervals and baselines](scores.csv) · Per-pair scores (`pairs.csv`) · Participant-pair decisions and losses (`outcomes.csv`) · Refinement (`refinement.csv`)

## Two other channels and a check of the proposed mechanism

The replication plan (`replication.json`) was fixed after examining phone gyro outcomes but before examining the alternative measurements. The two other channels for which we had all 51 source files were run unchanged. They use the same participants and activities, so these are **correlated robustness checks**. Each channel recalibrates its training scaling, fixed designs and error threshold on the original person split. Never pool them as 81 people.

| Sensor | Eligible test pairs | Calibrated cutoff | Feedback recovery | Balanced recovery | Difference in points, 95% interval | Feedback / balanced MSE |
|---|---:|---:|---:|---:|---:|---:|
| [Phone gyro](scores.csv) | 239 | 1.271 | 35.80% | 39.55% | −3.76 [−7.00, −0.46] | 1.591 / 1.230 |
| Phone acceleration (`phone_accel/scores.csv`) | 240 | 1.406 | 40.94% | 44.52% | −3.58 [−7.57, 0.41] | 1.898 / 1.318 |
| Watch gyro (`watch_gyro/scores.csv`) | 239 | 1.081 | 35.28% | 39.04% | −3.76 [−8.33, 0.77] | 0.887 / 0.786 |

All comparisons above use 12 queries. The posterior mean was less accurate by MSE on each channel. Its paired excess MSE over balanced was 0.361 [0.187, 0.562], 0.580 [0.245, 1.032] and 0.101 [0.030, 0.182], respectively. Neither additional channel had refinement flips.

The extra mechanism analysis (`evidence.json`) asks whether the acquired profile appears more informative under the policy's own criterion, and whether the same allocations still look better when scored on the eight untouched blocks per activity. For each realized diagonal count matrix $N$ we evaluate $\sigma_{\min}(N^{1/2}Y)^2/2$ with the acquired row averages. Holding $N$ fixed, we then substitute the held-out profile for $Y$. The latter is a diagnostic only. Its values do not inform data acquisition or predictions. The two sets of means differ in their noise and temporal coverage. Compare each policy with balanced within a column.

| Sensor | Feedback gain in acquired score | Gain when rescored on held-out means |
|---|---:|---:|
| [Phone gyro](evidence.csv) | +0.097 [0.026, 0.176] | −0.006 [−0.076, 0.062] |
| Phone acceleration (`phone_accel/evidence.csv`) | +0.252 [0.150, 0.350] | −0.053 [−0.159, 0.041] |
| Watch gyro (`watch_gyro/evidence.csv`) | +0.142 [0.035, 0.304] | +0.044 [0.010, 0.088] |

Feedback altered the balanced count in about 87–89% of cases after participant averaging. The positive acquired advantage did not clearly transfer to the future profiles on either phone channel. On the watch, a small positive difference persisted even though recovery was worse. Optimizing fitted weak evidence is insufficient to guarantee a useful forecast. Scoring code (`evidence.py`) · Per-person primary scores (`person_evidence.csv`)

These measurements do not check the theorem's asymptotic constants. The model learns a shared factor from naturally varying complete people. It has no imposed diverging anchor cost and no designed repeated singular values. The test target is a noisy later average, the observations may drift or be autocorrelated, and sensor noise need not be Gaussian. Neither the repeated-measurement assumptions nor the high-accuracy tolerance condition is assured. This test directly checks the transfer of the allocation rule to a small, real, matched-budget decision in that setting.

## Reproduction

The feature arrays are included under the original [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license, with transformations and attribution above. Each NPZ is indexed by the two activity codes and holds participant × activity × block × frequency band, participant order 1600–1650. The archive is unnecessary for offline replay. Run from this directory using Python 3.9.6, NumPy 1.26.4, pandas 2.3.3 and pytest 8.4.2.
 
```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider test_wisdm.py
python3 -B field.py
python3 -B field.py --panel phone_accel
python3 -B field.py --panel watch_gyro
python3 -B evidence.py
shasum -a 256 -c replay.sha256
```

These commands regenerate the CSVs in place. The hash comparison checks exact files on this platform. Different linear algebra libraries can change the last digits. In a separate temporary directory, all seven primary study tables and the feature array reproduced byte-for-byte from the 51 original files. The eight focused tests include Gaussian posterior comparisons, raw FFT features and unread-window isolation. Protocol digests record local state, without external registration.

To rebuild from raw data, download the [inner WISDM archive](https://archive.ics.uci.edu/ml/machine-learning-databases/00507/wisdm-dataset.zip) or extract wisdm-dataset.zip from the [UCI download](https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip). Append `--archive /path/to/wisdm-dataset.zip` to each field.py call. The code checks every used file against the corresponding raw.sha256 before parsing.

Both original downloads terminated before the end of the full archive. All 153 required members were complete in the inner download. We extracted only complete matching ZIP records after checking compressed boundaries, uncompressed length and CRC, and built a temporary ZIP of those members. All 51 primary files matched independently between the inner archive and the partial outer download. The watch accelerometer channel had incomplete source coverage and was omitted from the follow-up. No missing files were simulated.
