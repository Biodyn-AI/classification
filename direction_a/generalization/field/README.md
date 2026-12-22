> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Field test on an urban air-quality sensor array

Can two adaptively chosen hourly sensor readings predict certified carbon monoxide concentration better than two channels chosen during calibration? Across 3,082 held-out hours in 21 calendar weeks, the mixture policy always requested S2 followed by S1. The calibration winner used S2 and S5. Giving every deployment week equal weight, the mixture increased mean squared error by **15.1%**. Its fixed-pair-minus-mixture MSE difference was **−0.05253**. A paired circular moving-block bootstrap gave **[−0.08923, −0.02098]** with two-week blocks and **[−0.08969, −0.02329]** with four-week blocks. It won four weeks. All three criteria for an acquisition advantage failed. Frozen protocol (`protocol.json`) · Intervals (`intervals.csv`) · Decision criteria (`verdict.json`)

These are retrospective predictions of co-located certified measurements at one site. The scientific endpoint is CO in mg/m³. Reading a channel incurs a cost of one and reveals an archival hourly mean. The array and analyzer operated together. The comparison estimates the value of acquiring different information from a complete-case record. It does not identify the physical effects of changing pollution or sensors. The archive comes from Saverio De Vito, *Air Quality* (2008). See also De Vito, Massera, Piga, Martinotto and Di Francia, *On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario* (2008). [UCI dataset and provenance](https://doi.org/10.24432/C59K5F)

## Held-out results

MSE is in (mg/m³)² and MAE in mg/m³. One-channel and five-channel methods are separate budget references. Before each prediction, all methods receive temperature, humidity and calendar variables.

| Method | Channels | MSE | MAE |
|---|---:|---:|---:|
| Historical mean | 0 | 2.42343 | 1.14359 |
| Free context | 0 | 1.55299 | 0.88654 |
| Nominal S1 | 1 | 0.61488 | 0.53715 |
| Calibrated S2 | 1 | 0.36587 | 0.38091 |
| Calibrated S2+S5 | 2 | 0.34826 | 0.36641 |
| Supervised router | 2 | 0.38035 | 0.39475 |
| Conditional sensor variance | 2 | 0.39507 | 0.40794 |
| Target-directed mixture | 2 | 0.40079 | 0.41490 |
| Gaussian target covariance | 2 | 0.40079 | 0.41490 |
| Nominal S1+S2 | 2 | 0.40079 | 0.41490 |
| Covariance determinant | 2 | 0.60590 | 0.54473 |
| Uniform random pair | 2 | 0.63870 | 0.52595 |
| Full array, outside primary budget | 5 | 0.45693 | 0.44973 |

The fitted mixture, Gaussian target-covariance rule, and nominal pair acquired the same two channels. Conditional sensor variance selected S1 second on 1,502 hours and S3 on 1,580. After S2, the calibrated supervised router selected S1 on 1,062 hours, S3 on 357, S4 on 290 and S5 on 1,373. The full-array predictor also had higher deployment loss than the calibrated pair. Each subset used the model selected on calibration weeks. [All method and stratum scores](summary.csv) · Actions and counts (`acquisitions.csv`) · Subset selection (`subset_calibration.csv`)

## Calendar and subgroup

Of 9,357 valid hourly timestamps, 7,344 had all required measurements. The unfiltered fit split had 3,135 eligible hours. Seven retained calibration weeks contributed 823 hours. The week of 2004-10-11 had 35 eligible hours and the final partial deployment week of 2005-04-04 had 14, both below the minimum of 48 hours. The scheduled gaps began 2004-08-30 and 2004-11-01. The remaining 21 deployment weeks span 2004-11-08 through the week of 2005-03-28. These dates come from the timestamps in the CSV. All calendar weeks and denominators (`coverage.csv`)

The predeclared median absolute S1 deviation, after regressing S1 on S2 and free context, classified nine deployment weeks as departed and twelve as compatible using a calibration threshold of 80.07445 sensor-response units. The fixed pair's advantage in MSE was 0.08706 in departed weeks and 0.02664 in compatible weeks. For fixed-minus-mixture gain the two-week paired intervals were [−0.15137, −0.02367] and [−0.05625, 0.01401], respectively. The subgroup is a sensor-relationship diagnostic, and it is computed only after deployment predictions have been formed. Sensor residuals (`sensor_departure.csv`) · Weekly losses (`weekly.csv`) · Week-by-week gain plot (`weekly_gain.png`)

## Reproduction

The reference environment used Python 3.11.17, NumPy 1.26.4, SciPy 1.15.2, pandas 2.3.3, **scikit-learn 1.5.1**, and Matplotlib 3.11.2. Randomized trees and their predictions can vary by library version. Run from this directory in that environment.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python field.py
python -m unittest -v test_field
python field.py --verify
```

The script reads only the official CSV inside the bundled ZIP. It checks the frozen SHA-256 digests of both the ZIP and protocol before fitting. All predictor and policy choices use fit or calibration data. Deployment prediction accepts only context and sensors, without accepting the analyzer reference. Each deterministic policy is rerun with every unqueried current-hour channel changed to missing. The ten possible random-pair choices receive the same check. The two random-policy loss columns average the ten pair-specific losses analytically, so the per-hour random-policy prediction is intentionally blank. Notebook or API access is unnecessary. Code (`field.py`) · Input archive (`source.zip`) · Invariance checks (`invariance.csv`) · Tests (`test_field.py`)

The frozen protocol specified 5,000 resamples and block lengths of two and four. The implementation uses NumPy seed 61793. All methods, both loss functions, and both strata share the same resampled week blocks at each length. Stratum summaries retain only sampled weeks in the named stratum and normalize by their count. Individual hours receive equal weight within each week. For reproducibility, pair and feature ordering follows S1 through S5, and calendar/weather features precede measured channels. The mixture standardizes residuals by fit-split population standard deviations after standardized ridge on free context. Gaussian target covariance uses 0.04 diagonal regularization. Global covariance diversity uses the empirical standardized sensor covariance. The router is one multi-output regressor of the four candidate squared errors.

Every output can be recomputed locally on one CPU. The compressed hourly table contains timestamps, references, actions, predictions, and losses for all 13 policies. The separate ten-pair prediction table permits recomputation of exact random-policy losses. The SHA-256 manifest records the distributed outputs. Hourly records (`hours.csv.gz`) · All potential pair predictions (`pair_predictions.csv.gz`) · Output hashes (`outputs.sha256`)
