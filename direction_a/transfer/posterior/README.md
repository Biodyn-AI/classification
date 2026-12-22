> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Do weak-direction queries help on real handwriting?

**The prespecified test did not establish a benefit.** With eight actual images from each of 1,299 held-out writers, feedback recovered their writing style in 474 cases (36.49%). The calibration-selected fixed allocation recovered 462 (35.57%). The change was **+0.92 percentage points**, with a paired 95% writer bootstrap interval from **−1.00 to +2.85 points**. The simpler balanced policy recovered 488 writers. In this experiment a large apparent improvement in the selection criterion on acquired images disappeared when the same allocations were scored on separate images.

Original study plan (`protocol.json`) · [Results and intervals](results.csv) · [Exploratory audit](audit.csv)

## What is real and what is imposed

The images, handwriting variation and differences across data sources come from [Flower Labs' FEMNIST release](https://huggingface.co/datasets/flwrlabs/femnist/blob/df739a2b09df2b5cc1ec93107659b9a9a8566487/README.md), derived from [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19) for the [LEAF benchmark, Caldas et al.](https://arxiv.org/abs/1812.01097). Each query reveals an existing example of a requested digit from a writer. There is no added synthetic noise. The task is predicting the mean characteristics of **other examples from this writer**, a continuous target. No digit classification or training of a neural network is involved.

The request process is an offline replay. The known digit labels identify the two query queues. Within each digit the available order is randomized once, exactly the same for all policies. We observe coverage, the fraction of total possible grayscale ink in the image, and tilt, the ink-weighted correlation of horizontal and vertical pixel position. Centering and symmetric whitening are fit separately for each digit on training writers, using the pooled **within-writer** covariance. The two digit rows and two transformed columns define the $2\times2$ signal. The target is a disjoint four-image average in each row. This is noisy and does not provide an exact latent mean.

The Gaussian observation likelihood and continuous factor prior (`../../multirank/feedback/README.md`) are modeling assumptions here. The prior has the same density as the centered-anchor example from the theory, with a calibrated global scale. The archive has **no physical anchor experiment** at those precisions. This tests the finite-budget behavior of the proposed controller and estimator under misspecification. The asymptotic results assume a sufficiently large budget, suitable full-rank signals and known noise laws. Those conditions are not guaranteed here.

## Splits and frozen decisions

After inspecting file metadata and group counts, before reading pixels or computing outcomes, we recorded the protocol (`protocol.json`) and digest (`protocol.sha256`). Both are local records, without an external timestamp. Among 3,597 distinct writers, 2,931 had at least ten unique nonblank examples of each of digits 0 and 1. Six blank or repeated images were removed within writer-digit groups. All writer IDs were checked to belong to a single HSF collection group.

| Stage | HSF | Eligible writers | Role |
|---|---|---:|---|
| Training | 0, 1, 2 | 1,146 | Centers, within-writer whitening and Gaussian comparator |
| Calibration | 3 | 486 | Prior selection, accuracy margin and fixed allocation |
| Evaluation | 4, 6, 7 | 1,299 | Final paired comparison |

Of the ten images sampled without replacement per digit, six form the request queue and four form the reference. The budget permits eight requests total. Each adaptive policy spends two on each digit, then chooses one more image at a time. The feedback policy estimates the diagonal precision allocation maximizing weakest-direction evidence for the current sample mean $Y$. Writing $G=YY^\top$, the desired fraction of zeros is
\[
  w=\tfrac12\left(1+\frac{G_{22}-G_{11}}{G_{11}+G_{22}+2|G_{12}|}\right).
\]
Use one half at $G=0$. Each new choice brings the next cumulative counts closest to this proportion. Reverse feedback targets $1-w$. The variance policy allocates in proportion to estimated within-row standard deviations, using the square root of the trace of each covariance.

For fixed-count observations the model is $Z=s AC$ with iid standard Gaussian entries in $C$. The operator-norm ball prior on $A$ is weighted by the centered anchor density (`../../two_extra/block_check/block.py`). For each singular radius $r$ the extra factor is
\[
 (1+e^{-L}+r^2)^{-1/2}\prod_{\alpha\in(1,1,.8,.65,.35)}(1+e^{\alpha L}r^2)^{-1/2}.
\]
Here $L=\log N$ is a prior tuning parameter. Given counts $n$, put $V=\operatorname{diag}(1/n)$ and $S=s^2 AA^\top+V$. The likelihood after integrating both right columns is proportional to $\det(S)^{-1}\exp[-\operatorname{tr}(Y^\top S^{-1}Y)/2]$. Average $Y-VS^{-1}Y$ under these continuous posterior weights. The likelihood also applies to adaptive transcripts by predictability of the choices under the working model.

On calibration writers the prior grid (`prior.csv`) selected $L=2,s=4$ by balanced-allocation MSE. The median balanced posterior error fixed the success threshold at Frobenius distance **1.12349**. The fixed policy (`fixed.csv`) selected five zeros and three ones by highest calibration success (50.41%, compared with 50.00% for balance). All decisions were then held fixed.

## Held-out performance

| Queries and estimator | Success | Mean squared Frobenius error | Mean weak score |
|---|---:|---:|---:|
| Fixed 5/3, factor posterior | 35.57% | 2.823 | 1.178 |
| Balanced 4/4, factor posterior | 37.57% | 2.655 | 1.181 |
| Feedback, factor posterior | 36.49% | 2.940 | 1.369 |
| Reverse feedback, factor posterior | 34.64% | 2.796 | 0.906 |
| Variance allocation, factor posterior | 36.87% | 2.769 | 1.031 |
| Balanced, sample mean | 36.41% | 2.821 | 1.181 |
| Balanced, joint Gaussian random effects | 39.26% | 2.501 | 1.181 |

The Gaussian comparator estimates a four-dimensional covariance from the training writers' ten-image means, subtracting $I/10$ and clipping negative eigenvalues to zero. It can use dependence across digits and columns. Its observed gain against the selected fixed factor model was 3.70 points [1.46, 5.93], a secondary result.

The controller chose unequal counts for 70.75% of held-out writers. Its MSE difference relative to the selected fixed allocation was +0.117 [−0.017, +0.263]. Intervals resample writer pairs 4,000 times within HSF and condition on the learned model and sampled collection groups. They do not measure transfer uncertainty to unrelated sources. The calibration choice itself was fragile. The HSF breakdown (`hsf.csv`) shows fixed 5/3 success of 26.34%, 38.77% and 40.31%, all below calibration. The complete [results](results.csv) include every fixed split and paired differences.

## Did the intended mechanism work?

The primary mechanism statistic is $\sigma_{\min}(\operatorname{diag}(\sqrt n)Y)^2/2$. Feedback raised the average score on the queried data. A supplemental plan (`audit_protocol.json`), frozen **after seeing the primary null result**, checks whether that gain transfers. We held the counts fixed and recomputed the same statistic on separate reference images from the writer. We also assigned each writer, in expectation, the counts chosen for another writer in the same HSF group, averaging exactly over all other writers. The bootstrap recomputes these peer averages on each resample.

| Feedback minus balanced | Difference | Descriptive 95% interval |
|---|---:|---:|
| Weak score using query images | +0.188 | [+0.141, +0.238] |
| Weak score using reference images | −0.004 | [−0.027, +0.018] |
| Prediction MSE | +0.285 | [+0.137, +0.459] |

The counts contained some information about the writer. Personalized counts improved the reference score by 0.094 relative to peer counts. Uneven peer counts themselves lost 0.098 against a balanced split, offsetting that improvement. These estimates use noisy, nonlinear reference scores. They cannot identify the exact latent information or establish a causal decomposition. They show why maximizing a statistic on the acquired samples alone can give a misleading assessment. Audit code (`peer_audit.py`) · [All contrasts](audit.csv)

The predeclared threshold diagnostic (`mechanism.csv`) separately imposes $L=2,s=1$ and cuts at the leading asymptotic cost $1.4L=2.8$. On eight balanced requests 148 writers crossed that threshold. Keeping both empirical components instead of truncating to rank one improved held-out squared error by 0.753 within that group, versus 0.102 below the threshold. Only 10.81% of those above it had a posterior mean closer to the full empirical matrix than to its rank-one fit. The small-budget profile score was informative for stratification, yet unreliable as a sharp posterior crossing threshold.

## Reproduction and numerical checks

Quadrature (`handwriting.py`) uses a product Gauss-Legendre grid over the first radius and the ratio of second to first, including the radial Jacobian, and a uniform orientation grid. Increasing order 16/64 angles to 24/128 for all primary pairs changed **zero** success decisions and at most $8.4\times10^{-6}$ in Frobenius norm. Refinement results (`refine.csv`) · Independent Cartesian and Bessel checks (`test_handwriting.py`) · Peer calculation tests (`test_peer.py`)

Run these commands from this folder. The frozen feature archive contains only two summaries per image and the source group, without writer IDs or images. The main and follow-up scripts check input digests.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider
python3 -B replay_digits.py
python3 -B peer_audit.py
~~~

For an independent rebuild of the features first run the command below. It checks the SHA-256 of the public 200.7 MB Parquet file in the user's cache and downloads it if absent. Extraction uses PyArrow and Pillow. Offline replay uses NumPy, with SciPy and pytest for the tests. The checked environment used Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1, PyArrow 12.0.1 and Pillow 11.3.0.

~~~sh
python3 -B replay_digits.py --extract
~~~

A clean temporary run rebuilt the compact features from the pinned source file, passed all nine tests and reproduced all seven tables (75 rows) byte for byte.
