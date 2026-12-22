> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Can feedback resolve a three-way tie?

**Posterior-mean recovery increased from 17 to 239 successes in 512 paired trials** at the same deadline of 31,130 whole panels. The difference was 43.36 percentage points with a paired Monte Carlo standard error of 2.19 points. The threshold was a Frobenius error below 0.45 for the entire three-by-three block. [Results](feedback.csv) · Prespecified comparison (`feedback_protocol.json`) · Digest (`feedback_protocol.sha256`)

| Precision allocation | Posterior success | Monte Carlo SE | Asymptotic forecast | Profile crossing | Mean squared error |
|---|---:|---:|---:|---:|---:|
| Fixed identity | 3.32% | 0.79 pp | 2.49% | 3.91% | 0.9591 |
| Repeated feedback | 46.68% | 2.21 pp | 50.00% | 49.80% | 0.3953 |

## Comparison

We used the [three-direction anchor model](README.md) with $p=3$, $D=I_3$, zero anchor scores and $\log N=8192$. This large log precision is a mathematical test of the asymptotics. The [feedback theorem](../feedback/theorem.md) predicts a change from $1/4-1/(\pi\sqrt{2})$ to $1/2$ at the leading center $m=\operatorname{round}(2\times1.9\log N)$. Both policies observe all nine panel entries each round. The per-column row precision has trace three and eigenvalues at least 0.1. The feedback policy can rotate the measurement axes.

The repeated policy (`../feedback/refill.py`) used 924 identity panels, 24,259 panels based on that pilot, then batches of 2,974, 1,487, 743, 372, 186, 93, 46, 23 and 23. Each fresh estimate sets the desired total precision at the end of the next batch. Infeasible requests are contracted toward identity. This occurred in 11.02% of post-pilot batch requests, counting each batch once. Every standard Gaussian batch innovation was shared with the identity schedule. The earlier unpaired study used a different seed. This comparison was specified after seeing those earlier results.

The profile column counts trials in which $m\,s_3(\bar H^{1/2}Y)^2/2>1.9\log N$, using the realized average precision $\bar H$ and precision-weighted mean $Y$. It is a useful diagnostic. Comparing this column with actual posterior success shows a finite-count discrepancy, especially under feedback.

## Integration and checks

We integrated the continuous posterior under the realized Gaussian likelihood. Predictable sensor selection contributes no additional likelihood factor. For left singular frame $U$ and radii $r_i$, let $F=\operatorname{diag}((1+m r_i^2)^{-1})$, $V=UF^{1/2}$ and
$$
 K=I+V^\top(\bar H^{-1}-I)V,\qquad P=V K^{-1}V^\top .
$$
The conditional posterior mean is $Y-\bar H^{-1}P Y$. The log weight adds
$$
 -\frac32\sum_i\log(1+m r_i^2)-\frac32\log\det K
 -\frac m2\operatorname{tr}(Y^\top P Y)
$$
to the ordered radial and angular anchor terms, up to common constants. This form avoids exponentiating the anchor precisions. The feedback integration uses a half-Haar mixture concentrating the other half around the normal of the best rank-two fit in the realized precision. Fixed identity uses the reflection symmetry of the observed singular frame.

The main calculation used $2^{15}$ scrambled Sobol points before ordering rejection. A second independent scramble with $2^{17}$ points on the first 24 pairs changed the posterior means by average Frobenius distances of 0.000087 and 0.00345 for identity and feedback respectively. Maxima were 0.000181 and 0.01868. No checked decisions changed. Tests (`test_three_feedback.py`) compare the matrix formulas with direct predictive covariance inversion, the isotropic quadrature and the weighted rank-two residual.

Both forecast discrepancies were below 0.10, both average refinement changes below 0.035, and the gain exceeded 0.30. All prespecified diagnostic checks passed. The reported standard errors quantify the trial variation conditional on the fixed anchor scores and the chosen quadrature. The refinement subsample cannot exclude integration error elsewhere. Run three_feedback.py (`three_feedback.py`) to regenerate the two rows.
