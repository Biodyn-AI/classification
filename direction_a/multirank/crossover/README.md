> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# The confidence correction when two components nearly tie

The same geometric cost can yield different confidence budgets even when two changes have the same weaker singular value. The relevant comparison scales the gap between strengths by the noise in a panel average at the leading count. A gap of **half a standard error** gave **75.0%** recovery at the conventional fixed-gap 90% budget in the largest conditional experiment. Using the local-gap quantile gave **88.3%**. The smooth crossover below covers the earlier exact-tie and separated-strength limits, the intermediate range, and two regimes in which early stopping leaves the same expansion. Numerical results (`results.csv`) · General loose-tolerance law (`loose.md`) · [Early-stopping simulation](stopping.md)

## Setup and result

Use the [two-direction anchor model and its prior bounds](../../two_extra/theorem.md). There are two spare directions. The missing lower block has fixed dimensions $p\times K$, both at least two. Work in coordinates centered at its observational baseline. Conditional on the truth, each full panel measures every entry with independent Gaussian noise of variance $\sigma^2$, independently of past data and anchors. Write $\ell_1,\ell_2$ for the successive log costs of one and then two macroscopic directions, with $\ell_2\to\infty$ and $\ell_2=O(\log n_0)$ for the spanning-anchor precision $n_0$. Fix $s,\sigma>0$ and orthonormal two-frames $U,V$. For each anchor experiment take the fixed truth
\[
 D_N=U\operatorname{diag}(s+g_N,s)V^\top,\qquad
 0\le g_N=O(1).
\]
The gap $g_N$ stays the same for every possible experimental count at a given $N$. Put
\[
 K_s=\frac{s^2}{2\sigma^2},\qquad m_0=\frac{\ell_2}{K_s},\qquad
 \tau_N=\frac{\sqrt{m_0}}{\sigma}g_N=\frac{\sqrt{2\ell_2}}{s}g_N,\qquad
 x_m=\frac{mK_s-\ell_2}{\sqrt{2mK_s}}.
\]
Let $\widehat D_m$ be the actual posterior mean of the centered block. Define
\[
 F_\tau(x)=\Pr\!\left\{x+\lambda_{\min}
      \left(H+\operatorname{diag}(\tau,0)\right)>0\right\},
 \qquad H=\tfrac12(G+G^\top),
 \tag{1}
\]
where $G$ is $2\times2$ with iid standard Gaussian entries. Set $F_\infty=\Phi$. Uniformly for bounded $x_m$ and bounded nonnegative physical gaps, for any fixed $0<h<s$,
\[
 \Pr_{D_N}(\|\widehat D_m-D_N\|_F<h)
       = F_{\tau_N}(x_m)+o(1),\qquad
 E_{D_N}\|\widehat D_m-D_N\|_F^2
       = s^2[1-F_{\tau_N}(x_m)]+o(1).
 \tag{2}
\]
At either finite $\tau_N\to\tau$ or a diverging gap in noise units these formulas average over both stages. For $\ell_1\to\infty$ and fixed $0<\delta<1$, the **minimum over deterministic counts** for success at least $1-\delta$, or MSE at most $\delta s^2$, satisfies
\[
 m_\delta = m_0+\frac{\sqrt{2\ell_2}}{K_s} F_{\tau_N}^{-1}(1-\delta)
                  +o(\sqrt{\ell_2}).
 \tag{3}
\]
Here and below the limiting claims apply to the specified shrinking anchor posterior. The count calculation uses a proposed change, including the gap. A pilot that estimates the physical gap with error comparable to the panel noise may have a nonvanishing effect on the correction.

For any finite $\tau$, set $a=\tau/\sqrt2$. Diagonalizing the $2\times2$ matrix in (1) shows its smaller eigenvalue is
\[
 (Z_0+a-\sqrt{(Z_1+a)^2+Z_2^2})/\sqrt2
\]
for three independent standard normals. Integrating out $Z_0$ gives
\[
 F_\tau(x)=\int_0^\infty \Phi(\sqrt2 x+a-r)
  r\, e^{-(r-a)^2/2}\, I_{0e}(ar)\,dr ,
\]
where $I_{0e}(z)=e^{-z}I_0(z)$ for $z\ge0$. At zero gap this reduces to $\Phi(\sqrt2 x)-2^{-1/2}e^{-x^2/2}\Phi(x)$. The function increases strictly in $x$ and in $\tau$ for finite arguments, converging to $\Phi(x)$ as $\tau\to\infty$. To see strictness in $\tau$, hold $Z_1,Z_2$ fixed. The derivative of $a-\sqrt{(Z_1+a)^2+Z_2^2}$ is strictly positive almost surely. Its limit is $-Z_1$. Averaging over the independent continuous $Z_0$ proves the assertion. Consequently the exact-tie quantile is conservative across the entire range when only a lower bound on $s$ and no gap information are available, subject to the same fixed-dimensional uniformity conditions.

## Proof of the interpolation

It suffices to take arbitrary subsequences with $x_m\to x$ and $\tau_N\to\tau\in[0,\infty]$. In the central window $m/m_0\to1$. Let $Y_m=D_N+\epsilon G_m$ denote the sample average, with $\epsilon=\sigma/\sqrt m$ and $G_m$ rectangular standard Gaussian. Let $b_1\ge b_2$ be the two largest singular values of $Y_m$ and $Q_m$ the best rank-one approximation. Put $L_m(B)=\exp[-m\|Y_m-B\|_F^2/(2\sigma^2)]$.

For finite $\tau$, $g_N/\epsilon=\tau_N\sqrt{m/m_0}\to\tau$. On the two-dimensional signal subspace the first-order perturbation of $Y_mY_m^\top$ about $s^2UU^\top$ is $2s\epsilon$ times
\[
 H_m+\operatorname{diag}(g_N/\epsilon,0),\qquad
 H_m=\operatorname{sym}(U^\top G_m V).
\]
Eliminating the complementary block changes the restricted eigenvalue equation by $O_P(\epsilon^2)$ because the gap to the zero eigenvalues is fixed. The two singular values equal $s$ plus $\epsilon$ times the two ordered eigenvalues of this displayed matrix, up to $O_P(\epsilon^2)$. In particular $\sqrt m(b_1-b_2)$ converges to a strictly positive random variable. On the lower side the selected dyad converges jointly with the crossing to $sUvv^\top V^\top$, where $v$ spans the top eigenline of the shifted matrix in (1). For $\tau>0$ its orientation can depend on the crossing.

For $\tau=\infty$ one can still have $g_N\downarrow0$. The squared-singular-value gap is at least $2sg_N$. In the basis for the weaker direction and its complement, the perturbation of the squared Gram matrix has norm $O_P(\epsilon)$. With probability tending to one the resolvent of the complementary block at the perturbed weaker eigenvalue has norm $O(1+1/g_N)$. The off-diagonal blocks are $O_P(\epsilon)$, so their Schur-complement correction is $O_P(\epsilon^2(1+1/g_N))=o_P(\epsilon)$. Thus $b_2=s+\epsilon(H_m)_{22}+o_P(\epsilon)$ and $b_1-b_2=g_N+O_P(\epsilon)$. This calculation extends the usual fixed-matrix singular-value perturbation by keeping the deterministic drift on the noise scale. [Eaton and Tyler (1994)](https://doi.org/10.1006/jmva.1994.1041)

The other singular values are $O_P(\epsilon)$. Therefore the log likelihood at truth relative to the best rank-one fit,
\[
 S_m=\log[L_m(D_N)/L_m(Q_m)],
\]
satisfies $(S_m-mK_s)/\sqrt{2mK_s}\Rightarrow \lambda_{\min}(H+\operatorname{diag}(\tau,0))$ for finite $\tau$, with standard normal limit for $\tau=\infty$. The limits have continuous densities. The rank-one and rank-two local balls of radius $m^{-2}$ around $Q_m$ and $D_N$ have respective anchor masses at least $e^{-\ell_1}m^{-C}$ and $e^{-\ell_1-\ell_2}m^{-C}$, uniformly on compact sets with their nonzero singular values bounded below. The upper bounds, also weighted by $1+\|B\|_F$, are $e^{-\ell_1}m^C$ outside the zero ball and $e^{-\ell_1-\ell_2}m^C$ outside the tube $\sigma_2(B)\le m^{-2}$. These follow from the same angular caps, Gaussian coefficient balls, and high moments as in the [two-cost proof](../../two_extra/theorem.md). Higher moments of the leading direction times powers of the smaller one are bounded by the same costs under the stated prior. Hölder separation gives $\ell_2-\ell_1\ge c\ell_2-O(1)$ for fixed anchor count, as proved in the [equal-strength calculation](../../two_extra/ties.md).

The zero ball loses to $Q_m$ by order $\ell_2$ in the central window since $m b_1^2/(2\sigma^2)\ge mK_s-O_P(\sqrt m)$. Outside a band $\log m\ll w_m\ll\sqrt m$ around $S_m=\ell_2$, the favored local ball dominates the competing layer. Above that band, outside the tube, fixed distance from $D_N$ has exponentially smaller likelihood than at truth. Below it, every rank-one $C$ satisfies
\[
 \|Y_m-C\|_F^2-\|Y_m-Q_m\|_F^2
 \ge \frac{b_1-b_2}{b_1}\|C-Q_m\|_F^2 .
\]
This follows by expanding the singular dyads, as in the [exact-tie argument](../../two_extra/ties.md). A tube point lies within $O(m^{-2})$ of such a $C$. Since $m(b_1-b_2)/\log m\to_P\infty$, fixed distance from $Q_m$ loses more than the logarithmic terms. The posterior mean approaches $Q_m$ or $D_N$ according to the crossing. The low endpoint lies at distance $s+o_P(1)$ from truth, by continuity of the best approximation error and $\|Y_m-D_N\|_F=o_P(1)$. The Gaussian conditional update bounds fourth moments uniformly as in the companion proof (`../../two_extra/geometry.md`), which gives the MSE formula.

For diverging counts with $x_m\to-\infty$, pass to a subsequence based on the **actual** scaled gap $g_N\sqrt m/\sigma$. The two perturbation arguments still apply, so the off-tube mass loses. The mean approaches the segment $[0,Q_m]$ and every point of that segment is at distance at least $s$ from $D_N$ since its rank is at most one. For bounded counts the diverging first cost forces the baseline. This excludes all earlier subsequences. Equation (3) follows by perturbing the proposed count by $\pm\eta\sqrt{\ell_2}$ and using strict monotonicity of the limiting cdf. The same subsequence proof gives the stated uniformity, without imposing monotonicity of the finite-count success curve.

## When stopping before the deadline preserves the confidence budget

For any hard deadline $m$ in the central window, the optimal probability over all stopping times $i\le m$ is also (2) if $\ell_1\to\infty$ and either

- $h\le s/\sqrt2$, or
- $\liminf\ell_1/\ell_2>0$ and $h<s$.

Under either condition (3) remains the minimum **available** confidence budget. This statement concerns the specified direct Gaussian panels and their posterior mean.

For a proof couple all prefixes to the full observations. For $S_i=\inf_{\operatorname{rank}(C)\le1}\log[L_i(D_N)/L_i(C)]$, the improvement at any earlier time over the terminal score is bounded by the unrestricted likelihood gain on the suffix:
\[
 S_i-S_m\le\sup_C\log\frac{L_{i+1:m}(C)}{L_{i+1:m}(D_N)}
 =\frac{\|\sum_{j=i+1}^m G_j\|_F^2}{2(m-i)}\quad (i<m).
\]
Here $G_j$ denote the individual independent standardized errors. A Gaussian union bound gives $O_P(\log m)$ simultaneously, also for the unrestricted prefix gains. On $S_m\le\ell_2-w_m$ all prefix integrals outside their rank-one tubes are negligible against the corresponding rank-one local lower bounds. For large prefixes the tube width is $i^{-2}$ and the radius of the lower ball can also be $i^{-2}$. The sample means are uniformly close to their truths after any diverging first look, by the Gaussian strong law. A small fixed $c>0$ makes the mean uniformly near zero for $i\le c\ell_1$. Indeed the maximum unrestricted log likelihood gain over zero up to that count is at most $c\ell_1\sup_N\|D_N\|^2/(2\sigma^2)+o_P(\ell_1)$ by maximal Gaussian bounds, and the prior's high moments bound mass and first moment outside a ball of radius $\ell_1^{-2}$ by $e^{-\ell_1}\ell_1^{O(1)}$. This argument includes zero readings.

If $h<s/\sqrt2$, restrict to any converging subsequence of physical gaps. For the later prefixes uniform continuity and coercivity of squared distance force concentration near the set of best rank-one approximants to the limiting truth, possibly mixed with zero. Indeed outside a fixed neighborhood of this compact set the tube likelihood loses $e^{-c' i}$, which beats the powers of $i$ uniformly for $i\ge c\ell_1$. With a positive limiting gap the segment stays at distance at least $s$. At a tie, the convex hull including zero consists of matrices $sU P V^\top$ with $P$ positive semidefinite and $\operatorname{tr}P\le1$. Their distances from $sUV^\top$ are at least $s/\sqrt2$, by Cauchy–Schwarz on the trace. Uniformly small tail mass weighted by the norm justifies the convex-hull statement for means.

At $h=s/\sqrt2$ the boundary proof (`boundary.md`) bounds favorable score areas via the posterior covariance identity. It rules out all successful low-side prefixes even in this equality case.

For the second condition the later prefixes have $i/m_0$ in a compact interval bounded away from zero. When $\tau_N$ is bounded, couple the rescaled Gaussian partial sums to samples of a standard matrix Brownian motion $W(t)$ at grid times $t=i/m_0$. The uniform version of the two-dimensional perturbation calculation gives
\[
 \frac{\sqrt{m_0}}{\sigma}(b_{1,i}-b_{2,i})
 =\operatorname{gap}\{\operatorname{sym}(U^\top W(t)V)/t+
                  \operatorname{diag}(\tau_N,0)\}+o_P(1).
\]
Along a subsequence $\tau_N\to\tau$, the traceless coordinates after multiplication by $t$ form a nondegenerate planar Brownian motion with deterministic linear drift. On a compact interval bounded away from time zero this process almost surely avoids the origin. For zero drift, stop the harmonic function $\log\|x\|$ between circles of radii $\rho$ and $R$ starting away from the origin. The inner hitting probability tends to zero as $\rho\downarrow0$, and $R$ can then grow. A constant drift has an absolutely continuous law over finite time by the positive Gaussian exponential density. Continuity now gives a strictly positive pathwise minimum gap on the compact interval. For $\tau_N\to\infty$ the deterministic gap dominates uniformly by Weyl's bound. Thus the displayed rank-one curvature estimate forces every late mean near its own segment $[0,Q_i]$, with distance at least $s-o_P(1)$ from truth. No stop succeeds on the terminal low side except with vanishing probability. The full count attains (2), and available-budget monotonicity gives (3). For loose tolerances with different cost scales, the general stopping theorem (`loose.md`) combines early returns with the terminal crossing. The [witness example](stopping.md) includes a finite simulation.

## Numerical check and planning

The frozen protocol (`protocol.json`) used the earlier continuous posterior integral, fixed centered anchor readings, known upper profiles, unit noise and $s=1$. At each $N$, each truth stayed unchanged across four deterministic counts. Below are the results at $\log N=16{,}384$. There were 1,536 Gaussian transcripts in each cell, using common standardized noise across comparisons. The earlier smaller $\log N=256$ cells are included in the complete table (`results.csv`). The three planning columns each targeted 90% success.

| Gap in noise units | Central count success | Fixed-gap count and success | Local count and success | Exact-tie count and success |
|---:|---:|---:|---:|---:|
| 0.5 | 21.0% | 46,427 · 75.0% | 46,638 · 88.3% | 46,731 · 92.3% |
| 1.5 | 33.9% | 46,427 · 82.7% | 46,538 · 88.4% | 46,731 · 95.2% |
| 4.0 | 44.3% | 46,427 · 87.4% | 46,475 · 89.4% | 46,731 · 96.4% |

The largest discrepancy from the limiting cdf at a rounded count was 1.81 percentage points at this size. Increasing quadrature order changed selected posterior coordinates by less than $6.4\times10^{-10}$. A direct bivariate Schur-complement integral independently checks the cdf. These very large log precisions probe the asymptotic law. The local count solves the standardized crossing equation after the leading cost and singular values have been supplied, and its finite-confidence calibration can still be imperfect. Prespecified checks (`checks.csv`) · Independent integral and quantile tests (`test_crossover.py`)

Run the following in this directory with NumPy and SciPy. The planner arguments are incremental second cost, weaker singular value, stronger singular value, per-entry noise SD and desired confidence, respectively.

~~~sh
python3 crossover.py --plan 300 1 1.05 1 0.9
python3 crossover.py
python3 stopping.py
python3 -m unittest -q test_crossover test_stopping
~~~
