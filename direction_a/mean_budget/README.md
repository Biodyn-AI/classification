> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# How many interventions does a posterior-mean prediction need?

In the direction A matrix experiment, a fixed-confidence prediction and an expected squared-error guarantee require different numbers of interventions at the same nonzero truth. The same posterior also exhibits a sharp threshold for learning that the truth has moved away from the relation suggested by the observational data. Printable research note (`output/pdf/posterior_mean_budgets.pdf`)

## Predicting a nonzero entry on a rank-one truth

Consider a 3 × 5 matrix with a rank-at-most-two factor prior. We observe the upper row and three complete anchor columns, with $N$ independent unit-variance Gaussian measurements per entry. The true lower rows are multiples of the upper profile $(\beta,0,0,\gamma_1,\gamma_2)$, with $\beta\ne0$. The target $t_0=v_1\gamma_1\ne0$ is an unobserved lower entry. We buy $M$ direct observations of that entry and use the posterior mean $\hat t$ under the full factor prior. The prior and its support matter. The theorem uses bounded left factors with an interior row slope and independent Gaussian right factors. [Model and prior](../rectangular.md) · [Truth class](../nonzero_rank.md)

Write $G=1+\log(N/M)$ and take $M=N^{\alpha+o(1)}$, $0<\alpha<1$. Then under repeated data at this fixed truth,
$$
\sqrt M\,G(\hat t-t_0)\ \Rightarrow\ F(Z),\qquad
F(z)=2e^{z^2/2}\int_0^z e^{-u^2/2}\,du,\qquad Z\sim N(0,1),
$$
while $E[(\hat t-t_0)^2]\sim 2/(MG)$. The limit $F(Z)$ has infinite second moment. A vanishing fraction of datasets has experimental scores of order $\sqrt{2\log G}$. These datasets determine the expected squared error. The full-data constant integrates over the observational scores as well. Limit law and transition integral (`limit.md`) · [Proof for the full data law](full_average.md)

For a squared-error tolerance $N^{-b}$, fixed $0<b<1$, the **minimum number of deterministic direct measurements** among all counts from 0 through $N$ has the following equivalents.

| Criterion | Intervention count $M$, up to a factor tending to one |
|---|---|
| Realized squared error at most $N^{-b}$ with probability at least $1-\delta$ | $\dfrac{q_\delta}{(1-b)^2}\dfrac{N^b}{(\log N)^2}$ |
| Expected squared error at most $N^{-b}$ | $\dfrac{2}{1-b}\dfrac{N^b}{\log N}$ |

Here $z_\delta=\Phi^{-1}(1-\delta/2)$ and $q_\delta=F(z_\delta)^2=2\pi(1-\delta)^2e^{z_\delta^2}$. For example, $q_{0.5}=2.48$ and $q_{0.05}=264.21$. These are asymptotic equivalents, and the fixed-confidence prefactor can be large. The fixed-confidence order also holds for deterministic pairs of probes that measure both missing coordinates with comparable precision. Adaptive stopping can invalidate a pointwise lower bound at a prespecified value. If the estimator may assume rank one, a plug-in ratio of observed entries already gives squared error of order $1/N$ in probability. [Acquisition scope and stopping example](critical.md)

The case $M=0$ is part of this minimum. With the specified cube prior and a nonzero raw truth, the observational posterior mean alone has expected squared error asymptotic to a strictly positive constant divided by $(\log N)^2$. At any polynomial tolerance its success probability tends to zero. The proof accounts for the slope-prior boundary that survives integration over the unobserved factor. [Zero-intervention proof](no_probe.md) · [Inversion over integer counts](full_average.md#inverting-over-all-positive-direct-counts) · Finite check (`check/no_probe.csv`)

## What if the missing entry violates the rank-one relation?

Change just the target entry by a fixed $\Delta\ne0$, keeping $t_1=t_0+\Delta$ nonzero. The new truth still has rank at most two. It gives exactly the same observational data distribution. Write $a_N$ for the order of posterior mass that the anchors leave on a fixed interval around this new value, and $\ell_N=\log(1/a_N)$. For success defined as $|\hat t-t_1|\le h$ with any fixed $0<h<|\Delta|$, the smallest number of interventions giving limiting success probability $1-\delta$ is
$$
M_\delta=\frac{2}{\Delta^2}\left[\ell_N+\sqrt{2\ell_N}\,\Phi^{-1}(1-\delta)+o(\sqrt{\ell_N})\right].
$$
Here the bound covers **all predictable matrix probes of Frobenius norm at most one** that update the specified posterior. Direct acquisition attains it. If $(M\Delta^2/2-\ell_N)/(|\Delta|\sqrt M)\to s$, the optimal success probability tends to $\Phi(s)$ and the optimal expected squared error tends to $\Delta^2\Phi(-s)$.

Three complete anchor columns give $a_N\asymp1/\log N$ and a leading count of $2\log\log N/\Delta^2$. **One additional complete anchor** at a zero column changes the mass to order $N^{-1/2}$ and raises the leading count to $\log N/\Delta^2$. Additional observations reinforce the relation the new truth violates. The raw sample mean is consistent at any fixed departure for every diverging direct budget. The sharp threshold describes updating this particular posterior. [Geometric mass calculation, adaptive lower bound and attainment](departures.md)

A direct probe also has a sharp local detection boundary. Let $S>1$ solve $G S e^{-S^2/2}=\sqrt{2\pi}$ and move the raw entry by $\Delta_N=(S+h)/\sqrt M$. The posterior mean moves toward the change with limiting probability $\Phi(h)$, and its expected squared error divided by $\Delta_N^2$ tends to $\Phi(-h)$. This identifies the nearby departures on which shrinkage incurs a factor of order $\log G$ in risk relative to the direct sample mean. Shrinking-alternative proof (`limit.md#shrinking-alternatives-at-the-score-transition`)

## Two probes with identical Fisher information

At the example with true target 0.2, consider a normalized lower-minus-upper contrast in the target's column and the identical contrast in its neighboring column. Their Fisher information matrices agree and are nonzero at the specified fit. In the earlier posterior-draw calculation the target-column probe has lower error by a factor of order $\sqrt M$. For the **posterior mean**, the asymptotic ratio of expected squared errors, neighboring column divided by target column, lies between **0.2500 and 0.2682**. Both point predictors have the same rate. The shared uncertain row slope transmits half the signed experimental response to the unmeasured column. The support boundary of the slope prior adds a bounded offset whose square enters the constant. A departure confined to the raw target is invisible to the neighboring-column probe. [Proof and explicit offset](matched.md) · [Original Fisher and posterior-draw calculation](../nonzero_rank.md)

## Checks against existing theorems and numerical evidence

- The Gaussian observation identity of Dytso, Poor and Shamai already gives the derivative of the posterior mean in terms of posterior variance. Bogdan and coauthors' exact sparse-normal-means cutoff already gives the departure threshold **and its Gaussian confidence window** when the prior odds are supplied. Gaussian experiment comparison already bounds adaptive binary testing power. I found no theorem among the sources checked that derives the anchor-dependent odds from this proper, continuous factor prior or gives its full-data constant 2 and matched-probe reversal. The mathematical case for an extension rests on these geometric and risk calculations. [Primary-source comparison with theorem numbers](literature.md) · [Dytso et al.](https://arxiv.org/pdf/2104.01883) · [Bogdan et al.](https://arxiv.org/pdf/1002.3501) · [Dong et al.](https://arxiv.org/pdf/1905.02383)
- Across 96 random score vectors, two nonzero target profiles and 864 configurations, all 26 prespecified comparisons passed. At the largest count, integrating the experimental score at one fixed anchor dataset gave $MG$ times direct MSE of **1.904** against the limit 2. The 1.24% of experiments with absolute standardized score above 2.5 accounted for 69.1% of the conditional risk. The comparison to the exact constant was made after these data were generated. Checks, protocols and score integrals (`check/README.md`)
- In the two frozen departure experiments the measured success probabilities at the largest anchor costs and window positions $s=-1,0,1$ were about **0.133, 0.449 and 0.812**. The limits are **0.159, 0.500 and 0.841**. An independent finite-count kernel agreed within 0.0012. These quadratures condition on fixed centered anchor scores and use extremely large counts to resolve a slowly converging limit. Departure checks and approximation (`departure_check/README.md`)
- At $N=2^{144}$ and $M=2^{72}$, the neighboring-to-target-column conditional squared-error ratio was **0.2485**, just below the asymptotic interval. The fixed-score response and symmetry checks isolate the contribution from the support boundary. Matched-probe checks (`matched_check/README.md`)

A clean replay verified six frozen input hashes, passed three conditioning tests and reproduced all 15 numerical tables (1,416 rows). Fourteen tables matched byte for byte. The maximum discrepancy in the remaining table was $2.78\times10^{-17}$. The full direction A test suite passed all 22 tests. All computations use Gaussian sufficient statistics and deterministic or scrambled low-dimensional quadrature on a CPU. With NumPy, SciPy and Pillow installed, run `python3 direction_a/mean_budget/replay.py` from the workspace root to verify the input hashes, run the conditioning tests and regenerate the numerical tables in a clean temporary directory.
