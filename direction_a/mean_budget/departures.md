# How many experiments overturn an observationally preferred prediction?

## Experiment and risk

Use the [rank-two trace-regression model and factor prior](../nonzero_rank.md).
There are \(p\ge2\) lower rows and \(k\ge p+1\) fully observed anchor columns.
All upper entries and all lower entries of the anchors have \(N\) independent unit-noise
Gaussian replicates. Fix a rank-one matrix \(W_0\) with upper profile
\((\beta,0,\ldots,0,\gamma_1,\gamma_2)\), lower rows equal to that profile
times slopes \(v_i\), and the compact interior conditions of the linked proof.
The raw target is the first lower entry in the first missing column. Write
\(E\) for its coordinate matrix, \(T(W)=\langle E,W\rangle_F\),
and \(t_0=T(W_0)=v_1\gamma_1\).

The true matrix in this note is \(W_1=W_0+\Delta E\), for a fixed displacement
\(\Delta\ne0\) and nonzero raw target \(t_1=t_0+\Delta\).
This alternative belongs to the same support: choose \(q=\rho v\), choose \(a\)
parallel to the first lower coordinate with positive length less than one, and
set just the associated missing-column coefficient \(c_j=\Delta/a_1\) nonzero.
The observational data laws at \(W_0,W_1\) are identical. The anchor-updated
posterior on the matrix is denoted \(\Pi_0\). A policy buys at most \(M\)
additional scalar observations with unit Gaussian noise, choosing any
predictable \(A_j\) with \(\|A_j\|_F\le1\). The estimate is always the posterior
mean \(\hat t=E[T\mid\text{all data}]\) under the specified prior and actual
measurement likelihood. Define the frequentist risk \(\mathcal R=E_{W_1}(\hat t-t_1)^2\),
averaging over anchors, interventions and any policy randomization.

Let \(d=k-1-p\). Define the mass scale and its log cost by
\[
 a_N=\begin{cases}1/\log N,&d=0,\\ N^{-d/2},&d>0,\end{cases}
 \qquad \ell_N=\log(1/a_N).
\]
The transition occurs with M far below N. For the later shrinking-tolerance result we allow any M; under an M ≤ N cap its attainability applies only when the required budget is available. All logarithms are natural. Asymptotics have fixed dimensions, noise variance,
prior, truth and displacement. Probability results also cover fixed negative
displacements.

## Sharp budget, including the confidence window

If
\[
 b_N=\frac{M\Delta^2/2-\ell_N}{|\Delta|\sqrt M}\longrightarrow b
 \quad(-\infty\le b\le\infty),
\]
then throughout the critical window and on either side,
\[
 \inf_{\pi:\,\#\mathrm{probes}\le M}\mathcal R_\pi
     \longrightarrow \Delta^2\Phi(-b).
\]
Direct raw-target acquisition attains the limit. For any fixed
\(0<h<|\Delta|\), the optimal probability of \(|\hat t-t_1|\le h\) converges to
\(\Phi(b)\). On the subcritical side the posterior mean stays near \(t_0\)
with high probability for every such policy. A fixed probe orthogonal to \(E\)
has identical laws at the two truths; the lower-bound argument below also
shows retention of the baseline for this probe throughout the critical window.

For fixed miss probability \(0<\delta<1\), the minimum budget for this fixed
accuracy is therefore
\[
 M_\delta=
 \frac{2}{\Delta^2}\big[\ell_N+\sqrt{2\ell_N}\,\Phi^{-1}(1-\delta)
                  +o(\sqrt{\ell_N})\big].
\]
For a fixed desired expected MSE \(0<r<\Delta^2\), substitute \(\delta=r/\Delta^2\).
Optimal success or risk with **at most** a given count is monotone, which
justifies inversion even if an individual policy's finite-sample risk fluctuates.
The leading count in the critical 3 × 5 case is \(2\log\log N/\Delta^2\).
One extra complete anchor makes it \(\log N/\Delta^2\) in the 3 × 6 case.
The fixed displacement and the typed loss matter: the raw sample mean of direct
responses is already consistent for *any* diverging count. This larger threshold
is the price of updating the particular posterior around the observationally
favored relation.

Once \(\liminf M\Delta^2/(2\ell_N)>1\), direct measurement also satisfies
\(\sqrt M(\hat t-t_1)\Rightarrow\mathcal N(0,1)\). Thus attaining progressively
finer accuracy eventually requires ordinary Gaussian estimation as well as
overcoming the initial concentration. Uniformly over a compact interval of
departures of nonzero length separated from zero and with \(|t_1|\) bounded
below, a fixed-confidence squared-error tolerance \(r_N\downarrow0\) needs order
\(\max(\ell_N,1/r_N)\) observations when the desired coverage exceeds one half.
The first obstruction is specific to the posterior and prior. The second is the
ordinary two-point estimation bound. The normal limit here is a distributional
and fixed-confidence statement; the expected-risk transition above is proved
directly.

## Geometry supplied by the anchors

On an anchor event bounding all centered, standardized scores by any fixed
\(L\), constants below may depend on \(L\). These events have arbitrarily high
fixed probability. The rank-one likelihood reduction integrates the informed
slope using \(z=\sqrt N(I+Naa^T)^{-1/2}(q-\rho v)\). After removing common
count factors the unnormalized density is at most a constant times
\[
 A(r)e^{-c\|z\|^2},\qquad A(r)=r^{p-1}(1+Nr^2)^{-(p+d)/2};
\]
it has a matching lower bound on a fixed interior \(z\)-ball for all directions
of \(a\) and \(1\le\rho\le2\). The normalization integrates to order
\(N^{-p/2}\log N\) for \(d=0\) or \(N^{-p/2}\) for \(d>0\).
This is where the two regimes enter.

Three consequences hold for the **observational** posterior.

1. For any fixed integer \(j>\max(d,1)\),
   \(E_{\Pi_0}\|W-W_0\|_F^j\le C_L a_N\). Given shape, the centered means and
   standard deviations of all entries are bounded by
   \(C_L(1+\|z\|)(r+N^{-1/2})\). This follows from Gaussian conditioning on
   the upper row and observed lower anchors, including the standardized anchor
   innovation at the shifted nonzero column. Integrate the Gaussian moments
   and \((r+N^{-1/2})^j A(r)\). Above \(N^{-1/2}\) the radial integral is
   proportional to \(N^{-(p+d)/2}\int r^{j-d-1}dr\), finite for \(j>d\).
2. On any fixed compact interval about \(t_1\) avoiding \(t_0\), the marginal
   density of \(T\) is at least \(c_L a_N\). Restrict
   \(1/4<r<1/2\), \(|a_1|/r>1/2\) and the interior \(z\)-ball. This set has
   normalized mass at least \(c_L a_N\), and its Gaussian target densities
   have variances bounded below and means bounded in magnitude.
3. On that interval, restricted further away from raw zero, both the marginal
   density and its first derivative are bounded in magnitude by \(C_L a_N\).
   To verify this, write \(s^2=a_1^2+1/N\); the conditional target variance
   is \(u=a_1^2+q_1^2/(1+N\rho^2)\). If \(|q_1|\) exceeds a sufficiently
   small fixed positive constant, \(u\asymp s^2\). The conditional mean differs
   from \(t_0\) by at most \(C_L(1+\|z\|)s\). On \(\|z\|\le c/s-1\)
   with small enough \(c\), the evaluation point is separated from that mean.
   On its complement use the Gaussian envelope in \(z\).
   Normal densities and their first derivatives, integrated in \(z\), are
   consequently bounded by \(C_L s^{-j'-1} e^{-c_L/s^2}\) for \(j'=0,1\),
   enlarging constants for \(s\) bounded away from zero. If \(|q_1|\) is
   smaller, the conditional mean is arbitrarily close to raw zero since it
   is proportional to \(q_1\) times a bounded upper mean. The evaluation
   interval is then separated from it. The same estimate follows for
   \(u\le C s^2\) by absorbing polynomial factors into the Gaussian tail.
   The resulting bound is \(O_L((r+N^{-1/2})^j)\) for any fixed \(j\).
   The same radial integral as in item 1 gives the assertion and dominates
   differentiation. Only items 1 and 2 are needed for the switching theorem.

## Lower bound for arbitrary adaptive traces

Fix the anchor data. Write \(Q_i\) for the experimental transcript law under
\(W_i\), \(S_\pi=\log(dQ_1/dQ_0)\), and
\(L(W)=dQ_W/dQ_1\). Conditional on the initial data, \(E_1 L(W)=1\)
for each \(W\) by the Gaussian likelihood-ratio martingale. Independent
policy randomness is part of the transcript. Zero probes can pad a short policy.

For \(M=O(\ell_N)\) diverging, let the core be
\(\|W-W_0\|_F\le M^{-2}\). Its mass tends to one by item 1. Uniformly on the
core, \(\log L(W)=-S_\pi+o_P(1)\): the perturbation in its linear term is
bounded by \(M^{-2}\|\sum_j A_j(Y_j-\langle A_j,W_1\rangle)\|_F\)
with the norm \(O_P(\sqrt M)\), and the quadratic difference is
\(O(M|\Delta|M^{-2}+M^{-3})\). Thus the posterior denominator is at least
\((1-o_P(1))e^{-S_\pi}\). Off the core the integral of \(|T-t_0|L(W)\)
is \(O_P(a_N M^{2j})\), by item 1, conditional mean-one likelihoods
and Markov's inequality. On the event
\(S_\pi\le\ell_N-M^{1/4}\), the posterior mean is therefore \(t_0+o_P(1)\).
These bounds have constants uniform over policies. For bounded \(M\) one
can instead take a shrinking radius \(a_N^{1/(2j)}\).

The binary Gaussian experiment supplies a sharp probability for this event.
The history from any policy under the two simple truths can be simulated from
\(M\) direct centered readings \(X_j\) with laws \(N(0,1)\) or
\(N(\Delta,1)\). At each step set \(h_j=\langle A_j,E\rangle\), and return
\(\langle A_j,W_0\rangle+h_jX_j+\sqrt{1-h_j^2}\,\eta_j\) with independent
Gaussian \(\eta_j\). This construction is used to compare experiments; the
actual policies have their original information. In the enlarged experiment
the direct log likelihood ratio \(S_D\) has law
\(M\Delta^2/2+|\Delta|\sqrt M Z\) under \(W_1\), \(Z\sim N(0,1)\).
Moreover \(E_1 e^{S_\pi-S_D}=E_0 e^{S_\pi}=1\) on the joint space.
Hence \(S_\pi\le S_D+M^{1/4}\) with probability tending to one.
It follows that for **every** policy, with probability at least
\(\Phi(-b)-o(1)\) the posterior mean is within any fixed neighborhood of
\(t_0\). This gives the claimed risk and success-probability lower bounds.
For \(b=+\infty\) the lower bound is zero. For bounded budgets the same
argument with a diverging cutoff \(o(\ell_N)\) suffices. Gaussian comparison
itself is classical. [Blackwell, comparison of experiments](https://doi.org/10.1214/aoms/1177729032) · [Dong, Roth and Su, Gaussian composition](https://arxiv.org/abs/1905.02383)

## Attainment and frequentist risk

For direct data put \(y=\bar Y=t_1+Z/\sqrt M\),
\(S_D=M\Delta(y-t_0)-M\Delta^2/2\). The lower-bound proof already gives
retention of \(t_0\) on its low side. On \(S_D\ge\ell_N+M^{1/4}\),
the posterior mean tends to \(t_1\). To see this in the window \(M=O(\ell_N)\),
write the likelihood as \(e^{-M(t-y)^2/2}\). Its integral is at least
\(c_L a_N/\sqrt M\) using item 2 near \(y\) on a bounded-score event. The
piece with \(|t-t_0|\le M^{-2}\) is at most
\(\exp[-S_D-Z^2/2+o_P(1)]\). Its normalized mass vanishes on the high side.
Outside that core, away from any fixed neighborhood of \(t_1\), the kernel
is exponentially small in \(M\); integrating \(1+|t|\) there costs at most
\(C_L a_N M^{2j}\) by item 1. These two bounds give convergence of the mean.
When \(M/\ell_N\to\infty\), the fixed-neighborhood exponential bound alone
beats the denominator cost, even without the core split. The intermediate
strip \(|S_D-\ell_N|\le M^{1/4}\) has vanishing probability.

For every dataset, the conditional Gaussian mean of the target at fixed
left factors is a convex combination of \(y\) and its mean from its upper
entry. The latter is at most a fixed multiple of the absolute observed
upper-entry sample mean. Averaging over the factors preserves this bound.
These two sample means have uniformly bounded fourth moments under \(W_1\);
squared prediction errors are uniformly integrable. Consequently the
unconditional MSE converges to \(\Delta^2\Phi(-b)\). For arbitrary policies
only the lower bound on the nonnegative loss is needed.

Strictly above threshold, the small-core and distant-neighborhood
contributions are \(o_P(M^{-1})\) after normalization: for \(M=O(\ell_N)\)
the surplus \(S_D-\ell_N\) is now at least a positive multiple of \(M\)
with high probability; for \(M/\ell_N\to\infty\) use the unsplit kernel bound.
Inside a fixed interval symmetric about \(y\), items 2 and 3 and cancellation
of the odd Gaussian first moment give \(\hat t-y=O_P(M^{-1})\).
This proves the normal limit. These estimates are uniform when the compact
interval of displacements is separated from zero and \(t_1\) is separated
from zero. For the \(1/r_N\) necessity over that interval choose two interior
displacements separated by \(c\sqrt{r_N}\) for a fixed \(c>2\).
Their observational laws coincide. The experimental Gaussian KL is at most
\(M\) times their squared separation divided by two, even adaptively. At
\(M=o(1/r_N)\) no estimator can satisfy fixed coverage above one half at both
truths. A sufficiently small constant multiple of \(1/r_N\) gives the
corresponding uniform order lower bound.

## What existing results supply

The balance between prior odds and Gaussian log likelihood, the critical
Gaussian probability, and the regular local normal approximation are familiar
once the initial concentration cost is specified. Here the first stage yields
a **continuous, random, anchor-updated prior**; it has no atom at \(t_0\).
The radial moment and density estimates above compute its escape cost, and the
adaptive proof converts that cost into a lower bound for updating this posterior.
Applying the scalar threshold with a chosen spike weight reproduces the
transition without deriving that weight from this matrix experiment. An exhaustive
priority claim remains open. [Theorem-by-theorem comparison](literature.md)
