# Choosing among a finite menu of correlated Gaussian panels

A sensor can couple rows and columns arbitrarily. This theorem handles a finite list of such sensors, an unknown signal, a fixed deadline and a posterior mean. It gives a second-order optimum over all adaptive strategies for sufficiently accurate prediction. It does not require the chosen precision to be an interior point or the lower-rank fit to be unique. A menu with a singular action, such as a single coordinate in isolation, is outside the present assumptions.

## Theorem 3

Use the [anchor hypotheses](../theorem.md), including $\ell_1\to\infty$ and $\ell_t=O(\log n_0)$. Fix the deadline in advance. Each reading has fresh independent noise conditional on the selected action and past. A sensor reads the vectorized target with noise $N(0,\sigma^2 H^{-1})$. At each step choose predictably from finitely many positive definite matrices, each costing one. Let $\mathcal H$ be their convex hull and $\lambda_-,\lambda_+$ their common lower and upper eigenvalue bounds. Put $L=\ell_t$ and assume
\[
 L_t-L_i=\beta_i L+o(\sqrt L),\qquad \beta_i>0,\quad 0\le i<t.
\]
For example, polynomial precision scales with fixed profiles and $\ell_t$ of order $\log N$ satisfy this with the limiting cost ratios. The following program uses a vector residual $r_B=\operatorname{vec}(D-B)$:
\[
 f(H,D)=\min_{i<t}\min_{\operatorname{rank} B\le i}
       \frac{r_B^\top H r_B}{2\sigma^2\beta_i},\qquad
 d=\max_{H\in\mathcal H} f(H,D).
\]
Assume the maximizing **matrix** $H_*$ is unique. The mixture implementing it need not be unique. Set $\mathcal A$ equal to the compact set of minimizing pairs $(i,B)$ at $H_*$. Define the compact convex set
\[
 \mathcal C=\operatorname{conv}
 \left\{\left(\frac{r_Br_B^\top}{2\sigma^2\beta_i},
              \frac{r_B}{\sigma^2\beta_i}\right):(i,B)\in\mathcal A\right\},
\quad
 \mathcal C_*=\{(A,u)\in\mathcal C:
          \langle A,H-H_*\rangle\le0\ \forall H\in\mathcal H\}.
\]
The inner product of matrices is Frobenius. With $G\sim N(0,\sigma^2H_*)$ define $T=\max_{(A,u)\in\mathcal C_*}-u^\top G$. Then for
\[
 0<h<\frac{\lambda_- s_t^2}{\lambda_+\|D\|_F},
 \qquad 0<\delta<1,
\]
the optimum minimum count for success at least $1-\delta$ is
\[
 \boxed{m_{\delta,h}=
    \frac{L}{d}+\frac{\sqrt{L/d}}{d}\,q_{1-\delta}(T)+o(\sqrt L).}
\]
At $(md-L)/\sqrt m\to x$ finite, optimal limiting success equals $\Pr(T<x)$. The attaining policy needs the prescribed budget, sensor menu and anchor costs. It can estimate both the signal and its rank. The budget formula itself is pointwise in the truth.

Operationally $\mathcal C_*$ describes mixtures of the most competitive lower-rank fits for which changing the planned allocation cannot improve their average discrimination. If their vector $u$ is unique, one normal quantile determines the correction. With several possible $u$ the correlated maximum governs the answer. The deterministic allocation objective follows standard maximin discrimination design. The proof below derives which fluctuations survive feedback.

## The deterministic expansion

All candidate minima near $D$ occur on a common compact ball by uniform positive definiteness. The program is uniformly Lipschitz in $H$ and locally Lipschitz in the signal. Write $\mathcal T=\{c(H-H_*):c\ge0,H\in\mathcal H\}$ for the feasible cone, closed for a polytope. For bounded $E$ let $d(D+E/\sqrt m)=\max_H f(H,D+E/\sqrt m)$. Then
\[
 \sqrt m[d(D+E/\sqrt m)-d]
 =\min_{(A,u)\in\mathcal C_*}u^\top H_* E+o(1). \tag{6}
\]
Here and below identify $E$ with its vectorization. To prove this, fix $J\in\mathcal T$ and use $H_*+J/\sqrt m$. Uniform first-order expansion and compactness of the minimizing pairs yield the directional gain
$\min_{\mathcal C}\{\langle A,J\rangle+u^\top H_*E\}$.
For the upper bound any optimizer at the perturbed signal tends to $H_*$ by uniqueness. Evaluate all the original active pairs at that optimizer. Since dependence on $H$ is affine before minimizing, the same expression with $J=\sqrt m(H-H_*)$ is an upper bound up to $o(1)$ **even for unbounded $J$**. Only the cross term involving $E$ uses convergence of $H$.

Maximize the expression over the feasible cone. The bilinear compact-convex minimax theorem on $\mathcal C$ and $\mathcal T\cap\{\|J\|\le R\}$ interchanges max and min. Taking $R\to\infty$ retains precisely $\mathcal C_*$, by compactness, since any positive feasible derivative would cost unboundedly much on that side. The set is nonempty by applying the same argument at $E=0$, where the optimum cannot increase. This proves (6), uniformly on bounded $E$ by a subsequence argument or equicontinuity. Scaling any active fit along its own ray gives $r_B^\top H_*B=0$. Consequently $u^\top H_*D=2d$ on all of $\mathcal C$. Conditioning a nonsingular Gaussian on its projection transverse to the direction $H_*D$ leaves an independent normal shift with nonzero coefficient in $T$. Thus its CDF is continuous and strictly increasing.

## Converse for predictable choices

Let $Q=\sum H_i$, $\bar H=Q/m$, $M=\sum H_i(Y_i-D)$ in centered coordinates, and $\widehat D=D+Q^{-1}M$. The martingale second moment gives $M=O_P(\sqrt m)$ uniformly. The realized likelihood uses $\bar H,\widehat D$ in [equation (5)](../theorem.md). At central counts, for any fixed $\epsilon>0$ the sign of
\[
 (m f(\bar H,\widehat D)-L)/\sqrt m
\]
outside $[-\epsilon,\epsilon]$ decides success up to vanishing probability. Indeed positive sign with that margin makes the full rank layer win by order $\sqrt m$ and its mean tend to truth. Negative sign makes it lose by that order. The top-layer residual contributes only $O_P(1)$ in log likelihood. On the losing side every lower layer concentrates near its own rank-constrained minimizers in the following joint sense. On taking any limit of realized $\bar H$ and near-optimal fits, the limiting fits minimize for the limiting precision and $D$. This follows by compactness, continuity and the polynomial mass comparisons in (5).

For any such fit $B$, scaling gives
\[
 \langle HD,D-B\rangle=\|D-B\|_H^2\ge\lambda_-s_t^2.
\]
At a common realized precision this linear inequality extends through posterior averaging, up to $o_P(1)$, while $\|HD\|\le\lambda_+\|D\|_F$. Thus the stated strict margin excludes success, including mixtures engineered by the policy. At $m=O(L)$ with standardized offset tending to minus infinity the same argument applies because $f(\bar H,\widehat D)\le d+O_P(m^{-1/2})$ and the deterministic cost remainders are $o(\sqrt L)$. Bounded counts keep the baseline.

At a finite offset, success forces $\bar H\to H_*$ on the competing event up to vanishing probability by compactness and uniqueness. On these paths one may replace $M/\sqrt m$ by an unrestricted Gaussian with limiting covariance $\sigma^2H_*$. Here is a precise coupling. For fixed $\epsilon>0$, stop just before the accumulated precision would fail the upper bound $Q_i\preceq m(H_*+\epsilon I)$. Add one independent standard Gaussian innovation scaled to fill the missing covariance exactly, including the factor $\sigma^2$. The completed sum is Gaussian since successive predictable Gaussian increments have deterministic total covariance, by iterating the exponential characteristic-function martingale. On $\|\bar H-H_*\|_{\rm op}\le\epsilon$ there was no early stop, by monotonicity of accumulated precision. The added term divided by $\sqrt m$ has norm $O_P(\sqrt\epsilon)$ there. Letting $\epsilon$ decrease gives the asserted comparison without conditioning a Gaussian law on the terminal design. Apply (6) at $E=\bar H^{-1}M/\sqrt m$ to upper-bound every policy by the optimized value. The CDF continuity gives the desired bound after letting the comparison margins vanish.

## A three-batch policy without knowledge of the optimum

Use the same anchor-based baseline estimator as in the [row design](theorem.md), with error $o_P(m^{-1/2})$. First use any sensor for $\lceil m^{.4}\rceil$ panels. Estimate $t$ by the count of singular values above $m^{-.1}$, with feasible fallback on an invalid estimate. The error in the first estimate of $D$ is $O_P(m^{-.2})$, so this is consistent by the positive gap to zero. Use the actual ratios $(L_t-L_i)/L$, or their anchor plug-in estimates, instead of $\beta_i$ in all optimizations. Their errors are $o_P(m^{-1/2})$ in the window.

Use measurable choices throughout, for example lexicographically selected optimizers and mixture weights on compact feasible sets. Two facts justify feasibility. First, for some finite $b,c>0$,
\[
 \|H-H_*\|^b\le c[d-f(H,D)]\qquad(H\in\mathcal H).
\]
Indeed the objective is continuous semialgebraic, by minimization of polynomials on compact sets defined by minors and a ball, and the zero set of the gap is the singleton optimizer. Apply the compact semialgebraic [Łojasiewicz inequality](https://doi.org/10.1017/fms.2024.66) to the norm and the gap. This use needs no known exponent. Second, each point of the polytope is a mixture of sensors. Rounding the mixture into a batch changes its cumulative precision by $O(1)$.

Compute an optimizer at the pilot estimate. The bound just proved and Lipschitz continuity put it within $o_P(1/\log^2 m)$ of $H_*$. In the relative affine hull of the menu, mark all facets with slack below $1/\log^2 m$ in any fixed normalized inequality representation. Project the pilot optimizer onto their common face within the polytope. Use it unchanged if no facets are marked and use a feasible fallback if inconsistent. With high probability the marked facets are exactly those tight at $H_*$. The projected optimizer $H_0$ retains the stated error. Spend the main batch at this mixture until $q=\lceil m/\log m\rceil$ observations remain.

Compute a fresh optimizer $H_1$ from the pre-final estimate. It also satisfies the stated error. With $n$ the post-pilot count including the last batch, request the mixture
\[
 H_0+(n/q)(H_1-H_0)
\]
for the last $q$ panels, using a feasible fallback if needed. This moves $o_P(1)$ from $H_0$, keeping every slack facet feasible. At the tight facets motion from the face toward $H_1$ cannot violate their linear inequalities even when extrapolated. Thus feasibility tends to one. The total precision differs from $mH_1$ by $O_P(m^{.4}+1)$, enough for (6). The last $o(m)$ observations alter the estimated block by $o_P(m^{-1/2})$ by the score second moment and uniform invertibility. Consequently $f(\bar H,\widehat D)=d(\widehat D)+o_P(m^{-1/2})$ and $\bar H\to_P H_*$. Applying the Gaussian coupling now on the full high-probability event proves attainment. Bracketing the continuous limiting CDF and using the converse for every smaller subsequence proves the minimum.

This is an existence theorem requiring global optimization. The program may be expensive for nonseparable covariances. It does not equate heuristic weighted low-rank fits with global minima.

## Worked case with only two sensors

Take $p=K=t=2$, $D=I$, $\sigma=1$. The menu gives row precisions $\operatorname{diag}(1+c,1-c)$ or its reverse, $0<c<1$. Mixtures yield $\operatorname{diag}(1+a,1-a)$ for $|a|\le c$. Assume $\ell_1/\ell_2\to b<1$ with the ratio precision above. Rank zero gives rate $1/(1+b)$ and rank one gives $(1-|a|)/2$. The unique optimum is $a=0$, $d=1/2$. Active residuals are $uu^\top$ for unit two-vectors. The dual constraint says their averaged projector has equal diagonal entries. It may still have off-diagonal entry anywhere in $[-1/2,1/2]$. Thus at $(m/2-L)/\sqrt m\to x$ the optimal success law is
\[
 \Pr\{x+(G_{11}+G_{22})/2-|G_{12}+G_{21}|/2>0\},
\]
with iid standard entries. At the center this is **one quarter**, by symmetry of two independent equal-variance normals. An isotropic allocation made in advance gives **0.14645**. The [full row precision class](theorem.md) can correct the off-diagonal fluctuation too and attains **one half**. This isolates what is gained by adding the ability to rotate a measurement.

For these row-only actions the separating functional in the [panel proof](theorem.md) allows the larger tolerance $h<1/\sqrt2$ throughout the menu converse. Writing $W=(YY^\top)^{-1}$ for an invertible estimate, the optimal unconstrained diagonal shift is $(W_{11}-W_{22})/(\operatorname{tr} W+2|W_{12}|)$. Indeed $\operatorname{diag}(1+a,1-a)\succeq zW$ requires that the diagonal excesses have product at least $z^2 W_{12}^2$. Their sum is $2-z\operatorname{tr} W$, so at maximal $z$ they are equal. Clip the shift to $[-c,c]$ by concavity. In the numerical check this optimizer is refreshed in successively smaller batches. It is Lipschitz near $I$, and its limiting shift is strictly inside the feasible interval, so the [geometric schedule argument](theorem.md) applies with $O(1)$ cumulative rounding error per refresh. With $G$ standard Gaussian, the two inequalities defining the limiting event involve independent standard normals $(G_{11}+G_{22}\pm(G_{12}+G_{21}))/2$, giving $\Phi(x)^2$.
