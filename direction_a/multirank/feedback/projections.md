> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# One row projection at a time

A panel need not measure every row simultaneously. At each step choose just one unit vector $u_i\in\mathbb R^p$ and observe the $K$ entries of $u_i^\top W_{L,\mathrm{miss}}$ with fresh conditionally independent Gaussian noise of variance $\sigma^2/p$. The action has precision $p u_i u_i^\top$ in units of $1/\sigma^2$. The total trace per column matches one identity panel. A version with variance $\sigma^2$ per scalar reading costs $p$ times as many steps asymptotically. This is a different restriction from measuring a single arbitrarily chosen matrix entry.

## Theorem 5

Use [Theorem 1](../theorem.md) with the operator-norm ball prior on $A$ and bounded slope cube, also allowing a fixed Gaussian slope for known upper profiles. Bounded positive prior tilts as there are allowed. Assume **full row rank** $t=p\le\min(r,K)$ and
\[
 L=\ell_p\longrightarrow\infty,\qquad
 \liminf \ell_1/L>0,\qquad L=O(\log n_0).
\]
Thus all directions have a positive cost on the main scale. The anchor scales in the two-direction (`README.md`) and [three-direction](../three_check/feedback.md) comparisons satisfy this condition. Put $D=USV^\top$, $R=\sum s_i^{-2}$, $\rho=\sqrt{\sum s_i^{-4}}/R$ and $0<h<1/\sqrt R$. Then
\[
 \boxed{
 m_{\delta,h}=
 \frac{L+\rho\sqrt{2L}\,\Phi^{-1}(1-\delta)+o(\sqrt L)}
      {p/(2\sigma^2R)} .}
\]
The optimum is over predictable row projections with no forced exploration and a fixed terminal count. Exactly the same expansion holds if arbitrary positive semidefinite row precisions with trace $p$ are allowed. When using variance $\sigma^2$ per projected entry replace the denominator by $1/(2\sigma^2R)$.

For $D=I_2$, if the only choices are the two **individual coordinate rows**, the central limit of optimal success is $1/4$. With freely chosen row projections it is $1/2$. The best advance choice gives $(1-1/\sqrt2)/2$. The general [positive definite menu theorem](menu.md) does not by itself give a converse for policies that may never visit a row.

## 1. Why a singular accumulated design needs a new argument

Work in true centered coordinates. A positive semidefinite precision $H_i$ can be implemented by observing the nonzero coordinates of $H_i^{1/2}D$ in its eigenbasis with standard deviation $\sigma$. Write $Q=\sum H_i$ and $M$ for the sum of the noise scores, where each increment has conditionally independent Gaussian columns with predictable covariance $\sigma^2H_i$. The likelihood as a function of $Z$ is proportional to
\[
 \exp\{[\langle QD+M,Z\rangle-\|Q^{1/2} Z\|_F^2/2]/\sigma^2\}.
\]
It remains well defined if $Q$ is singular. Fix a sufficiently small constant $\alpha>0$, set $Q'=Q+\alpha I$, $H=Q'/m$, and put $Y=(Q')^{-1}(QD+M)$. Complete the square to obtain a Gaussian kernel in the regularized metric and a modified initial measure
\[
 \exp[-m\|H^{1/2}(Y-Z)\|_F^2/(2\sigma^2)]\,d\Pi'(Z),\qquad
 d\Pi'=\exp[\alpha\|Z\|_F^2/(2\sigma^2)]d\Pi.
\]
No extra observation was made. This is an exact algebraic change.

Uniformly over policies, for $m\to\infty$,
\[
 \|(Q')^{-1/2}M\|_F=O_P(\sqrt{\log m}),\qquad
 \|Y\|_F=O_P(\sqrt{\log m}),\qquad
 \|H^{1/2}(Y-D)\|_F=O_P(\sqrt{\log m/m}). \tag{1}
\]
For the first bound mix the exponential martingales
$\exp\{\langle C,M\rangle/\sigma-\|Q^{1/2}C\|_F^2/2\}$
over independent $N(0,\alpha^{-1}I)$ columns of $C$. The mean-one mixture equals
$\det(I+Q/\alpha)^{-K/2}\exp[\|(Q')^{-1/2}M\|_F^2/(2\sigma^2)]$.
The determinant grows at most polynomially since $\operatorname{tr}Q=mp$. Markov's inequality proves the claim. The other bounds follow since $Q'\succeq\alpha I$ and $Q'(Y-D)=M-\alpha D$. This is the Gaussian mixture argument familiar from [self-normalized least squares](https://arxiv.org/abs/1102.2670).

On bounded anchor-score boxes, the proof of [Theorem 1, (3)](../theorem.md) also bounds
\[
 \int e^{c\|Z\|_F^2}(1+\|Z\|_F)\sigma_j(Z)^J\,d\Pi'(Z)
             \ \lesssim\ e^{-L_j}
\]
for sufficiently small $c,\alpha>0$ and sufficiently large fixed $J$. Include $j=0$ by omitting the singular-value factor. Indeed the bounded $A$ and slope express the norm as bounded by a constant times one plus the norms of the finitely many Gaussian scores. For Gaussian slopes with known profiles the whitened slope coordinates have the same Gaussian envelope and there is no product of two unbounded scores. Small exponential weights are absorbed by weakening this envelope. For targets of norm at most $C\sqrt{\log m}$, the radius-$m^{-2}$ ball lower bound in (4) there still costs only a polynomial times $e^{-L_j}$. The realizing coefficients can be bounded by $C'\sqrt{\log m}$ and the angular cap narrowed by a factor $1/\sqrt{\log m}$. The lower bound for $\Pi$ also works for $\Pi'$.

Consequently the score comparison in (5) there holds with the present $H,Y$. A best rank-$j$ approximation in that metric is $Y P_j$, for a right spectral projector of $H^{1/2}Y$, and has norm at most $\|Y\|_F$. The weighted truncation error at cutoff $m^{-2}$ is still $O(m^{-2})$ and the weighted data norm stays bounded. By the exponential moment just proved, all but $o_P(1)$ posterior mass **and first moment** can be restricted to $\|Z\|_F\le C'\sqrt{\log m}$ for sufficiently large $C'$ on high-probability events. To see this compare each layer to its own best-fit ball, retaining the tail factor $e^{-c(C')^2\log m}$ to beat the polynomial. All these claims use $m=O(L)$.

## 2. A separation argument without a precision floor

Put $b=\sigma_p((Q')^{1/2}Y)^2/(2\sigma^2)$. On $b<L-w_m$ with $\log m\ll w_m\ll\sqrt m$, the full-rank layer loses to rank $p-1$. Every other layer with rank $j\ge1$ and $\sigma_j(H^{1/2}Y)^2<\sigma^2\ell_1/m$ loses at least $\ell_1/2$ against the preceding rank, up to bounded cost errors. Thus any surviving positive rank has $j$th squared weighted singular value at least a fixed $a>0$, by the cost assumption and $m=O(L)$.

Up to negligible mass and first moment, its rank-$j$ truncations $C$ satisfy $\|C\|_F=O(\sqrt{\log m})$ and have weighted squared residual within $O(\log m/m)$ of the optimum. Let $P$ project onto the row space of $C$. Orthogonal decomposition of residuals gives
\[
 \|H^{1/2}(C-YP)\|_F^2=O(\log m/m).
\]
Also $P$ loses at most $O(\log m/m)$ in the trace maximization for $Y^\top H Y$. Replacing this Gram matrix by $D^\top H D$ changes the trace loss by $O(\sqrt{\log m/m})$ by (1). For $E$ the spectral projector of $D^\top HD$ at eigenvalues at least $a/2$, the $j$th eigenvalue is at least $3a/4$ eventually. Expanding the trace loss in its eigenbasis gives
\[
 \|(I-E)P\|_F^2=O(\sqrt{\log m/m}),
 \qquad
 \|H^{1/2}(C-DP)\|_F=O(\sqrt{\log m/m}).
\]
These estimates hold uniformly on the same high-probability events, with constants selected before taking limits.

Now $B=(DD^\top)^{-1}D$ satisfies $BD^\top=I_p$ and $\|B\|_F=\sqrt R$. For any unit eigenvector $v$ of $D^\top H D$ with eigenvalue $\lambda\ge a/2$,
$Bv=HDv/\lambda$. Thus the part of $\langle B,C-DP\rangle$ in the right space $E$ is $o(1)$ by the weighted bound. The complementary part is at most
$\|B\|_F\|C-DP\|_F\|P(I-E)\|_F=o(1)$.
Also $D^\top B$ is the projector onto the true row space, which contains $E$. Hence $\langle B,DP\rangle=j+o(1)$. For rank zero the same conclusion is immediate. The posterior mean on this side therefore satisfies
\[
 \langle B,D-\mathbb E[Z\mid\text{observations}]\rangle\ge 1-o_P(1).
\]
This excludes success despite possible unconstrained components in the near-optimal fits. Full row rank is essential to the identity $BD^\top=I_p$ used here.

## 3. Sharp converse and a policy using single projections

The noiseless minimum eigenvalue on the true right space is maximized uniquely by $H_*=p(DD^\top)^{-1}/R$ among all positive semidefinite trace-$p$ precisions, by the weighted trace proof in the [panel theorem](theorem.md). At central counts, (1) and compactness imply that $b\ge L-w_m$ forces $Q/m$ to approach $H_*$ on that event. This rules out counts a fixed fraction below the leading count as well. At diverging counts with a negative standardized offset tending to minus infinity but ratio tending to one, the same competitive-path argument applies. On such paths the realized precision is bounded below after normalization. Dropping the regularization then changes $b$ by $O_P(1)$, since the two averages differ by $O_P(1/m)$ and their normalized precisions by $O(1/m)$. The unrestricted score has second moment $O(m)$.

The weighted trace and Gaussian completion argument (`floor.md`) now give exactly the upper success bound $\Phi(x/\rho)$ at $(mp/(2\sigma^2 R)-L)/\sqrt{mp/(\sigma^2R)}\to x$, including zero for an offset tending to minus infinity. For bounded counts the tilted likelihood on compact score sets is bounded above by $e^{C\|Z\|_F}$ and the initial exponential moment and concentration give failure. For the coordinate-only example $D=I_2$, the competitive precision is close to identity and diagonal. To see the diagonal upper bound directly, write $Q/m=I+\operatorname{diag}(a,-a)$. At a central deadline a competing path must have $\sqrt m\,|a|=O_P(1)$ there, since the noiseless squared strength is $1-|a|$ and signal perturbation is $O_P(m^{-1/2})$ near identity. For unit noise, the limiting fluctuation is the minimum eigenvalue of
\[
  \operatorname{sym}G+\tfrac{\sqrt m}{2}\operatorname{diag}(a,-a)
\]
up to $o_P(1)$ on those paths, by the Gaussian completion argument. The minimum eigenvalue is at most $(G_{11}+G_{22})/2-|G_{12}+G_{21}|/2$, with equality on balancing the two diagonal entries. The probability this upper bound is positive is $1/4$. For nonunit noise the controllable diagonal term is divided by $\sigma$, leaving the same maximum. For an advance allocation the [traceless-shift comparison](theorem.md) applies after restricting to competitive normalized precisions and gives the smaller isotropic value.

For attainment one may use the interior full-row pilot policy with a fixed floor below the smallest eigenvalue of $H_*$, or start with identity and use the unconstrained empirical inverse-square allocation with a feasible fallback. The latter requires no knowledge of the floor. The pilot grows and has normalized precision identity. Hence the main action approaches the positive definite $H_*$, and the final correction approaches it as well with high probability by the same pilot and batch exponents as in the panel theorem. This uses a large pilot and final correction in absolute terms, both $o(m)$. The exact implementation below transfers the policy and its terminal distribution to single projections. On the high side the terminal precision approaches a positive definite limit, so the usual posterior comparison proves success. Inversion proves the stated minimum.

For the coordinate example use the two fixed basis vectors with the [empirical diagonal optimizer](menu.md). In a final sublinear batch target the whole cumulative diagonal precision, rounding the numbers of rows to integers. At $I_2$ its desired shift is $O_P(m^{-1/2})$ from the pre-final estimate when sampling rows equally up to that batch. The remaining $\lceil m^{.72}\rceil$ observations suffice to correct it, and they change the average by $o_P(m^{-1/2})$. The optimizer at the terminal average therefore differs from the realized shift by $o_P(m^{-1/2})$ by local Lipschitz continuity. The optimizer cancels the diagonal imbalance to first order, by expanding the inverse-Gram formula in the menu example. Integer rounding costs $O(1/m)$ in the normalized precision. This gives the diagonal bound without a floor or a limiting cost-ratio assumption.

## 4. Exact implementation with at most $2p$ distinct settings per batch

Take any requested row precision $H_b$ of trace $p$ and an integer batch size $n\ge p$. The following identity is a finite-frame application of Schur-Horn. See [Cahill et al., *Constructing finite frames of a given spectrum and set of lengths*](https://arxiv.org/abs/1106.0921). We give a short construction because it also supplies the measurement schedule.
\[
 \sum_{i=1}^n p u_i u_i^\top=nH_b,\qquad \|u_i\|=1.
\]
Let $a_j=n\lambda_j(H_b)/p$. Allocate $n-p$ copies of unit eigenvectors with integer multiplicities $k_j\le\lfloor a_j\rfloor$. This is possible since $\sum a_j=n$. Form $p$ orthogonal rows from the same eigenvectors scaled by $\sqrt{a_j-k_j}$. Their squared lengths sum to $p$. While the remaining rows are not all unit, rotate the shortest and longest by a plane rotation making one row unit. Set it aside. The others are still mutually orthogonal and their average squared length is one. Orthogonal row operations preserve the sum of outer products. After at most $p-1$ rotations all rows have unit norm. Use deterministic tie breaking and a measurable eigenbasis, for instance by orthogonalizing the projected coordinate vectors within each eigenspace. Integer eigenvector copies and these $p$ rows give at most $2p$ settings in all.

If $y_i$ is the observed row, the sufficient score $\sum p u_i y_i$ has mean $nH_bD$ in centered coordinates and column covariance $\sigma^2 nH_b$. This is exactly the law of the batch score for $n$ full panels of precision $H_b$. Thus every adaptive policy using only batch sufficient statistics, with all batch sizes at least $p$, has the same posterior-mean distribution when implemented by these row projections. This finite identity does not require full row rank or any particular prior. The hypotheses on rank and cost ratios are used for optimality against arbitrary projection strategies. The numerical studies used full-panel sufficient statistics. This equivalence gives an implementation under the stated noise scaling and makes no assertion about physical sensing costs.

The schedule generator (`projections.py`) returns unit rows and integer multiplicities without allocating an array of length $n$. The tests (`test_projections.py`) explicitly expand representative sequences, including singular matrices, and compare the Gaussian likelihood for actual individual projection readings against the dense batch expression.
