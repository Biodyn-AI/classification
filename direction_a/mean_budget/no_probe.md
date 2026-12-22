> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# The observational posterior mean at a nonzero raw target

In the critical $3\times5$ rank-one experiment, let $\widehat T_0$ be the posterior mean of $T=W_{14}$ after observing the upper row and the three full anchor columns, with **zero experimental responses**. Fix a truth satisfying the interior conditions with $T_*=v_1\gamma_1\ne0$. Write $\omega$ for the vector of standardized Gaussian observational scores. Couple sample sizes by using the same $\omega$ at every $N$. There is a bounded function $C(\omega)$, nonzero almost surely, such that

\[
  (\log N)(\widehat T_0-T_*)\longrightarrow C(\omega)
  \quad\text{pointwise and in }L^2.
\]

In particular $E_*[(\widehat T_0-T_*)^2]\sim E_*[C^2]/(\log N)^2$, with $0<E_*[C^2]<\infty$. For every fixed $b>0$, the probability that the squared error is at most $N^{-b}$ tends to zero. Thus at this nonzero raw target the two smallest positive deterministic direct counts for polynomial tolerance $0<b<1$ are also the minima when zero is allowed. [Positive-count inversion](full_average.md)

## The signed limit

Use polar direction $e=(e_1,e_2)$, a perpendicular unit vector $e_\perp$, radial coordinate $0<r\le1$, and scale $1\le\rho\le2$. Let $w_j=l_j-vu_j$ for the standardized lower and upper observational scores in the two zero-upper anchors $j=2,3$. The observational likelihood calculation gives the weight

\[
 A(e,\rho;\omega)=\frac{F(\rho)\rho^2}{\beta^2[1+(e_\perp^\top v)^2]}
 \exp\!\left[-\frac{\sum_{j=2,3}(e_\perp^\top w_j)^2}
 {2[1+(e_\perp^\top v)^2]}\right],
 \qquad F(\rho)=\rho^{-5}e^{-(\beta^2+\gamma_1^2+\gamma_2^2)/(2\rho^2)}.
\]

Write $\mathcal A=\int A\,de\,d\rho$ for uniform angle and scale measures. For $Z\sim N(0,\rho^2/\beta^2)$ put

\[
 K(e,\rho)=\frac{\gamma_1 e_1}{\rho}\int_0^1
       E[Z\,{\bf1}_{\{\rho v+rZe\in[-1,1]^2\}}]\,dr,\qquad
 C(\omega)=2\frac{\int A(e,\rho;\omega)K(e,\rho)\,de\,d\rho}{\mathcal A}.
\]

In particular $|C|\le 2|\gamma_1|\sqrt{2/\pi}/|\beta|$. The radial integral has measure $dr$. The factor $r$ in the target mean cancels the $1/r$ in the observational density. Removing the cube indicator gives zero at every radius.

For the denominator, work on a fixed compact observational-score set and use the unnormalized radial factor $h_N(r)=Nr/(1+Nr^2)$ from the whitened likelihood. On $(\log N)^2/\sqrt N\le r\le1/(\log N)^2$, after extracting $dr/r$ and integrating out $z$, the angular and scale weight converges uniformly to $A$. Indeed $\sqrt N r\to\infty$, $r\to0$, the cube indicator tends to one on bounded nuisance sets, and the whitened Gaussian nuisance envelope controls their complement. The interval has logarithmic length $(\log N)/2+O(\log\log N)$. Its two omitted ends have mass $O(1+\log\log N)$ by integrating $h_N$. The denominator is therefore $(\mathcal A/2)\log N\,[1+o(1)]$. [Observational density and Gaussian envelope](full_average.md)

The shape-specific raw target mean after conditioning on its upper entry is $N\rho \bar x_4q_1/(1+N\rho^2)$. Its error is $(\gamma_1/\rho)r e_1z_\parallel+O_L((1+\|z\|)/\sqrt N)$, uniformly on the fixed score set, since the radial slope stretch is $\sqrt{r^2+1/N}$. The integrated remainder is $O_L((\log N)/\sqrt N)$. For every fixed $r>0$ the leading signed integrand converges to the one in $A K$. The longitudinal normal has limiting variance $\rho^2/\beta^2$, and only $\rho v+r z_\parallel e$ persists in the physical cube indicator. The cube faces have zero probability at fixed $r,e,\rho$ because $\rho v$ is strictly interior. The bound $r h_N(r)\le1$ and the integrable envelope $C_L(1+\|z\|)e^{-c_L\|z\|^2}$ justify passing under the integral over $0<r\le1$. These arguments hold along each convergent sequence of bounded scores, hence uniformly on each compact score set.

## Nonzero for almost every observation

$K$ is continuous in $e,\rho$ by the same boundary-null argument. At the direction $e=(1,0)$, let $\sigma=\rho/|\beta|$. The inner expectation equals

\[
 \sigma\left[
 \phi\!\left(\frac{1+\rho v_1}{r\sigma}\right)
 -\phi\!\left(\frac{1-\rho v_1}{r\sigma}\right)\right],
\]

where $\phi$ is the standard normal density. For each $r>0$ its sign is $-\operatorname{sgn}(v_1)$. At $e=(-1,0)$ the reversal of the truncation offsets is canceled by the change of sign of $e_1$. Thus $K$ has sign $-\operatorname{sgn}(T_*)$ and is bounded away from zero on two fixed angular neighborhoods of the two axial directions, uniformly in $\rho$ for this fixed truth.

To exhibit observational scores with a nonzero numerator, take $w_2=t(1,0)$ and $w_3=0$. Outside those two angular neighborhoods the weight is $O(e^{-ct^2})$ as $t\to\infty$. Inside arcs of width $1/t$ around the axes the weight is bounded below uniformly in $\rho$; these arcs have total mass at least $c/t$. The numerator has the strict axial sign for all sufficiently large $t$.

The numerator is real analytic in the four coordinates of $(w_2,w_3)$. Its complex extension follows by replacing each squared real linear form in $A$ by the square of the same complex linear form. The integrand is holomorphic and uniformly bounded on each compact complex-score set, since the angle and $\rho$ domains are compact and $K$ is bounded. A nontrivial real analytic function on $\mathbb R^4$ has a Lebesgue-null zero set. The two independent Gaussian residual vectors each have covariance $I+vv^\top$, so their joint law has a density. Thus $P_*(C=0)=0$. Coupling sample sizes as above implies the asserted failure probability for polynomial tolerance, since $(\log N)N^{-b/2}\to0$. [Mityagin, Proposition 0](https://arxiv.org/pdf/1512.07276)

## Averaging over the observational scores

Take $H=C_0\sqrt{\log N}$ and restrict $\|\omega\|\le H$. In the observational part of the growing-score representation take $\eta=1/8$, $r_0=N^{-3/8}$ and truncate the nuisance norm at $B_0\sqrt{\log N}$. On $r\ge r_0$ the observational likelihood then has relative error $O(N^{-1/8}\operatorname{polylog}N)$ on the truncated physical domain. [Growing-score representation](full_average.md)

On high radii, take absolute values in the signed numerator. The leading part is at most $C\mathcal A\int_0^1 dr$, after integrating $|z_\parallel|$ under its centered normal and dropping the cube indicator. The approximation and raw-mean remainder cost $o(\mathcal A)$, because the latter is polynomially small on the truncated box and the radial logarithmic length is $O(\log N)$. The high-radius denominator is at least $c\mathcal A\log N$. To see this, use $N^{-1/4}\le r\le N^{-1/8}$, $|z_\parallel|\le1$, and a transverse nuisance coordinate within one of its normal center. The center is $O(H)$, the cube includes this set for large $N$, its conditional normal probability is uniformly positive, and its radial logarithmic length is $(\log N)/8$. Choosing $B_0$ sufficiently large makes the nuisance tails negligible relative to $\mathcal A N^{-D}$ for any required fixed $D$.

At low radii the absolute shape-specific error on the truncated set is $O((r_0+N^{-1/2})\operatorname{polylog}N)=o(1/\log N)$. Its posterior weight can be arbitrary. Combining high and low radii proves $|(\log N)(\widehat T_0-T_*)|\le C'$ throughout the growing observational-score box. For unrestricted scores the raw predictor is bounded by $C|\bar x_4|$ because the slopes and $\rho$ are bounded. Its squared error times $(\log N)^2$ therefore has negligible integral outside the box for sufficiently large $C_0$, by the finite-dimensional Gaussian tail. Dominated convergence on the boxes and boundedness of $C(\omega)$ give the stated $L^2$ limit.

## Finite-count check

For the first historical truth and scores (`../nonzero_rank_check/predictions.json`), integration of $C$ gives $-0.083496$. This post-theorem calculation used 768 equally spaced angle midpoints and 40-point Gauss–Legendre rules for both $r$ and $\rho$. For an arbitrary angle the two ray distances $b_\pm$ to the cube replace $1\mp\rho v_1$ in the truncated-normal formula above. Independently, calling the original matrix likelihood integrator with zero direct responses, Sobol power 13, radial order 10 and seed 25789 gives $(\log N)(\widehat T_0-T_*)=-0.08977,-0.08446,-0.08379$ at $\log_2 N=24,72,144$, respectively. At the last size, an alternate Sobol power 11, radial order 8 and seed 7913 gives $-0.08077$; the last digits are sensitive to numerical integration. Finite matrix likelihood (`../nonzero_rank_check/nonzero.py`)
