# Fixed panels with correlated or non-Gaussian readings

This extension gives a sharp confidence budget even if the posterior jumps directly from rank zero to full recovery. Geometry enters through **all** the best lower-rank approximations in the experiment's own loss.

## A sufficient experiment class

Use the [anchor model and hypotheses](theorem.md), and $0<h<s_t$. Regard centered blocks as vectors when taking inner products. Let the independent identically distributed new panels have log likelihood ratio at $Z$ against $D$
\[
 -m K(Z)+\sqrt m\,\langle S_m,Z-D\rangle,\qquad
 S_m\Rightarrow G\sim N(0,\Sigma),\quad\Sigma\succ0 .
\]
Here $K$ is finite, continuously differentiable, strictly convex with minimum zero at $D$, and grows at least linearly outside a ball. For each bounded count assume the score is tight and the supremum of the likelihood ratio over all candidates is bounded in probability. The statement concerns a fixed centered experiment, so fix $T_0$ when the response law depends on it. The model includes

* an arbitrary Gaussian covariance $\sigma^2 H^{-1}$ on vectorized observations, with $K(Z)=\|Z-D\|_H^2/(2\sigma^2)$ and $\Sigma=H/\sigma^2$,
* independent binary readings with logits $T_0+Z$, and independent counts with log rates $T_0+Z$.

Indeed in a full natural exponential family the centered statistic is the normalized sum of deviations of the sufficient statistic from its expectation. The loss is the log partition function minus its tangent at truth. For Bernoulli and Poisson, respectively, use $\log(1+e^u)$ and $e^u$ per cell. All true logits or log rates are finite. The second derivatives are positive on compact sets, and each centered loss grows at least linearly at both ends.

## Theorem 2

Put $\mathcal M_i=\arg\min_{\operatorname{rank}Z\le i} K(Z)$, $\gamma_i=\min_{\operatorname{rank}Z\le i} K(Z)>0$ for $0\le i<t$, and
\[
 m_*=\max_{i<t}\frac{L_t-L_i}{\gamma_i},\qquad
 b_i=\frac{m_*\gamma_i-(L_t-L_i)}{\sqrt{m_*}},\qquad
 T_N=\max_{i<t}\frac{\sup_{B\in\mathcal M_i}\langle G,B-D\rangle-b_i}{\gamma_i}.
\]
With $q_{1-\delta}$ denoting the ordinary quantile, the minimum fixed count is
\[
 \boxed{m_{\delta,h}=m_*+\sqrt{m_*}\,q_{1-\delta}(T_N)+o(\sqrt{m_*}).}
\]
The success probability at $m=m_*+x\sqrt{m_*}+O(1)$ is $\Pr(T_N<x)+o(1)$ for fixed $x$. Keeping $b_i$ at their current values avoids a convergence assumption on competing anchor scales. If one constraint dominates by more than the square-root scale and has a unique best approximation $B$, the correction is a normal quantile with standard deviation $\sqrt{(B-D)^\top\Sigma(B-D)}/\gamma_i$. If several constraints are close, the full correlated maximum matters.

## Proof

Compactness of each minimizer set follows by growth of $K$. Its members have rank exactly $i$. Otherwise adding a small multiple of a coordinate matrix along a nonzero negative gradient component strictly improves the fit while keeping the rank feasible. Distinct indices therefore give disjoint compact sets. In particular $\mathcal M_t=\{D\}$ on adding the true layer with $\gamma_t=0$.

For $m\to\infty$ and $m=O(\ell_t)$, the rank partition and ball argument of [equations (3)–(5)](theorem.md) work on bounded sets since $K$ is locally Lipschitz. Outside a sufficiently large ball, on bounded score events, the likelihood loses an arbitrarily large constant times $m$ against zero. This also suppresses the first moment by the anchor bounds. In the top layer use the unrestricted loss, whose unique minimizer is $D$ at zero noise. Thus the relevant scores, up to $o_P(\sqrt m)$, are
\[
 -L_i-m\gamma_i+\sqrt m\,\sup_{B\in\mathcal M_i}\langle S_m,B-D\rangle .
\]
For the upper bound maximize the perturbed likelihood on each rank constraint. By compactness, as $m$ diverges the maximizers approach $\mathcal M_i$ uniformly on bounded score sets. Their deterministic excess loss is nonnegative, so evaluation of the random term on the limiting set gives the upper expansion. A radius-$m^{-2}$ ball around a maximizing member of $\mathcal M_i$ gives the lower bound with $O_P(\log m)$ loss. No curvature assumption on the rank-constrained minimizers is needed.

For an arbitrary diverging sequence of counts in range, subtract the largest deterministic score and divide differences by $\sqrt m$. Pass to a subsequence where all offsets converge, discarding minus infinities. For a limiting score vector $g$, the remaining maximum is the convex Lipschitz function
\[
 \max_i\max_{B\in\mathcal M_i}\{c_i+\langle g,B-D\rangle\}.
\]
It is differentiable Lebesgue almost everywhere. All maximizing slopes there coincide, giving a unique maximizing matrix and index. The nonsingular Gaussian law charges only differentiability points with probability one. On a representation with almost sure score convergence, any fixed neighborhood of this matrix excludes all other near maximizers eventually, by a positive gap on the compact complement at the fluctuation scale. The same integral and first-moment bounds therefore force the posterior mean to approach the maximizing matrix in distribution, with the corresponding joint selection probabilities. Equivalently one can restrict to bounded score sets separated from exceptional ties, then exhaust the probability. This argument also handles the discrete sufficient statistics of binary panels.

Every lower-rank maximizer is at least $s_t$ from truth in Frobenius norm. Hence success requires the true layer to win. In the proposed window its advantages over competitors divided by $\sqrt{m_*}$ are $b_i+x\gamma_i-\sup_{B\in\mathcal M_i}\langle S_m,B-D\rangle+o_P(1)$. For clarity on quantiles, the limiting maximum defining $T_N$ on each subsequence has an atomless law. It is a convex maximum of affine functions with slopes bounded away from zero. At differentiability points the gradient is nonzero, while a positive-measure level set would have a density point with zero derivative. Its CDF increases strictly between the endpoints of its support by continuity of the function, connectedness and full Gaussian support. At least one $b_i$ is zero and all are nonnegative, so the quantiles are bounded above and below uniformly. This proves the moving-quantile formula by subsequences. For any diverging sequence further below the window, the maximizing deterministic constraint beats the true layer by $\gg\sqrt m$. At bounded counts the prior concentrates at zero and the likelihood is bounded above in the stated Gaussian, Bernoulli and Poisson examples. For the general class at a fixed bounded count, a linear exponential tilt needs control of the prior tails if the likelihood is unbounded. The fixed-count supremum condition in the hypotheses supplies the bound. This excludes all earlier successes and proves minimality without monotonicity.

## Example where a single weakest-direction formula fails

Let $D=I_2$, $\sigma=1$, and take a precision with
\[
 \|A\|_\epsilon^2=\|A-\tfrac12\operatorname{tr}(A)I_2\|_F^2
                         +\tfrac\epsilon2\operatorname{tr}(A)^2,\quad \epsilon>0 .
\]
Rank zero has $\gamma_0=\epsilon$. For a rank-one fit of trace $z$ its squared norm is at least $z^2$, with equality for $zuu^\top$ and unit $u$. Minimizing $[z^2+\epsilon(2-z)^2]/2$ gives $\gamma_1=\epsilon/(1+\epsilon)$. Hence
\[
 m_*=\epsilon^{-1}\max\{\ell_1+\ell_2,(1+\epsilon)\ell_2\}.
\]
At homogeneous $p=r=2,q=5$ the cost ratio tends to $1/2$. For $\epsilon=1/4$ the two candidate counts are asymptotic to $12\log n$ and $10\log n$. The zero fit controls, and rank one is skipped. At $\epsilon=1/2$ both constraints contribute to the confidence correction. For a larger fixed $\epsilon$ only rank one controls. The precision is positive definite in every case.

The [finite menu theorem](feedback/menu.md) allows a different Gaussian sensor after every previous observation.
