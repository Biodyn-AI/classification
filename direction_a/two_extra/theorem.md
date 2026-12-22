# Two spare directions and the cost of recovering a second component

## Experiment and assumptions

All dimensions are fixed. A rank-$d$ observational truth has $d$ measured upper rows and $p\ge2$ lower rows. There are $k$ complete anchor columns and $K$ additional columns with measured upper entries only. Fit rank at most $d+2$ in the aligned factor model
\[
 W_{Uj}=R b_j,\qquad W_{Lj}=Q b_j+A c_j,\qquad A\in\mathbb R^{p\times2}.
\]
In the reference prior, $R$ is invertible with singular values in a fixed compact subset of $(0,\infty)$, $Q$ is uniform on a bounded cube, and $A$ has constant density on its operator-norm unit ball. All these variables and the right columns $b_j\sim N(0,I_d), c_j\sim N(0,I_2)$ are independent. A joint change of density bounded above and below by positive constants preserves the results. For homogeneous precisions a separate derivation also covers independent standard Gaussian entries in $A$. This specification fixes the prior mass around lower-rank representations. A prior that vanishes there may give different budgets.

At the anchor truth $W_{Uj}=x_j$, $W_{Lj}=Vx_j$. Profiles are uniformly bounded and $VR$ stays uniformly inside the slope cube. Each upper entry is measured with precision $N$. Each complete column $j$ has lower precision $1\le n_j\le N$, common to its $p$ rows. All errors are independent Gaussian. A group of $d$ complete columns has smallest profile singular value bounded away from zero and all precisions at least $n_0\to\infty$. Other profiles may vanish or approach collinearity. The missing block has baseline $T_0=V X_{\rm miss}$. Changes there leave the observational experiment identical. Write $Z=W_{L,{\rm miss}}-T_0$ and use the Frobenius norm on blocks. The posterior still integrates over all factors. Known upper profiles can also be conditioned on, in which case the upper prediction error terms below drop out.

## The two costs

Set $h_j=\tfrac12\log n_j$, $b_j(u)=\min(u,h_j)$ in this display and define
\[
\begin{aligned}
 F(u)&=\sum_j b_j(u)-\tfrac12\log\det\!\left(I_d+
              \sum_j e^{2b_j(u)}x_jx_j^\top\right),\\
 I(s)&=\int_0^\infty\exp[F(u)-s u]\,du,\\
 \ell_1&=\log I(p+1),\qquad \ell_2=\log I(p-1).
\end{aligned}
\]
These costs are specified up to bounded additive terms. Here $\ell_2$ is the **additional** cost after the first direction. Both directions together cost $\ell_1+\ell_2$. The larger singular value getting away from zero costs $\ell_1$, and $\ell_2\ge\ell_1$. Throughout the prediction theorems require the relevant diverging costs to be $O(\log n_0)$.

For fixed profiles the expression can be evaluated by sorting complete columns by decreasing precision and deleting each that adds a linearly independent upper direction until the span has been exhausted. Sort the remaining half-log-precisions as $a_1\ge a_2\ge\cdots$, padding with zeros. For either positive integer $s=p+1,p-1$,
\[
 \log I(s)=\sum_{i>s}a_i+\log(1+a_s-a_{s+1})+O(1).
\]
For measured or weak profiles use the full determinant. Plugging the measured upper means into $F$ changes each log integral by $O_P(1)$. Indeed the matrix of weighted columns augmented by $I_d$ has smallest singular value at least one before and after substitution. Its perturbation norm at every $u$ is at most $(\sum_j N\|\hat x_j-x_j\|^2)^{1/2}=O_P(1)$. The ratios of corresponding singular values are bounded in probability in both directions. For fixed profiles the Cauchy–Binet expansion and the maximum-weight independent basis give the deletion rule. The remaining exponential has a plateau of length $a_s-a_{s+1}$ and integer slopes of magnitude at least one off it.

### Proof of the radial calculation

Write $r_1\ge r_2$ for the singular values of $A$. Conditional on $R,Q,A$ and the upper observations, each lower column is normal with covariance $AA^\top+QCQ^\top$ and upper-induced mean $QNCR^\top\bar x_j$, where $C=(I+NR^\top R)^{-1}$. The correction $QCQ^\top=O(N^{-1})$ is dominated by the lower noise covariance. In the left singular basis of $A$, rotate the slope difference $QR^{-1}-V$ and integrate its $p$ rows. In a direction of squared radius $r^2$ the Gaussian slope precision, up to fixed constants and the compact support regularization, is
\[
 I_d+\sum_j \frac{n_j}{1+n_jr^2}x_jx_j^\top .
\]
On bounded standardized observational-error events, whitened residuals differ from the corresponding deterministic slope residuals by a bounded vector. Upper and lower Gaussian envelopes result by changing the quadratic constants. After whitening each slope row the upper envelope has Gaussian tails in its coordinates $z$, while the interior assumption supplies a fixed ball for the lower bound. Jacobians from the $p-2$ directions of radius zero are independent of both radii and cancel from probabilities. Each nonzero radius supplies the reciprocal square-root slope determinant and the factors $(1+n_jr^2)^{-1/2}$. The log of their product, after removing the common factors $\prod_j n_j^{-1/2}$, is $F(-\log r)+O(1)$ uniformly on $0<r\le1$.

Lebesgue measure for real $p$-by-two matrices has radial factor $(r_1r_2)^{p-2}(r_1^2-r_2^2)\,dr_1dr_2$, with normalized orthogonal angular measures. In log radii $0\le u\le v$, the remaining normalizer is therefore comparable to
\[
 \iint_{u\le v} e^{F(u)-(p+1)u}e^{F(v)-(p-1)v}
                         (1-e^{-2(v-u)})\,du\,dv .
\]
It is between constant multiples of $I(p+1)I(p-1)$. Ignoring the final factor, ordering retains at least half the product integral. Swapping an unordered pair increases its weight by assigning the larger penalty $p+1$ to the smaller log radius. Now shift $v$ up by one. Each log integrand changes by a bounded amount because $F$ is uniformly Lipschitz (the diagonal leverage scores in the derivative of the regularized log determinant lie in $[0,1]$). The last factor is now bounded below. If $u$ is restricted to a fixed interval near zero, the same argument leaves an integral comparable to $I(p-1)$; if both radii are restricted to separated fixed intervals near macroscopic values, it leaves order one. Division by the unrestricted normalizer proves the relative shell costs.

The same calculation for any fixed $2\le r\le p$ redundant columns gives ordered penalties $p+r+1-2i$, $1\le i\le r$. Sorting retains at least $1/r!$ of the product integral. Shifting the ordered log radii by $0,1,\ldots,r-1$ bounds every Vandermonde factor below. A single missing entry can be changed with only the largest direction macroscopic, so its cost becomes $\log I(p+r-1)$. The block prediction theorem below is proved for two redundant directions.

## From factor radii to prediction

Write $\Pi$ for the anchor posterior and $a=e^{-\ell_1}$, $b=e^{-\ell_2}$. All comparisons below have tight random constants, since standardized anchor-score boxes with arbitrarily high probability suffice. For arbitrarily large fixed integers $J$, with $J$ sufficiently large for the stated costs,
\[
 E_\Pi\|Z\|^J\lesssim a,\qquad E_\Pi\,\sigma_2(Z)^J\lesssim ab .
 \tag{1}
\]
The second statement concerns $K\ge2$. To see it, project off the leading left singular vector of $A$. The witness group bounds a slope error in the remaining directions by $C(r_2+n_0^{-1/2})(1+\|z\|)$. Gaussian fluctuations of all finitely many missing entries obey the same scale after projection. Projection leaves an error at least as large as $\sigma_2(Z)$. In the full space the corresponding bound uses $r_1$. Integrating $r_1^J=e^{-Ju}$ costs at most $O(I(p-1))$ before normalization because $F(u)\le ku$. For $r_2^J=e^{-Jv}$ the entire ordered integral is $O(1)$ for $J$ sufficiently large because $u\le v$. Finite powers of $z$ are harmless under the Gaussian upper envelope; $n_0^{-J/2}\lesssim ab$ follows by increasing $J$. This proves (1). The same estimates hold for first moments restricted to tails by increasing $J$ once more.

A fixed interval around a changed scalar entry has a density component at least $c a$ there. Retain a macroscopic first radius and a positive-measure angular cap projecting onto the target row. The conditional scalar Gaussian variance is then bounded below, and its mean is bounded on an interior slope ball. The moment bound gives the matching upper mass for intervals separated from the baseline.

For a block, fix a rank-one matrix $U_1$ and a rank-two matrix $U_2$. For small $\epsilon$ with $n_0^{-1/2}=o(\epsilon)$ there are finite fixed powers $C_1,C_2$ such that
\[
 \Pi(\|Z-U_1\|\le\epsilon)\gtrsim a\epsilon^{C_1},\qquad
 \Pi(\|Z-U_2\|\le\epsilon)\gtrsim ab\epsilon^{C_2}. \tag{2}
\]
For $U_1$ keep a fixed first-radius shell; for $U_2$ keep two macroscopic separated radii. Restrict the leading left frame to an $O(\epsilon)$ neighborhood of a fixed frame for the prescribed target. This costs only a fixed power of $\epsilon$ under Haar measure. Take an $O(\epsilon)$ ball for the whitened slope around the true slope. Its lower likelihood envelope is positive there. At fixed shape the independent missing-column right factors can realize the target using those macroscopic directions with uniformly bounded coefficients. Put standard-normal right scores in $O(\epsilon)$ balls around such values, with the unused coefficient close to zero in the rank-one construction. The conditional upper errors are $O_P(N^{-1/2})$ and can be restricted to fixed-score balls. These operations cost only powers of $\epsilon$ and preserve the radial estimates. The proof uses the isotropic reference prior; a bounded joint tilt preserves all mass and moment inequalities.

## Direct Gaussian budgets

One scalar reading of $T$ has variance $\sigma^2$; a block replicate observes *every* entry with independent variance $\sigma^2$. Replicates are independent of each other and of the anchors. Fix miss probability $0<\delta<1$; success is measured under the specified changed truth using the actual posterior mean. For either case put
\[
 B(L,D,\delta)=
 \frac{L+\sqrt{2L}\,\Phi^{-1}(1-\delta)+o(\sqrt L)}{D}.
 \tag{3}
\]
All minimum counts in this note allow arbitrary deterministic nonnegative integer counts. These are budgets for the specified posterior under anchor-induced shrinkage.

**One entry.** For a fixed change $\Delta\ne0$, tolerance $0<h<|\Delta|$, and $\ell_1\to\infty$, the minimum count is $B(\ell_1,\Delta^2/(2\sigma^2),\delta)$. The neighborhood of the alternative has mass $a$ up to polynomial factors in the new count. Equation (1) bounds prior mass away from a shrinking baseline neighborhood. Comparing the two Gaussian likelihoods gives success $\Phi(z)$ when $(mD-\ell_1)/\sqrt{2mD}\to z$. The same likelihood comparison, using (2), is given for the harder block case below. For equal counts $n$ and $q=k-d$,
\[
 \ell_1=\tfrac12(q-p-1)_+\log n+
        {\bf1}_{q=p+1}\log\log n+O(1).
\]
A bounded cost supplies no diverging anchor-imposed threshold.

**A genuinely rank-two change.** Let the true centered missing block be $D_*$, with fixed singular values $s_1>s_2>0$ and all other singular values zero. Let $D_{(1)}$ be its unique best rank-one Frobenius approximation. Assume $\ell_1\to\infty$ and $\ell_2=O(\log n_0)$. For any fixed $0<h<s_2$, the minimum number of full-block replicates needed for error at most $h$ with probability at least $1-\delta$ is
\[
 \boxed{\quad B\!\left(\ell_2,\frac{s_2^2}{2\sigma^2},\delta\right).\quad} \tag{4}
\]
At finite standardized offset $z$, the centered posterior mean converges in distribution to $D_{(1)}$ with probability $\Phi(-z)$ and to $D_*$ with probability $\Phi(z)$. In this window the strongest singular component is already recovered. The information per replicate still needed is the squared *weaker* component divided by twice the noise variance. In the equal-precision case
\[
 \ell_2=\tfrac12(q-p+1)_+\log n+
          {\bf1}_{q=p-1}\log\log n+O(1).
\]
The condition $\ell_1\to\infty$ ensures that an earlier finite count cannot succeed merely because a mean of several rank-one matrices happens to have rank two. Full-block measurements, isotropic noise, and a fixed singular-value gap are used in (4).

### Proof of the block transition and minimum count

In centered coordinates the sufficient statistic is $Y=D_*+\sigma G/\sqrt m$ for a matrix of independent standard normals. Use the likelihood with maximum one, $L_m(U)=\exp[-m\|Y-U\|^2/(2\sigma^2)]$. Let $S_m=\log[L_m(D_*)/L_m(D_{(1)})]$. Its exact distribution has mean $mD$ and variance $2mD$, $D=s_2^2/(2\sigma^2)$. The maximum log likelihood over rank at most one differs from $\log L_m(D_{(1)})$ by $O_P(1)$. Indeed the map to the leading singular component is smooth in a neighborhood of $D_*$; the leading eigenvalue of $YY^\top$ is simple and its second derivatives are bounded there. Taylor-expanding the squared distance to the rank-one set gives the same value and gradient as $\|Y-D_{(1)}\|^2$ at $D_*$. Their difference is $O_P(1/m)$. This is the point where a tied singular value matters.

For $m\to\infty$, $m=O(\ell_2)$, split centered parameter space into a ball $\|U\|\le m^{-2}$, a layer outside the ball with $\sigma_2(U)\le m^{-2}$, and its complement. Markov's inequality and (1) bound the layer mass by $a\,m^{O(1)}$ and the complement by $ab\,m^{O(1)}$. Fixed dimension puts layer points within $O(m^{-2})$ in Frobenius norm of rank at most one. Even for unbounded $U$, the distance-to-set inequality bounds the layer likelihood by the best rank-one likelihood times $e^{O_P(1)}$, using $\|Y\|=O_P(1)$. The ball contributes at most $L_m(0)e^{o_P(1)}$. From (2), balls of radius $m^{-2}$ around $D_{(1)}$ and $D_*$ give lower bounds $a\,m^{-O(1)}L_m(D_{(1)})e^{-o_P(1)}$ and $ab\,m^{-O(1)}L_m(D_*)e^{-o_P(1)}$ for the common normalizer.

Choose $\log m\ll w_m\ll\sqrt m$. When $S_m<\ell_2-w_m$ the complement has negligible posterior weight against the local rank-one lower bound; $\log L_m(D_*)=O_P(1)$. Among layer points, every fixed neighborhood complement of $D_{(1)}$ loses a fixed positive amount of squared approximation quality by uniqueness, compactness after a tail cutoff, and $Y\to D_*$. Relative to the same local lower bound its weight tends to zero. In the final window the baseline ball also loses, since
\[
 \log[L_m(D_{(1)})/L_m(0)]-\ell_1
 = m s_1^2/(2\sigma^2)-\ell_1+O_P(\sqrt m)\to+\infty
\]
with a margin proportional to $\ell_2$. Here $\ell_1\le\ell_2$ and $s_1>s_2$. The posterior mean therefore tends to $D_{(1)}$ on the low side of that window.

When $S_m>\ell_2+w_m$, the layer loses against the local rank-two lower bound. The baseline is again negligible. Within the complement, fixed distance from $D_*$ costs $e^{-c m}$, which dominates the polynomial mass ratio to the rank-two lower bound. Thus the posterior mean tends to $D_*$ there. The probability of the intervening likelihood band vanishes. For these concentration-to-mean conclusions one may control tails directly: the ball of small fixed radius about zero has anchor mass $1-o_P(1)$ by (1), so the normalizer is at least $e^{-C m}$ on events where $\|Y\|$ stays bounded. For any sufficiently large fixed $R$, the Gaussian likelihood times $\|U\|$ on $\|U\|>R$ is exponentially smaller. This also justifies taking means outside the central window.

For smaller diverging counts below the final window the complement still loses on $S_m<\ell_2-w_m$. The posterior mean approaches the segment between zero and $D_{(1)}$, even if the baseline still carries weight. Every point of this segment is at least distance $s_2$ from $D_*$. Bounded counts retain the baseline by (1) and the strictly positive likelihood there. Inverting the transition at two counts offset by $\pm\epsilon\sqrt{\ell_2}$ from (4), and excluding smaller counts along subsequences by the same bounds, proves the minimum without assuming finite-sample monotonicity. The equal-precision companion note also examines early stopping. The numerical comparisons use fixed counts.

