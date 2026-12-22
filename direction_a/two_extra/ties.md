> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Recovering two equally strong missing components

Consider the whole-block Gaussian experiment and anchor-factor prior of [the two-cost theorem](theorem.md). Each replicate measures every entry of the missing \(p\times K\) lower block in independent noise of variance \(\sigma^2\). Center the block at its observational baseline. Suppose its true value is \(D=sUV^\top\), where \(s>0\) is fixed and \(U\in\mathbb R^{p\times2},V\in\mathbb R^{K\times2}\) have orthonormal columns. Thus the two nonzero singular values coincide. The anchor costs are \(\ell_1=\log I(p+1)\), \(\ell_2=\log I(p-1)\) up to bounded additive terms. Assume \(\ell_2\to\infty\) and \(\ell_2=O(\log n_0)\) as in that theorem. All counts here are deterministic.

Put \(K_s=s^2/(2\sigma^2)\) and \(x_m=(mK_s-\ell_2)/\sqrt{2mK_s}\). For \(x_m\to x\in\mathbb R\), at every fixed accuracy radius \(0<h<s\), the success probability of the actual posterior mean converges to
\[
 P_{\rm tie}(x)=\Phi(\sqrt2 x)
                 -\frac{e^{-x^2/2}}{\sqrt2}\,\Phi(x).
\tag{1}
\]
Its expected squared Frobenius error converges to \(s^2[1-P_{\rm tie}(x)]\). When recovery fails in this window, the mean converges in distribution to a **random** optimal rank-one matrix \(sU vv^\top V^\top\). Its line \(\operatorname{span}(v)\) is uniform among lines of the two-dimensional signal space and independent of which endpoint is selected in the limit. On the other event the mean converges to \(D\). At the central budget the limiting success is \((1-1/\sqrt2)/2\), approximately **0.14645**. The sign and size of experimental noise decide which of the equally strong components looks harder to recover.

If also \(\ell_1\to\infty\), the minimum over **all deterministic nonnegative counts** for success at least \(1-\delta\), \(0<\delta<1\), or for expected squared error at most \(\delta s^2\), equals
\[
 m_\delta=\frac{\ell_2}{K_s}
 +\frac{\sqrt{2\ell_2}}{K_s}\,P_{\rm tie}^{-1}(1-\delta)
 +o(\sqrt{\ell_2}).
\tag{2}
\]
The terminal window itself requires only divergence of \(\ell_2\). When \(\ell_1\) stays bounded, low-confidence success can occur with a single observation because a mean of rank-one states can have full rank within the two-dimensional subspace. The one-panel argument (`geometry.md`) applies also to equal singular values.

## Separation of the first cost

Let \(F(u)\) be the geometric log integrand in the definition \(I(a)=\int_0^\infty\exp[F(u)-au]du\). With \(k\) fixed complete anchor columns, \(F(u)\le ku\): each capped half-log precision is at most \(u\) and the determinant in the denominator is at least one. For \(a=p-1\), take \(t=1/(k+2)\). Hölder's inequality gives
\[
I(a+2)\le I(a)^{1-t} I(a+2/t)^t,
\qquad I(a+2/t)\le (a+2/t-k)^{-1}.
\]
Consequently \(\ell_2-\ell_1\ge t\ell_2-O(1)\). This deterministic separation holds for the heterogeneous precisions and weak upper profiles of the two-cost theorem. At the second-component transition it makes the zero block exponentially less credible than the best rank-one block. It requires no additional assumption on the difference of costs.

## The likelihood comparison for a repeated singular value

Write \(Y=D+\epsilon G\) for the panel average, \(\epsilon=\sigma/\sqrt m\), and \(G\) a matrix of independent standard normals. Denote the two largest singular values of \(Y\) by \(b_1\ge b_2\), its best rank-one matrix by \(Q(Y)\), and \(H=\operatorname{sym}(U^\top G V)\). The first-order perturbations of the tied singular values are the ordered eigenvalues \(\lambda_+\ge\lambda_-\) of \(H\):
\[
 b_1=s+\epsilon\lambda_++O_P(\epsilon^2),\qquad
 b_2=s+\epsilon\lambda_-+O_P(\epsilon^2).
\tag{3}
\]
To verify (3), expand \(YY^\top\) in the \(U\) subspace and its complement. The first block is \(s^2 I_2+2s\epsilon H+O_P(\epsilon^2)\). The off-diagonal block is \(O_P(\epsilon)\); the remaining eigenvalues are separated from \(s^2\) by a fixed gap. Eliminating that complementary block in the eigenvalue equation changes the effective two-by-two block by \(O_P(\epsilon^2)\). The within-subspace leading eigenline thus converges, jointly with the perturbations, to the top eigenline of \(H\), which is simple almost surely. Its right singular direction follows from \(Y^\top u/b_1\). It follows that \(Q(Y)\Rightarrow sU v_+v_+^\top V^\top\), where \(v_+\) spans that eigenline. This Gaussian perturbation is an instance of the classical singular-value limit at a matrix with repeated singular values. [Eaton and Tyler, *The Asymptotic Distribution of Singular-Values*](https://doi.org/10.1006/jmva.1994.1041)

Let \(L_m(B)=\exp[-m\|Y-B\|_F^2/(2\sigma^2)]\) and compare the likelihood at the truth to the best rank-one likelihood. All singular values of \(Y\) beyond the second are \(O_P(\epsilon)\). Since \(\|Y-D\|_F^2=O_P(\epsilon^2)\), (3) gives
\[
 S_m=\log[L_m(D)/L_m(Q(Y))]
   =mK_s+\sqrt{2mK_s}\,\lambda_-+O_P(1).
\tag{4}
\]
The diagonal entries of \(H\) are independent \(N(0,1)\), its off-diagonal entry is an independent \(N(0,1/2)\). Equivalently \(\lambda_-=(Z_0-\sqrt{Z_1^2+Z_2^2})/\sqrt2\) for three independent standard normals. The angle of \((Z_1,Z_2)\) determines the leading eigenline and is independent of its radius and \(Z_0\). Hence the eigenline is independent of \(\lambda_-\). With \(\phi,\Phi\) the standard normal density and cdf, the limiting chance of \(S_m>\ell_2\) is
\[
\int_0^\infty r e^{-r^2/2}\Phi(\sqrt2x-r)dr
=\Phi(\sqrt2x)-\int_0^\infty e^{-r^2/2}\phi(\sqrt2x-r)dr
=P_{\rm tie}(x).
\]
The last equality completes the square; the integral representation gives strict monotonicity, continuity, and limits zero and one. Because \(\lambda_-\) has a continuous density, adding or subtracting a deterministic \(w_m\) with \(\log m\ll w_m\ll\sqrt m\) leaves this limit unchanged.

## How the posterior selects one random dyad

Work on a fixed bounded anchor score box and let \(a=e^{-\ell_1}, b=e^{-\ell_2}\). The [stratified prior bounds](theorem.md) give mass at most \(a\operatorname{poly}(m)\) outside \(\|B\|_F\le m^{-2}\), and at most \(ab\operatorname{poly}(m)\) outside the tube \(s_2(B)\le m^{-2}\). These upper bounds also apply to the integrand weighted by \(1+\|B\|_F\), by the projected Gaussian moment calculation in the equal-precision proof (`geometry.md`): for unequal precisions the projected conditional scale is \(r_2+n_0^{-1/2}\), while a full-norm factor costs bounded Gaussian moments because the leading left radius is at most one. An arbitrarily high power of the smaller radius controls both ordered radial coordinates. For a Gaussian left factor at equal precision the same assertion follows from its Gaussian tail.

A local ball of radius \(m^{-2}\) at \(D\) has mass at least \(ab m^{-C}\). A ball of the same radius at \(Q(Y)\) has mass at least \(a m^{-C}\) with probability tending to one. For the latter, on \(s/2\le b_1\le2s\) the rank-one targets form a compact set. In the local construction, the left-frame cap has the same Haar volume in every orientation, the required right Gaussian means remain in a fixed compact interval, and the whitened slope is restricted to an interior ball. Thus the constants and powers are uniform over this compact set. Both local likelihoods vary by \(e^{o_P(1)}\) on their respective balls since \(Y=O_P(1)\). The cost condition gives \(n_0^{-1/2}=o(m^{-2})\) at \(m=O(\ell_2)\).

The likelihood within the thin tube is at most \(L_m(Q(Y))e^{o_P(1)}\). Indeed each tube point is within \(C m^{-2}\) of a rank-one matrix, and the optimum distance is bounded in probability. Below \(S_m\le\ell_2-w_m\) the integral outside the tube is negligible against the rank-one local ball. Above \(S_m\ge\ell_2+w_m\) the tube *outside the zero ball* is negligible against the rank-two local ball, since its prior cost is \(a\operatorname{poly}(m)\). The zero ball is negligible on either side of the central window relative to the rank-one ball: the log ratio \(\log[L_m(Q(Y))/L_m(0)]=m b_1^2/(2\sigma^2)=mK_s+O_P(\sqrt m)\) exceeds \(\ell_1\) by a fixed positive fraction of \(\ell_2\). On the high side, outside the tube every fixed separation from \(D\) incurs further likelihood loss \(e^{-c m}\). It follows that the posterior mean tends to \(D\) there.

For the low side the required likelihood gap is smaller than in the distinct-strength case. For every rank-one matrix \(C\) there is an exact bound
\[
 \|Y-C\|_F^2-\|Y-Q(Y)\|_F^2
 \ge \frac{b_1-b_2}{b_1}\,\|C-Q(Y)\|_F^2. \tag{5}
\]
Write \(C=\rho uv^\top\), \(Q=b_1u_*v_*^\top\) with unit vectors, and \(c=(u^\top u_*)(v^\top v_*)\). The remaining part of \(Y\) has norm \(b_2\), so \(u^\top Yv\le b_1 c +b_2(1-c)\), using \(\sqrt{(1-\alpha^2)(1-\beta^2)}\le1-\alpha\beta\). Expanding both sides of (5) proves it, including \(C=0\). For tube points a distance at least \(\eta>0\) from \(Q(Y)\), their nearest rank-one approximants remain at least \(\eta/2\) away. By the triangle inequality the squared-error gap is at least \((b_1-b_2)\eta^2/(4b_1)-O_P(m^{-2})\): apply the distance inequality to the infimum over the excluded set, where the relevant comparison distances are bounded in probability. From (3), \(\sqrt m(b_1-b_2)\) converges in law to \(\sigma(\lambda_+-\lambda_-)>0\) almost surely. Therefore \(m(b_1-b_2)/\log m\to_P\infty\); no lower bound by a *fixed* gap is asserted. The likelihood loss dominates every fixed polynomial factor arising from the prior masses. Once the zero ball and the off-tube mass have lost, this proves that the actual posterior mean is within \(o_P(1)\) of \(Q(Y)\) on the low side. The conditional noise almost surely breaks the tie strongly enough to select a single dyad.

The anchor score boxes exhaust the observational law and the bounded joint tilts preserve all comparisons. Fourth moments of the full-count posterior mean are bounded uniformly, as in the Gaussian shape update in the companion proof (`geometry.md`). Since the distance from \(D\) to every member of the limiting dyad orbit is exactly \(s\), convergence of the success and MSE yields (1).

## Excluding earlier deterministic counts

For a diverging sequence below the window, with \((mK_s-\ell_2)/\sqrt m\to-\infty\), the off-tube mass still loses by (4). Without discarding the zero ball, apply (5) to the remaining part of the tube outside any fixed neighborhood of \(Q(Y)\). Its weighted prior mass is at most \(a\operatorname{poly}(m)\); the local denominator at \(Q(Y)\) has mass at least \(a m^{-C}\). The mean thus approaches the segment \([0,Q(Y)]\) in probability. Every member of the limiting segment stays at distance at least \(s\) from \(D\). In particular success vanishes and the MSE has lower limit at least \(s^2\). If counts stay bounded and \(\ell_1\to\infty\), the first moment estimate on the anchor prior and the positive bounded-count likelihood at zero make the mean approach zero instead. These arguments also cover the unupdated anchor mean. Perturb the proposed count in (2) by \(\pm\eta\sqrt{\ell_2}\). The terminal limit gives strict slack on either side, and the subcritical argument excludes earlier subsequences even if the finite-count performance changes nonmonotonically. Taking \(\eta\downarrow0\) proves (2). The theorem compares fixed counts only.
