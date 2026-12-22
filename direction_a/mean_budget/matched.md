> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Two matched-Fisher probes can reverse their ranking for the posterior mean

Use the specific rank-one truth and cube factor prior of [the matched-Fisher construction](../nonzero_rank.md). The upper truth is \((1,0,0,1,1)\), the lower slopes are \(v=(1/5,-3/20)\), \(\lambda=1/5\), \(L=\sqrt{1+\lambda^2}\), and \(B_j=(W_{1j}-\lambda W_{0j})/L\) for missing columns \(j=4,5\). Both probes have true mean zero and exactly the same nonzero Fisher matrix at the specified fit. The raw target \(T=W_{14}\) has truth \(T_*=1/5\). In each design repeat one probe \(M=\lfloor N^\alpha\rfloor\) times for fixed \(0<\alpha<1\); write \(G=1+\log(N/M)\) and \(s=\sqrt M\,\overline Y_{\rm exp}\) for its standard Gaussian experimental score. The predictor is the posterior mean under the full prior. Write \(F(s)=2e^{s^2/2}\int_0^s e^{-u^2/2}\,du\).

For \(B_4\), the target-aligned contrast,
\[
       \sqrt M\,G(\widehat T-T_*)=L F(s)+o_P(1),\qquad
       M G E_*[(\widehat T-T_*)^2]\longrightarrow2L^2 .
\]
For \(B_5\), the other-column contrast, set \(k=L/2,\ c_0=\sqrt{\pi/2}\). A bounded function \(d(D_0)\) of the standardized observational scores is specified below. At fixed bounded scores the corresponding pointwise expansion is uniform:
\[
 \sqrt M\,G(\widehat T-T_*)=
 2e^{s^2/2}\left[k\int_0^s e^{-u^2/2}\,du+c_0 d(D_0)\right]+o(1).
\]
It also holds in probability at random scores. Both designs therefore have fixed-confidence squared posterior-mean error of order \(1/(MG^2)\). For \(B_5\), a uniform small-ball bound on compact scores follows because the integral of \(e^{-u^2/2}\) has positive derivative there, regardless of the intercept. The exact expected squared-error equivalents are different:
\[
 MG E_{*,s}[(\widehat T-T_*)^2\mid D_0]\ \longrightarrow\ 2(k^2+d(D_0)^2),
 \qquad
 MG E_*[(\widehat T-T_*)^2]\ \longrightarrow\ 2(k^2+E_*d(D_0)^2).
\]
The conditional statement uses the common standardized-score coupling, uniformly on bounded observational scores. In particular the limiting ratio of expected **point-predictor** errors \(B_5/B_4\) is in
\[
 \left[\tfrac14,\ \tfrac14+\Big(\tfrac{\log(7/3)}{2\pi}\Big)^2\right]
 \ \approx [0.25,\ 0.268185].
\]
The posterior-*draw* ordering at precisely this truth favors \(B_4\) by a factor of order \(\sqrt M\). The point-predictor comparison above is for this rank-one truth; an alternative changing only the raw target can be invisible to \(B_5\). Thus it cannot support a uniform preference for \(B_5\).

## Joint conditional likelihood and the cube boundary

Use the [growing-box coordinates](full_average.md) \(r=\|a\|\), direction \(e\), \(\rho\), \(z_\parallel,z_\perp\), and \(X=\sqrt M\,r e_1\) with its sign. Write \(A(e,\rho)\) for the angle-and-scale amplitude there and \(\mathcal A=\int A(e,\rho)\,de\,d\rho\). At \(r\ge r_0=N^{-1/2+\eta}\), fixed \(0<\eta<(1-\alpha)/4\), the whitened observational likelihood is \(dr/r\) times \(A\) times independent normal laws for \(z_\parallel,z_\perp\), subject to the physical cube on \(q\), with relative error \(O(N^{-\eta}\operatorname{polylog} N)\) on the growing box. Here \(\beta=1\), so \(z_\parallel\sim N(0,\rho^2)\); the transverse normal need not be centered. The bound includes the truncation \(\|z\|\le C\sqrt{\log N}\) and the negligible tails from that calculation. At fixed \(r>0\), the limiting cube condition is \(\rho v+r z_\parallel e\in[-1,1]^2\).

For the \(B_5\) design let \(Y=\sqrt M(T-T_*)\) and \(U=\sqrt M B_5\). Conditional on shape and upper observations the two columns are independent. Up to polynomially vanishing errors \(O(\sqrt{M/N}\operatorname{polylog}N)\) in their means and \(O(M/N)\) in their marginal variances, the two scaled variables have
\[
 E[Y]=X z_\parallel/\rho,\qquad E[U]=X z_\parallel/(\rho L),\qquad
 \operatorname{Var}(Y)=X^2,\quad \operatorname{Var}(U)=X^2/L^2.
\]
These expressions follow directly from the finite formulas for \(B_5\) and row 1 in the rank-one calculation; the mean of \(Y\) also includes a vanishing upper-score term. Let \(J_0(s)\) be the unnormalized experimental evidence, \(J_U(s)\) its first numerator for \(U\), and \(J_Y(s)\) for \(Y\). Given shape, the \(J_Y\) integrand is its initial mean times the Gaussian evidence for \(s\) because the measured column differs from the target. If the physical cube indicator is removed from the limiting high-radius integrals, the joint Gaussian mixture after integrating \(z_\parallel\) has \(\operatorname{Cov}(Y,U)=X^2/L,\ \operatorname{Var}(U)=2X^2/L^2\). Thus the signed first integrals satisfy \(J_Y=k J_U\) at every \(X,s\) in the unrestricted approximation. Absolute values before this cancellation would lose a logarithm.

The cube correction to their difference has the following limit at bounded observational scores, both for bounded \(s\) and uniformly for \(S/2\le|s|\le2S\), where \(G S e^{-S^2/2}=1\) and \(S>1\):
\[
 J_Y(s)-kJ_U(s)\longrightarrow D(D_0)=
 L\int A(e,\rho)\,de\,d\rho
 \int_0^1\frac{dr}{r}\,E_{Z\sim N(0,\rho^2)}\!\left[
 \big({\bf1}_{\rho v+r Z e\in[-1,1]^2}-1\big)
 \operatorname{sgn}(e_1)\frac Z\rho e^{-Z^2/(2\rho^2)}\right].
\]
Define \(d(D_0)=D(D_0)/(\mathcal A c_0)\). To verify the correction, for each fixed \(r>0,e_1\ne0\) the conditional evidence \(K_0=(1+X^2/L^2)^{-1/2}\exp[-(s-XZ/(\rho L))^2/(2(1+X^2/L^2))]\) satisfies
\[
  (X Z/\rho)K_0\ \longrightarrow\
        L\,\operatorname{sgn}(e_1)(Z/\rho)e^{-Z^2/(2\rho^2)} .
\]
At the same point the measured \(U\)-posterior first numerator tends to zero, since its conditional absolute mean is at most \(O(|s|+|Z|/|X|)\) and \(K_0=O(1/|X|)\). These limits hold for either sign of the moving score. The cube indicator converges except on a Gaussian null set. On the truncated nuisance set, violation of the finite cube implies \(|z_\parallel|\gtrsim1/r\) at \(r\ge r_0\), because \(\rho v\) has a fixed interior margin and the transverse shift is \(O(\sqrt{\log N/N})\). The missing-region bound for the first term uses \(|XZ|K_0\le C|Z|\). For the measured posterior first integrand, uniformly in \(s\) as well, write \(s=b+(s-b)\) with \(b=XZ/(\rho L)\). Its absolute value is bounded by \(|b|K_0+C\), since the Gaussian factor maximizes \(|s-b|/\sqrt{1+X^2/L^2}\) times its exponential at a finite constant. These bounds integrate over the excluded cube region to \(O(e^{-c/r^2})\), integrable in \(dr/r\). The discarded transverse Gaussian tails are polynomially negligible by the growing-box bound. This justifies dominated convergence including the small angles.

Using the finite likelihood instead of \(K_0\) on the physical region costs \(o(1)\) times \(\mathcal A\) for the first integrals even with growing scores. Indeed the uniform multiplicative errors are polynomially small times powers of \(\log N\). The absolute untruncated \(Y\)-numerator before cancellation is at most \(C\mathcal A\log N\) since \(|XZ|K_0\le C|Z|\); additive mean error costs only \(O(\sqrt{M/N}\operatorname{polylog}N)\mathcal A\). For the fixed compact observational sets used in the limit, the low-radius component \(r<r_0\) contributes \(o(1)\) to each signed numerator by its \(O(G)\) total mass and polynomially vanishing scaled means and variances. Hence the correction expression applies to the complete fixed-score numerator.

Up to the fixed factor \(1/L\) in its conditional scale, \(U\) is precisely the one-column centered variable in the direct likelihood calculation (`limit.md`): its intermediate law is \(N(0,2X^2/L^2)\) after Gaussian nuisance averaging. Its score denominator and its own first numerator have the same limits there. The scale \(1/L\) cancels in \(d|X|/|X|\); the log core changes by at most a bounded additive length. Dividing the resulting \(J_Y=kJ_U+D+o(1)\) by \(J_0\sim(\mathcal A G/2)e^{-s^2/2}\) at bounded \(s\) proves the stated point expansion.

## The limiting average and a bound that fixes the ordering

On each moving-score interval the denominator is \((1+o(1))\mathcal A [G e^{-s^2/2}/2+c_0/|s|]\), while the raw-target numerator is \(\mathcal A c_0[k\,\operatorname{sgn}(s)+d]+o(1)\). For each sign the Gaussian transition integral in the direct calculation contributes \(1/G\) times \((k\,\operatorname{sgn}(s)+d)^2\). Adding the two signs cancels the linear term. The same conclusion follows with additive errors if either signed coefficient is zero. Outside the transition intervals, the small- and large-score bounds below give \(o(1/G)\). This proves the conditional equivalent.

For a uniform bound on \(d\), let \(b_+,b_-\) be the distances from \(\rho v\) to the boundary of its cube along \(e,-e\). Pair \(Z\) and \(-Z\) in the radial integral. The integral of the excluded-region indicator on a positive ray is \(-\log^+(Z/b_+)\), with \(-\log^+(Z/b_-)\) on the opposite ray. Their absolute difference is at most \(\log[(1+\|\rho v\|_\infty)/(1-\|\rho v\|_\infty)]\le\log(7/3)\), by bounding each coordinate's two ray distances before minimizing. Since \(E[Z_+e^{-Z^2/(2\rho^2)}]/\rho=1/(2\sqrt{2\pi})\),
\[
      |D|/\mathcal A\le L\log(7/3)/(2\sqrt{2\pi}),
      \qquad |d|/L\le \log(7/3)/(2\pi).
\]

For direct numerical evaluation of the bias, writing \(E_1(x)=\int_x^\infty e^{-u}\,du/u\), the formula reduces to
\[
 \frac{D}{\mathcal A}
 =\frac{L}{4\sqrt{2\pi}}\,
 E_{A}\!\left[\operatorname{sgn}(e_1)
       \{E_1((b_-/\rho)^2)-E_1((b_+/\rho)^2)\}\right],
\]
where \(E_A\) uses the normalized angle-and-scale amplitude. This follows by integration by parts in \(\int_b^\infty u e^{-u^2}\log(u/b)\,du=E_1(b^2)/4\).

For the unconditional result apply the growing-box proof with two modifications. First, at high radii the absolute **signed** cube-restricted \(Y\)-numerator is at most \(C\mathcal A\) uniformly up to \(|s|\le H=C_0\sqrt{\log N}\). Complete the unrestricted Gaussian \(Z\)-integral first, for which \(kJ_U\) has the integrable near-zero and large-\(|X|\) bounds from the direct calculation, then subtract the excluded-cube first integral bounded by \(\mathcal A\int_0^1 C e^{-c/r^2}dr/r\). Polynomially small approximation errors and nuisance tails obey the preceding estimates. The denominator bounds for \(U\) remain \(c\mathcal A G e^{-s^2/2}\) for \(|s|\le S\) and \(c\mathcal A/|s|\) for \(S\le |s|\le H\). Consequently the standardized high-radius raw-target **mean** is bounded by \(C e^{s^2/2}/G\) or \(C|s|\) on these ranges; a bound on its entire unmeasured second moment is unnecessary. Second, for low radii and retained \(z\), the shape-specific raw-target mean is at most \(C\sqrt M(r_0+N^{-1/2})\operatorname{polylog}N\) because the conditional column is unsensed. Its arbitrary mixture weight is harmless. Off the growing score box the unmeasured-column conditional mean in raw units is bounded by \(C(1+\|u_{\rm upper}\|/\sqrt N)\) before and after weighting shapes. The finite-dimensional Gaussian complement and convex-mixture arguments of [the full average calculation](full_average.md) now apply. They give uniform integrability of the conditional limiting constants and the stated unconditional coefficient by dominated convergence.

For \(B_4\) the measured variable has the very same \(U\) likelihood. Its own scaled mean has limit \(F(s)/G\) in \(Y\)-units and averaged squared-error coefficient 2. The raw target is \(L B_4+\lambda W_{04}\). The observed upper entry's point-mean error has squared expectation \(o(1/(MG))\). On the growing score and nuisance boxes its original conditional standard deviation and mean error are \(O((1+H)/\sqrt N)\) or smaller. Conditioning on the same-column contrast shifts its mean by at most this standard deviation times the absolute standardized innovation, \(O(\operatorname{polylog} N)\) since \(1+M\,\operatorname{Var}(B_4)\asymp1+X^2\). Nuisance tails are negligible as above. Outside the growing score box use the exact conditional covariance \(\rho(q_1-\lambda\rho)/[L(1+N\rho^2)]\), a contrast-mean sampling variance at least \(1/M\), and the bounded prior cube to obtain a polynomial bound in the Gaussian scores. For sufficiently large \(C_0\) its squared contribution is negligible. The upper point error is also \(o_P(1/(\sqrt M G))\). The raw-target identity and Cauchy–Schwarz yield the aligned contrast results.
