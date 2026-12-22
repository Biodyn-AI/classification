> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# A continuum of indirect experiments for a specified posterior-mean prediction

Consider the \(p=2,k=3\) rank-at-most-two matrix factor prior of the [rank-one model](../nonzero_rank.md). Allow any fixed number \(d\ge1\) of missing lower-row columns. The upper truth is \((\beta,0,0,\gamma_1,\ldots,\gamma_d)\), \(\beta\ne0\); the lower slopes are \(v=(v_1,v_2)\) with \(\|v\|_\infty\le1/4\). All upper entries and all lower anchor entries have \(N\) independent unit-Gaussian replicates. In the missing columns write \(w_1,w_0\in\mathbb R^d\) for the raw first lower row and the upper row. Fix unit \(t,h\in\mathbb R^d\), target \(T=t^\top w_1\), and repeat the unit-Frobenius contrast \(B_h=h^\top(w_1-\lambda w_0)/L\) with unit Gaussian noise, where \(\lambda=v_1,\ L=\sqrt{1+\lambda^2}\). At the stated truth \(T_*=v_1 t^\top\gamma\), \(B_h^*=0\). Use the full factor posterior, \(M=N^{\alpha+o(1)}\) with fixed \(0<\alpha<1\), and \(G=1+\log(N/M)\).

Put
\[
 c=t^\top h,\quad m=h^\top\gamma,\quad g=t^\top\gamma,\quad d_0=g-cm,\qquad
 k_h=L\frac{c+gm/\beta^2}{1+m^2/\beta^2},\qquad C_0=\sqrt{\pi/2}.
\]
Let \(s=\sqrt M\,\overline Y_{\rm exp}\) denote the standard Gaussian experimental score, and let \(Z_0\) be the vector of standardized observational errors. A bounded function \(d_h(Z_0)\) is given below. For bounded scores uniformly, hence in repeated-data probability,
\[
 \sqrt M\,G(\widehat T-T_*)=
     2 e^{s^2/2}\!\left[k_h\int_0^s e^{-u^2/2}du+C_0 d_h(Z_0)\right]+o_P(1).
 \tag{1}
\]
The full frequentist squared error of the posterior mean has limit
\[
              MG\,E_*[(\widehat T-T_*)^2]\ \longrightarrow\
                      2\{k_h^2+E_*d_h(Z_0)^2\}.                         \tag{2}
\]
Conditional on fixed bounded observational scores the same statement holds with \(d_h(Z_0)^2\) inside braces. Formula (2) is a scaled limit, including when its value is zero. A nonzero \(k_h\) gives a nondegenerate fixed-confidence order \(1/(MG^2)\). If \(k_h=0\), the first-order conditional predictor can be entirely due to the boundaries of the prior; (1) gives a matching fixed-confidence lower order whenever \(d_h(Z_0)\ne0\) almost surely.

## The offset and a checkable bound

Let \(e=(e_1,e_2)\) be a unit direction in lower-row factor space, \(\rho\in[1,2]\) the upper-row scale, and \(Z\mid\rho\sim N(0,\rho^2/\beta^2)\) the inferred longitudinal slope on the intermediate radial range. Write \(A(e,\rho)\) for the observational angular amplitude and \(\mathcal A=\int A\,de\,d\rho\), as in the [growing-score proof](../mean_budget/full_average.md). With \(d\) upper missing entries its upper-row factor is \(\rho^{-(3+d)}\exp[-(\beta^2+\|\gamma\|^2)/(2\rho^2)]\); the remaining anchor factor is unchanged. Define
\[
 d_h=\frac{L d_0}{C_0\mathcal A}\int A(e,\rho)\,de\,d\rho
  \int_0^1 \frac{dr}{r}\,
   E\!\left[(\mathbf1_{\rho v+rZe\in[-1,1]^2}-1)
   \operatorname{sgn}(e_1)\frac Z\rho\,e^{-(mZ/\rho)^2/2}\right].       \tag{3}
\]
For \(R=(1+\sup_\rho\|\rho v\|_\infty)/(1-\sup_\rho\|\rho v\|_\infty)\),
\[
                    |d_h|\le
        \frac{L|d_0|\log R}{\pi|\beta|(1+m^2/\beta^2)}.                 \tag{4}
\]
Indeed pair the positive and negative rays of \(Z\). As in the [two-probe derivation](../mean_budget/matched.md), integrating the cube exclusion in \(dr/r\) gives the difference of two positive-part log ray lengths, whose magnitude is bounded by \(\log R\). The remaining one-sided Gaussian integral is \(E[Z_+e^{-(m Z/\rho)^2/2}]/\rho=1/[|\beta|\sqrt{2\pi}(1+m^2/\beta^2)]\).

## Derivation

Write \(X=\sqrt M\,r e_1,\ Y=\sqrt M(T-T_*),\ U=\sqrt M B_h\). On the intermediate radial range the observational weight is \(A(e,\rho)\,de\,d\rho\,dr/r\) times the Gaussian nuisance law, restricted to the physical \(q\)-cube. Before integrating \(Z\), the leading means, variances and cross-covariance are
\[
 b_Y=XgZ/\rho,\quad b_U=XmZ/(\rho L),\qquad
 V_Y=X^2,\quad V_U=X^2/L^2,\quad C_{YU}=cX^2/L .
\]
The covariance term comes from the shared Gaussian scores in the missing columns; it survives whenever the measurement projects onto the target direction. Conditional on shape and the experimental score, the target's Gaussian-update mean is \(b_Y+C_{YU}(s-b_U)/(1+V_U)\). If \(\mu_U=(b_U+V_U s)/(1+V_U)\), it equals \(cL\mu_U+X d_0 Z/\rho\). After integrating \(Z\) over the full centered Gaussian law, the total covariance is \(X^2(c+gm/\beta^2)/L\), and the total measured variance is \(X^2(1+m^2/\beta^2)/L^2\). Consequently the unrestricted signed target numerator is **exactly** \(k_h\) times the measured numerator in this intermediate-range approximation.

The finite Gaussian moments above have errors \(O(\sqrt{M/N}\operatorname{polylog}N)\) in the scaled means and \(O(M/N)\) in the variances and covariance on the retained nuisance box of the growing-score proof. This follows by projecting each column's exact conditional normal: the upper-row conditional variance and the finite-\(N\) additions to lower–upper and lower–lower covariances are \(O(1/N)\). The same bounds hold for every unit \(t,h\) since \(d\) is fixed. In the updated cross-covariance coefficient the error is \(O((M/N)/(1+X^2))\), keeping the mean error polynomially small also at large \(|X|\).

For shape-restricted integrals at fixed \(r>0,e_1\ne0\) the limiting evidence is \(K=(1+X^2/L^2)^{-1/2}\exp[-(s-XmZ/(\rho L))^2/(2(1+X^2/L^2))]\). Both for bounded \(s\) and for \(|s|\asymp\sqrt{\log G}\),
\[
  (X d_0 Z/\rho)K\longrightarrow
   Ld_0\,\operatorname{sgn}(e_1)(Z/\rho)e^{-m^2(Z/\rho)^2/2},
  \qquad \mu_U K\longrightarrow0 .
\]
Subtracting the unrestricted signed Gaussian integral leaves precisely the boundary term \(C_0\mathcal A d_h\) in (3). Dominated convergence holds because \(|XZ|K\le L|Z|\) and exclusion requires \(|Z|\gtrsim 1/r\) except on negligible transverse Gaussian tails. Thus the cube correction is integrable against \(dr/r\) even when \(m=0\). The coefficient \(cL\mu_U\) from the conditional update makes no additional boundary contribution. Low radii have polynomially small standardized conditional target means for bounded scores. The true likelihood can replace its intermediate approximation on the retained cube: polynomially small relative errors multiply an absolute first integral of at most \(O(\mathcal A\log N)\), and hence vanish relative to \(\mathcal A\).

The measured variable has the same one-dimensional score kernel as in the direct calculation (`../mean_budget/limit.md`), with constant scale \(\sqrt{1+m^2/\beta^2}/L\) multiplying \(|X|\). Its normalization cancels in \(d|X|/|X|\). For bounded \(s\), its evidence is asymptotic to \(\mathcal A G e^{-s^2/2}/2\) and its first numerator tends to \(\mathcal A\int_0^s e^{-u^2/2}du\). This proves (1). On either moving-score window its first numerator tends to \(\pm C_0\mathcal A\), whereas the boundary term is the same for both signs. Each Gaussian tail contributes \((\pm k_h+d_h)^2/G\) to the conditional squared mean of \(Y\). This proves (2) at fixed observational scores. For the full expectation, complete the unrestricted \(Z\) integral before taking absolute values. The absolute signed high-radius numerator is bounded by \(C\mathcal A\) on the growing box since \(|k_h|\) is bounded and (3)'s omitted-cube absolute integral is \(O(\mathcal A)\). The low-radius conditional mean, including \(cL\mu_U\), stays polynomially small there. Outside the box the finite conditional mean has polynomial growth in the Gaussian scores and \(\sqrt M\): the conditional slope \(C_{YU}/(1+V_U)\) is uniformly bounded, by the moment formulas or the exact scalar Gaussian regression. This supplies the uniform integrability argument from [the matched-probe proof](../mean_budget/matched.md). The bounds are uniform across unit \(h,t\) and bounded values of \(\lambda\), with \(\beta\) separated from zero.

## An equal-Fisher pair that both sense the target

Set \(\beta=1,\ \gamma=(1,1),\ t=(1,0),\ v=(1/5,-3/20)\). Compare \(h_a=(1,-2)/\sqrt5\) to \(h_b=(-2,1)/\sqrt5\). At the fit \(U_1=\lambda U_0\) with missing right factors \(V_j=(\gamma_j/\rho)e_\theta\), the exact derivative of each probe is
\[
                dB_h=\frac{m}{\rho L}\, e_\theta^\top(dU_1-\lambda\,dU_0).
\]
Both \(m\)'s are \(-1/\sqrt5\); the common Fisher matrix is nonzero, of rank one, and its Cartesian eigenvalue is \(1/(5\rho^2)\). Both first-row contrast maps involve the target column. Their expected errors separate because \(k_a=0,\ d_{0,a}=6/5\), whereas \(k_b=-L\sqrt5/2,\ d_{0,b}=3/5\). Here \(R=7/3\); equation (4) gives \(|d_a|\le L\log(7/3)/\pi\). Consequently
\[
 \lim_{N\to\infty}
 \frac{E_*[(\widehat T_a-T_*)^2]}{E_*[(\widehat T_b-T_*)^2]}
  =\frac{E_*d_a^2}{5L^2/4+E_*d_b^2}
  \le\frac{4}{5}\left(\frac{\log(7/3)}{\pi}\right)^2 < 0.0582 .
\]
The prior-boundary contribution in the numerator need not vanish. In this example it is nonzero almost surely: the numerator of (3) is real analytic in the finite observational score vector (the bounded angle integral is locally dominated also on complex neighborhoods). Set the second anchor's standardized lower score to \((R',0)\), all other scores to zero. As \(R'\to\infty\), the angular amplitude concentrates near \(e=\pm(1,0)\) since its exponent contains \(-{R'}^2 e_2^2/[2(1+v_\perp^2)]\). At those directions the ray toward increasing \(q_1\) is uniformly shorter than its opposite because \(\rho v_1>0\). The paired ray integral times \(\operatorname{sgn}(e_1)\) has a strictly negative value there, uniformly on \(\rho\in[1,2]\). Continuity in the ray distances shows the numerator is nonzero for sufficiently large finite \(R'\). The zero set of a nonzero real analytic function has Lebesgue measure zero, and the observational scores have a density. The two predictors thus share the \(1/(MG^2)\) typical squared-error order despite the cancellation of \(k_a\). The loss here is point prediction at a rank-one truth; neither the ratio nor this cancellation is a uniform prediction guarantee under departures.

## Using estimated slopes and design directions

One may choose \(h_N,\lambda_N\) **from observational data alone** and then hold them fixed for all \(M\) experiments. Suppose \(\lambda_N\) is bounded and \((h_N,\lambda_N)\to_P(h,v_1)\) for a fixed unit \(h\). For inference use the actual realized probe; its true mean for score centering is \((v_1-\lambda_N)h_N^\top\gamma/\sqrt{1+\lambda_N^2}\). Conditional on the anchors, this centered standardized score remains independent standard Gaussian. At a mismatched finite \(\lambda_N\), subtraction of this true contrast mean leaves the leading longitudinal coefficient \(m/\sqrt{1+\lambda_N^2}\) unchanged except for that normalization; the deviations in the exact residual covariance and conditional means from upper-row noise still have the same orders. Uniform compact-direction bounds above and continuity of (3) in these coefficients yield (1) in probability and the same limit (2). Boundedness on the growing score box suffices for the expectation even if there are rare design-selection reversals. This argument does not assume that an uncentered probe score is standard Gaussian. When \(\lambda_N-v_1=O_P(N^{-1/2})\), replacing the centered experimental score by the raw standardized reading in the typical limit has \(o_P(1)\) effect.

For instance, the nonzero upper anchor permits estimation of the lower slope by its observed lower-to-upper ratio, clipped to a bounded interval containing the true slope in its interior. The upper missing profile and \(\beta\) have root-\(N\) estimators. A continuous unit-direction selection rule at these true inputs, or a finite menu with a unique separated decision, gives consistency. Ties can be handled by a prespecified continuous choice locally, or by a shrinking tie tolerance exceeding the estimation error followed by a fixed tie-breaker when this makes the selected direction converge. A menu whose selected direction has no deterministic limit requires the score-dependent mixture of the corresponding \(k_h,d_h(Z_0)\); substituting one arbitrarily chosen tied member need not be valid. Equal Fisher matrices for the pair above are exact statements at the specified representative fit with the true contrast coefficient. Using estimated probes preserves the limiting equality if the selected probes converge to that pair; finite-data Fisher matrices can differ.
