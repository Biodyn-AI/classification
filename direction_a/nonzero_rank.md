# Moving the intervention law to a nonzero rank-one truth

Use the same rank-at-most-two matrix model, prior, observed entries, Gaussian variance, two-column target and unit-probe budget as in [the rectangular calculation](rectangular.md). The data-generating matrix can have rank one, nonzero lower-row slopes and a nonzero raw target. One nonzero observed anchor changes the effective anchor count by one. This gives a polynomial gap between two equally costly new measurements even at a fixed nonzero raw target.

## Statement

There are \(p\ge2\) lower rows and \(k\ge p+1\) fully observed anchor columns. Choose an upper-row truth
\[
 x^*=(\beta,0,\ldots,0,\gamma_1,\gamma_2)
\]
with \(0<b\le|\beta|\le B\) and \(|\gamma_j|\le B\), and set the lower-row truths to \(W^*_{ij}=v_i x^*_j\), where \(\|v\|_\infty\le1/4\). The constants \(b,B\) and the dimensions are fixed. Inference uses the same prior as before. The estimator and the basic direct or split-proxy rule do not need to know the slopes, \(\beta\), or the missing-column upper profile in advance. The true matrix has rank one and the raw target \(T^*=v_1\gamma_1\) may be nonzero. It is in the model support by taking \(a=0,\ q=\rho v,\ b_j=x_j^*/\rho\).

Let \(R(D)=E[(T-T^*)^2\mid D]\). **Replace \(k\) by \(k-1\) in every posterior-draw rate in the main table of rectangular.md**. The result covers repeated directions, the split rule from any fixed spanning pool, and the matching lower bound for every adaptive full-matrix unit-norm acquisition policy. It holds uniformly over the stated fixed compact truth class, in the sense that each probability guarantee holds at every truth with common constants. The critical arbitrary-fixed-Gram formula also holds with this replacement. The zero-truth bound for error of the posterior mean uses a different centering; here Jensen gives the upper bound \(R(D)\) for that squared error.

For example, in a \(3\times5\) output with \(p=2,k=3\) and \(\beta=\gamma_1=1,\gamma_2=3/4,v=(1/5,-3/20)\), the target is \(1/5\). With \(1\le M\le N\), writing \(G_0=1+\log(N/M)\), the direct-probe draw risk is of order \(1/(M G_0)\) and the orthogonal-probe risk of order \(1/(\sqrt M G_0)\). Their ratio is of order \(\sqrt M\). The true upper row, both lower rows and the target are nonzero. At \(M=N^\alpha\) with fixed \(0<\alpha<1\), the optimal order is \(1/(M\log N)\).

At this truth the exact observations still leave the two missing first-lower-row values free: fix \(q=\rho v\), take \(a_1\ne0\), set the anchor \(c_j=0\), and vary each missing \(c_j\). Thus a single orthogonal projection does not identify the target. For instance adding any bounded \(\Delta\ne0\) to the first lower target while keeping all observational and orthogonal measurements unchanged is feasible (take \(a\) parallel to the first lower coordinate). Along a sequence where \(R(D)\to0\) at the stated truth, the very same data law at the alternative now gives target draw and mean-predictor squared errors tending to \(\Delta^2\). The theorem is pointwise within a specified rank-one class; it does not give uniform recovery over these larger alternatives.

The two raw-probe Fisher matrices can differ when \(v_1\gamma_1\ne0\). Equality at a nonzero rank-one truth is available in the subfamily \(v_1=0,\ \gamma_1=\gamma_2=0\). Take \(a=0,\ q=\rho v\) and both missing right factors zero. Then the first lower-row probe gradients vanish in both missing columns; the first observed anchor remains nonzero and other lower-row slopes may be nonzero. Thus the Fisher tie and the nonzero raw-target example each have their own stated conditions.

## Integration of the informed row slopes

At held-fixed \((\rho,q,a)\), conditioning on the upper-row empirical means \(x_j\) still gives independent lower-column normals with
\[
 \mu_j=\frac{N\rho x_j}{1+N\rho^2}q,\qquad
 S=aa^\top+\frac{qq^\top}{1+N\rho^2}.
\]
Set \(D_a=I+Naa^\top,\ r=\|a\|\). The operator comparison \(D_a\preceq I+NS\preceq(1+p)D_a\) holds uniformly. Use the event of bounded standardized scores, now centered at the true entry means. The upper-row marginal factors relative to the true likelihood have common order \(N^{-(k+2)/2}\) across \(\rho\), since all upper truths are bounded and the prior upper variance is \(\rho^2\in[1,4]\). For the \(k\) anchors the combined determinant is comparable to \((1+Nr^2)^{-k/2}\).

Only the first anchor has a nonzero upper truth. Its standardized residual vector in the completed-square likelihood is
\[
 \sqrt N(\overline Y_1-\mu_1)
 = -\frac{\beta}{\rho}\sqrt N(q-\rho v)+O_{L,p,B}(1).
\]
The term involving shrinkage of the true upper signal has size \(O(1/\sqrt N)\). All other anchor residuals are bounded on the score event. Introduce
\[
 z=\sqrt N\,D_a^{-1/2}(q-\rho v),\qquad
 dq=N^{-p/2}(1+Nr^2)^{1/2}\,dz .
\]
The first anchor's exponential factor is bounded above by \(C_L e^{-c\|z\|^2}\), with \(c>0\) uniform because \(|\beta|/\rho\ge b/2\). Every exponential is bounded below on a fixed ball \(\|z\|\le c_0\). This ball lies inside the transformed \(q\) domain, as \(\rho v\) has distance at least \(1/2\) from each coordinate boundary of the cube and \(\|D_a^{1/2}/\sqrt N\|_{\rm op}\le\sqrt2\). Thus integration over \(q\) gains the factor \(N^{-p/2}(1+Nr^2)^{1/2}\). Up to common count factors the new observational radial weight is comparable to
\[
       r^{p-1}(1+Nr^2)^{-(k-1)/2}.
\]
For moment upper bounds, multiplying the transformed integrand by any fixed polynomial in \(\|z\|\) leaves an integrable envelope. The lower estimates continue to hold on the fixed ball.

## Centering the missing measurements at their actual signals

Write \(u=a_1^2+q_1^2/(1+N\rho^2)\) and \(u_+=a_1^2+1/N\). In either missing column,
\[
  |\mu_{1j}-v_1\gamma_{j-k}|\ \le\ C_{L,B}(1+\|z\|)\sqrt{u_+},
\]
since \(|q_1-\rho v_1|\le\sqrt{a_1^2+1/N}\|z\|\) and the upper empirical-mean error is \(O(1/\sqrt N)\). This bound also holds up to a fixed factor for any unit combination of the two columns. The empirical score for this combination is a centered Gaussian of unit variance after standardization. For \(0\le m\le M\le N\), \(1+mu\) is comparable to \(1+m u_+\). Therefore the additional likelihood's exponential factor relative to the true likelihood is bounded above on the score event (the exponent is a bounded score square minus a nonnegative square). It is also bounded below for \(\|z\|\le c_0\), since \(m|\mu_h-h^\top w^*|^2/(1+mu)\) is bounded there. These facts hold in each nonzero Gram eigendirection for a fixed design.

After measuring an eigendirection with count eigenvalue \(m\), the conditional variance is \(u/(1+mu)\). The centered conditional mean is \((\mu_h-h^\top w^*+\sqrt m\,u\,s_h)/(1+mu)\), where \(s_h\) is its standardized centered score. Hence its squared size is at most \(C_L(1+\|z\|^2)u_+/(1+m u_+)\). This includes \(m=0\), for which the score term vanishes. The conditional target error is bounded below by its variance. After integrating \(z\), all upper moment integrals are the rectangular ones with \(k-1\) effective anchors and an extra \(1/N\) variance allowance. That allowance contributes at most the experimental normalizer divided by \(N\), within all stated rates because \(M\le N\). The previous lower bounds use \(u\ge a_1^2\) on a positive angular cap and integrate only over \(\|z\|\le c_0\). This proves the fixed-design conclusions including spanning schedules. The same proof applies at nonzero \(T^*\) for both the aligned and misaligned projections.

## Adaptive lower bounds at the translated truth

In the likelihood-ratio argument use the centered score \(\sum_j A_j(Y_j-\langle A_j,W^*\rangle_F)\) and parameter difference \(W-W^*\); the increments remain conditionally centered independent-variance-one Gaussian noise. The denominator has conditional mean one under the actual truth. Conditional on the observational posterior with \(1/(2\sqrt N)\le r\le1/\sqrt M,\ |a_1|/r\ge1/2,\ \|z\|\le c_0\), the target has standard deviation at least \(r/2\). Every entry centered at its true value has conditional standard deviation and absolute conditional mean at most \(C_{L,p,B}r\). For missing lower entries this follows from the slope bound above in each coordinate. For the observed anchors the whitened innovation \((S+I/N)^{-1/2}(\overline Y_j-\mu_j)\) is bounded on the fixed \(z\)-ball. Gaussian conditioning shifts the upper mean by at most its existing standard deviation times this norm. For the lower anchors the post-update shift from the empirical lower vector is \((I+NS)^{-1}(\mu_j-\overline Y_j)\), of norm at most a constant times \(1/\sqrt N\) by the same whitened bound. The upper rows' conditional means prior to this last update differ from their bounded truths by \(O_L(1/\sqrt N)\).

A union bound and the target Gaussian density therefore give fixed mass to \(\|W-W^*\|_F\le C_{L,p,B}r,\ |T-T^*|\ge r/8\) on this range. Its observationally weighted truncated second moment has exactly the effective-\(k-1\) orders previously computed. If \(k-1=p\), the observational small-ball bound for \(|T-T^*|\le1/\sqrt M\) uses only the conditional standard deviation \(u^{1/2}\ge |a_1|\) and remains valid for every \(z\) regardless of its conditional mean. Integrating the \(z\) Gaussian envelope gives the bound \(O_L(G_0/\log(eN))\). The likelihood-ratio denominator split and its two cases now apply verbatim centered at \(T^*\), proving the critical adaptive lower bound. For \(k-1>p\), the ordinary mean-one denominator bound suffices.

## Equal nonzero Fisher information at a nonzero raw prediction

Take \(p=2,\ k=3,\ \beta=\gamma_1=\gamma_2=1\), and \(v=(1/5,-3/20)\). Fix a measurement coefficient \(\lambda=1/5\) and offer the following pair of unit-Frobenius trace probes, one for each missing column:
\[
 B_j(W)=\frac{W_{1j}-\lambda W_{0j}}{\sqrt{1+\lambda^2}},
 \qquad j=4,5 .
\]
The scientific target is the **raw** entry \(W_{14}\), whose true value is \(1/5\). Both probes reveal new observables at equal cost. The coefficient is a specified part of the experiment, independent of the data. The equality considered here occurs at a truth with \(v_1=\lambda\); inference continues to use the unrestricted stated factor prior.

Use a fit with \(a=0,\ U_1=\lambda U_0\) and both missing right factors \(V_4=V_5=e_\theta/\rho\). In the original, shared factor coordinates,
\[
 dB_j=\frac{V_j^\top(dU_1-\lambda\,dU_0)+(U_1-\lambda U_0)^\top dV_j}{\sqrt{1+\lambda^2}}.
\]
The second term vanishes and the first is the same **nonzero covector** for both columns. Their per-response Gaussian Fisher matrices \(dB_j\otimes dB_j\) are therefore exactly equal at this fit. In Cartesian factor coordinates the common Fisher matrix has rank one and nonzero eigenvalue \(1/\rho^2\), since its only gradient blocks are \(-\lambda V_j/\sqrt{1+\lambda^2}\) and \(V_j/\sqrt{1+\lambda^2}\). With \(G_0=1+\log(N/M)\), repeating \(B_4\) gives raw-target draw error \(\asymp_P 1/(M G_0)\); repeating \(B_5\) gives \(\asymp_P 1/(\sqrt M G_0)\).

To prove the rates, condition on the observational upper means as above. The contrast in either missing column has conditional variance
\[
 u_B=\frac{a_1^2+(q_1-\lambda\rho)^2/(1+N\rho^2)}{1+\lambda^2}
\]
and mean \((q_1-\lambda\rho)N\rho x_j/[(1+N\rho^2)\sqrt{1+\lambda^2}]\). Its true value is zero. Thus \(u_B\) lies between fixed multiples of \(a_1^2\) and \(a_1^2+1/N\) as respective lower and upper bounds. Its mean has magnitude \(O_L((1+\|z\|)\sqrt{a_1^2+1/N})\). All preceding shape and moment comparisons apply to the contrast. In particular the risk of the directly measured contrast is \(O_P(1/(M G_0))\).

For \(B_4\), use \(W_{14}=\sqrt{1+\lambda^2}B_4+\lambda W_{04}\). Conditional on the upper observations and row factors, the upper entry \(W_{04}\) already has standard deviation at most \(1/\sqrt N\) and mean within \(O_L(1/\sqrt N)\) of its truth. Updating with \(B_4\) moves this conditional mean by at most its previous standard deviation times the absolute standardized innovation. The latter is at most \(C_L(1+\|z\|)\) by the contrast variance and mean bounds. The posterior variance cannot increase. Integrating the squared bound in \(z\) using the Gaussian envelope and the lower shape normalizer shows \(E[(W_{04}-1)^2\mid D]=O_P(1/N)\). Squaring the raw-entry identity gives the direct upper rate since \(M G_0\le N\); the earlier adaptive lower bound for this same raw target gives the matching lower rate.

For \(B_5\) the fourth column has no lower or contrast observation. Its conditional raw-target variance remains \(u=a_1^2+q_1^2/(1+N\rho^2)\) and its mean error is bounded by \(C_L(1+\|z\|)\sqrt{a_1^2+1/N}\). The experimental shape weight from the fifth column has the single-factor comparison \((1+Ma_1^2)^{-1/2}\), with the same \(z\) envelope and core lower bound as above. The perpendicular numerator and denominator calculation therefore gives exactly the stated orthogonal rate. This example distinguishes two fixed acquisition choices using higher-order mass around a specified singular fit even when their first-order Fisher matrices and measured true contrast means agree.
