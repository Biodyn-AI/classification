> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Full repeated-data risk of the direct posterior mean at a nonzero rank-one truth

For the \(3\times5\) model of [the rank-one calculation](../nonzero_rank.md), fix \(0<\alpha<1\) and take \(M=\lfloor N^\alpha\rfloor\) direct raw target measurements. Let \(G=1+\log(N/M)\). For fixed compact truth bounds from that calculation,
\[
      E_*[(E[T\mid D]-T_*)^2]\ \sim\ \frac{2}{M G}.
\]
This averages over **both** the observational and experimental Gaussian scores. The [bounded-observational-score argument](critical.md) already gives the lower bound because a fixed observational score box has probability bounded below. Its direct upper-bound constants can grow with that box. The argument below gives a uniform upper bound for a growing score box and controls its complement. Together with the fixed-observational-score equivalent (`limit.md`), it proves the stated constant. Uniform majorants may depend on fixed \(\alpha\) and the truth bounds.

## A uniform representation of the observationally updated target law

Use \(n=N,\ m=M,\ h=\sqrt{m/n}\). Standardized upper-row noise is denoted \(u_j\), lower-anchor noise \(l_j\in\mathbb R^2\), and the standardized target score \(s\). They are independent standard Gaussians under the truth. Work first on \(\|(u,l)\|\le H,\ |s|\le H\) with \(H=C_0\sqrt{\log n}\) for a fixed large \(C_0\). The target variable in scaled units is \(Y=\sqrt m(T-T_*)\). As in the other derivations \(e=a/r\) and \(e_\perp\) completes a unit frame in the lower-row plane. Write \(w_\parallel=e^\top w,\ w_\perp=e_\perp^\top w\) and \(c=e_1\), the first component of \(e\) in the original row basis (it can be negative).

The nuisance transformation for fixed \(\rho,r,e\) is exact:
\[
 \tau=(1+nr^2)^{-1/2},\quad
 q_\parallel=\rho v_\parallel+z_\parallel/(\sqrt n\,\tau),\qquad
 q_\perp=\rho v_\perp+z_\perp/\sqrt n.
\]
Let \(D_a=I+naa^\top\), \(\mu_j=n\rho x_jq/(1+n\rho^2)\) for the observed upper mean \(x_j=x^*_j+u_j/\sqrt n\), and \(S=aa^\top+qq^\top/(1+n\rho^2)\). Put \(Q=D_a^{-1/2}q=(\tau q_\parallel,q_\perp)\) in this frame. Then
\[
 D_a^{-1/2}(I+nS)D_a^{-1/2}=I+\frac{n}{1+n\rho^2}QQ^\top .
\]
The nonzero upper anchor is the first one with value \(\beta\). After the common \((1+nr^2)^{-3/2}\) lower-anchor determinant and the \(z\) Jacobian factor \((1+nr^2)^{1/2}\) are extracted, the radial weight is \(r/(1+nr^2)\). Multiply it by \(n\) for convenience. The common upper factors and the observational score-only likelihood constants can be removed from all integrals. In particular we use the Gaussian likelihood exponent relative to its saturated maximum, so its exponentials are at most one before the nuisance change of variables.

Choose \(0<\eta<(1-\alpha)/4\), \(r_0=n^{-1/2+\eta}\), and temporarily restrict to \(\|z\|\le B_0\sqrt{\log n}\) for a sufficiently large fixed \(B_0\). At \(r\ge r_0\), uniformly on this set,
\[
 Q=(0,\rho v_\perp)+O(n^{-\eta}\sqrt{\log n}),\qquad
 D_a^{-1/2}\sqrt n(\overline Y_j-\mu_j)
 =
 \binom{-1_{\{j=1\}}(\beta/\rho)z_\parallel}
       {g_j-1_{\{j=1\}}(\beta/\rho)z_\perp}
       +O(n^{-\eta}\log n),
 \qquad
 g_j=e_\perp^\top(l_j-vu_j).
\]
These expansions hold on the physical \(q\)-cube; in the terms involving noisy upper rows \(\tau q_\parallel=\tau \rho v_\parallel+z_\parallel/\sqrt n\), which remains small even where the longitudinal slope itself varies substantially. In the perpendicular terms \(q_\perp=\rho v_\perp+O(B_0\sqrt{\log n/n})\). The bounded true upper observations contribute an upper prior shape factor \(F(\rho)=\rho^{-5}\exp[-\sum_j(x^*_j)^2/(2\rho^2)]\) times \(1+o(1)\). These estimates follow by expanding the displayed exact Gaussian formulas; all quadratic exponents have uniform additive error \(O(n^{-\eta}(\log n)^2)=o(1)\). Also \(nr/(1+nr^2)=(1+o(1))/r\).

Completing the two Gaussian squares in \(z\), the unnormalized high-radius observational distribution is therefore, uniformly up to \(1+o(1)\) on the stated truncations,
\[
 {\bf1}_{q\ {\rm in\ cube}}\ \frac{dr}{r} A(e,\rho)\,de\,d\rho\
            \mathcal N(dz_\parallel;0,\rho^2/\beta^2)\
            \mathcal N(dz_\perp;\rho g_1/\beta,\rho^2(1+v_\perp^2)/\beta^2),
\]
where, up to common factors,
\[
 A(e,\rho)=F(\rho)\frac{\rho^2}{\beta^2(1+v_\perp^2)}
 \exp\!\left[-\frac{g_2^2+g_3^2}{2(1+v_\perp^2)}\right].
\]
Here \(de\) denotes uniform angle measure. In particular the longitudinal nuisance coordinate is centered independently of the observational scores at this order. Write \(\mathcal A=\int A(e,\rho)\,de\,d\rho\). It is positive and at least a constant times \(\exp(-C H^2)\). More importantly, \(|\partial_\theta\log A|\le C(1+H^2)\) uniformly. For some \(b_0,c_0>0\),
\[
 \int_{|c|\ge b_0/(1+H^2)} A\,de\,d\rho \ \ge c_0\mathcal A.
\]
Indeed each excluded angle arc around a zero of \(c\) has length of order \((1+H^2)^{-1}\); an adjacent retained arc of equal length has comparable pointwise amplitude by the log derivative bound. This deals with observational score vectors that favor directions nearly orthogonal to the target row.

The truncation in \(z\) has negligible effect. With \(\|q\|_\infty\le1\), the exact likelihood in the \(z\) variable is at most \(C\exp(C H^2-c'\|z\|^2)\) times its common radial factor, throughout \(0\le r\le1\). This follows from the nonzero first-anchor residual and bounded condition number of the whitened matrix above, just as in the fixed-score proof. Its integral over \(\|z\|>B_0\sqrt{\log n}\) is \(O(n^{-D})\) for any prescribed \(D\), by increasing \(B_0\) after fixing \(C_0\); the radial integral contributes only \(O(\log n)\). The same is true of the approximate normal tails after accounting for the \(O(H)\) transverse center. On the growing score box the exact shape-specific posterior mean of \(Y\) has magnitude \(O(\sqrt m+H)\), because the direct Gaussian update is a convex combination of \(s\) and the bounded centered pre-experimental raw mean times \(\sqrt m\). All tail contributions to unnormalized evidence and first moments are thus negligible even relative to \(\mathcal A\,n^{-D'}\) for any fixed \(D'\), by a sufficiently large \(B_0\).

## Conditioning a direct experimental score

Put \(X=\sqrt m\,r c\) and fix \(r\ge r_0\) in the preceding representation. The conditional normal law of \(Y\) before the intervention has mean \(b\) and variance \(V\) with
\[
 b=(\gamma_1/\rho)X z_\parallel+O(h\,(\log n)^2),\qquad
 V=X^2+O(h^2).
\]
Indeed the first-row-factor slope deviation has target-row projection \(c\,r z_\parallel+O((\log n)/\sqrt n)\); this also accounts for \(\sqrt{r^2+1/n}-r\le1/\sqrt n\). No division by \(c\) is used. The errors are uniform on the physical truncated cube and growing score box. The conditional evidence for \(s\) is
\[
 K=(1+V)^{-1/2}\exp[-(s-b)^2/(2(1+V))].
\]
Denote by \(K_0\) its value at \(b=(\gamma_1/\rho)X z_\parallel,\ V=X^2\). Uniformly \(K/K_0=1+o(1)\): \(|s-b|/\sqrt{1+X^2}=O(\sqrt{\log n})\), and the preceding errors give uniform \(o(1)\) in the log kernel. The shape-specific signed posterior mean \( (b+Vs)/(1+V)\) differs by \(O(h\,(\log n)^3)\) from its value at these approximations. These estimates also apply under restrictions on \(s\) inside its larger box.

For the retained high-radius component let \(D(s)\) be its evidence and \(B(s)\) its unnormalized first moment for \(Y\). We claim for \(s_0\) from [the conditional calculation](critical.md), the large root of \(G s_0 e^{-s_0^2/2}=1\), that
\[
  D(s)\gtrsim \mathcal A G e^{-s^2/2},\quad |B(s)|\lesssim\mathcal A
       \quad (|s|\le s_0),\qquad
  D(s)\gtrsim\mathcal A/|s|\quad (s_0\le|s|\le H).
\]
All constants here are independent of the realized observational scores in the growing box.

For the first lower bound take \(r_0\le r\le1/[\sqrt m(1+s_0)]\). The \(dr/r\) length is comparable to \(G\). On this region the full fixed-probability normal set \(|z_\parallel|\le1,\ |z_\perp-\rho g_1/\beta|\le1\) is inside the cube for large \(n\) since \(\rho v\) is uniformly interior. There \((1+|s|)|b|=O(1)\) and \(K\gtrsim e^{-s^2/2}\). For the second lower bound restrict \(|c|\ge b_0/(1+H^2)\) and \(|s|\le|X|\le2|s|\). This lies inside \([r_0,1]\) and the radii are at most \(2H(1+H^2)/(b_0\sqrt m)=o(1)\); the same normal set is again inside the physical cube. Its determinant and exponent give \(K\gtrsim1/|s|\) and its \(dr/r\)-width is \(\log2\). Apply the retained angle-amplitude bound.

For the first-moment upper bound one may drop the cube indicator after taking an absolute value. At fixed \(e,\rho,r\), integration over the full centered \(z_\parallel\) normal averages \(K_0\) to
\[
 (1+\sigma^2 X^2)^{-1/2}\exp[-s^2/(2(1+\sigma^2X^2))],
 \qquad \sigma^2=1+\gamma_1^2/\beta^2 .
\]
After weighting this normal by \(K_0\), the expected absolute \(z_\parallel\) is at most \(C[1+|X s|/(1+X^2)]\), by a scalar Gaussian update. The absolute first-moment factor before this last integration is bounded by \(C(|X||z_\parallel|+X^2|s|)/(1+X^2)+O(h(\log n)^3)\). Thus, putting \(x=|X|\), it suffices to integrate
\[
 \frac{C}{1+x}e^{-c s^2/(1+x^2)}
 \left(\frac{x}{1+x^2}+\frac{x^2 |s|}{1+x^2}\right)
\]
against \(dr/r=dx/x\) where \(c\ne0\); in this display the positive exponential constant is independent of the angle. The integral is uniformly bounded over all \(s\): at \(x\le1\) the score contribution is at most \(C|s|e^{-c's^2}\int_0^1 x\,dx\); at \(x\ge1\) it is at most \(C|s|\int_1^\infty e^{-c's^2/x^2}dx/x^2\). The other term is absolutely integrable at both endpoints. Angles with \(X\equiv0\) have zero angle measure. The uniform approximation error costs \(O(h(\log n)^4)\mathcal A=o(\mathcal A)\). Multiplication by the amplitude and integration give the claimed numerator bound.

The high-radius observational component has total prior mass \(O(\mathcal A\log n)=O_\alpha(\mathcal A G)\) before the experiment (drop the physical cube restriction). For \(s_0\le|s|\le H\) its conditional posterior second moment of \(Y\) is at most \(C s^2\). The contribution of \(|Y|\le4|s|\) is immediate. Above that threshold the unnormalized second moment is at most \(C\mathcal A G s^2 e^{-9s^2/2}\); divide by the high-score denominator bound. For \(|s|\le s_0\) its squared posterior mean is at most \(C G^{-2} e^{s^2}\). Integration of these two bounds against the *true* Gaussian score law contributes \(O(1/G)\).

It remains to include low radii without assuming their mass is comparable to \(\mathcal A\). At \(r<r_0\) on the truncated \(z\) set, \(|b|+\sqrt V\le C\sqrt m(r_0+n^{-1/2})(\log n)^2=o(G^{-1/2})\). This follows directly from the exact nuisance transformation and \(q\)-cube bound. On \(|s|\le H\), the shape-specific absolute posterior mean is bounded by \(|b|+V H=o(G^{-1/2})\). The full posterior mean is a convex combination of these small conditional means and the high-radius component's mean, plus negligible \(z\) tails: the high-radius denominator is at least a fixed multiple of \(\mathcal A/H\) throughout the box (for low scores its minimum is at \(s_0\)). This step permits low-radius mass to be arbitrarily amplified by the anchor scores. We have consequently bounded the experimental-score integral over \(|s|\le H\) by \(O(1/G)\) uniformly over \(\|(u,l)\|\le H\) in scaled \(Y\)-units.

Finally, without score restrictions the conditional posterior mean of \(Y\) has square at most \(C[m+(m/n)\|u\|^2+s^2]\). Bounded \(\rho,q\), compact true upper signals and the convex-combination direct update give this bound for every shape. The complement of the joint score box has a finite-dimensional Gaussian tail; choosing \(C_0\) large makes its expected contribution \(o(1/G)\) even with the factor \(m\). This proves the uniform integrability step for the sharp constant. Couple every observational sample size to the same finite standard Gaussian score vector \(Z_0\). The truncated function
\[
 {\bf1}_{\|Z_0\|\le H} G\, E_s[(\sqrt m(\widehat T-T_*))^2{\bf1}_{|s|\le H}\mid Z_0]
\]
is uniformly bounded by the growing-box estimates and tends to 2 for each fixed \(Z_0\) by the moving experimental-score result (`limit.md`). At each fixed \(Z_0\), truncating \(|s|>H\) costs \(o(1)\) after this normalization by the unrestricted polynomial bound above. Dominated convergence, followed by the joint Gaussian complement bound, gives \(mG E_*[(\widehat T-T_*)^2]\to2\). All estimates used here continue to hold for \(\log M/\log N\) in a compact subinterval of \((0,1)\).

## Two direct-design counts with explicit constants

For tolerance \(N^{-\beta}\) with \(0<\beta<1\) fixed, choosing \(M\sim [2/(1-\beta)]N^\beta/\log N\) gives \(E_*[(\widehat T-T_*)^2]\sim N^{-\beta}\). For a target success probability \(1-\delta\) on a realized dataset, let \(z_\delta=\Phi^{-1}(1-\delta/2)\) and
\[
 q_\delta=F(z_\delta)^2
       =2\pi(1-\delta)^2 e^{z_\delta^2},\qquad
 F(z)=2e^{z^2/2}\int_0^z e^{-u^2/2}\,du .
\]
The pivotal limit in the direct calculation (`limit.md`) implies that
\[
 M\sim\frac{q_\delta}{(1-\beta)^2}\frac{N^\beta}{(\log N)^2}
 \quad\Longrightarrow\quad
 P_*((\widehat T-T_*)^2\le N^{-\beta})\longrightarrow 1-\delta .
\]
Indeed \(F\) is odd and strictly increasing; its squared Gaussian quantiles at success probabilities 50%, 90% and 95% are respectively 2.47569, 76.14957 and 264.21134. Smaller or larger positive limiting prefactors on this same polynomial count scale give correspondingly smaller or larger limiting success probability. The inversion below extends both calibrations to the smallest positive deterministic direct count.


### Inverting over all positive direct counts

For fixed \(0<b<1\) and \(0<\delta<1\), define at each \(N\) the smallest integer \(1\le m\le N\) giving \(P_*[(\widehat T_m-T_*)^2\le N^{-b}]\ge1-\delta\), and separately the smallest such integer giving \(E_*[(\widehat T_m-T_*)^2]\le N^{-b}\). These two minima are asymptotic to \(q_\delta N^b/[(1-b)^2(\log N)^2]\) and \(2N^b/[(1-b)\log N]\), respectively, for the stated true matrix, prior and direct schedule.

For either criterion denote its candidate equivalent by \(a_N\). At \(m=\lceil(1+\epsilon)a_N\rceil\) the exact direct asymptotics give strict slack for every fixed \(\epsilon>0\), ensuring that an admissible count exists. To rule out smaller counts, suppose along a subsequence that \(1\le m\le(1-\epsilon)a_N\) met the criterion. Pass to a further subsequence with \(\log m/\log N\to c\in[0,b]\). For \(c<b\), the [uniform small-ball lower bound](critical.md) puts squared error above a fixed positive multiple of \(1/(mG^2)\) with arbitrarily high fixed probability. Since \(mG^2N^{-b}\to0\), this violates the confidence criterion; integrating the same event also violates the expectation criterion. For \(c=b\), pass again to \(m/a_N\to u\in[0,1-\epsilon]\). The pivotal limit and full-data equivalent apply along every such interior polynomial sequence. Under the confidence calibration the normalized tolerance \(mG^2N^{-b}\) tends to \(u q_\delta\), so the success probability tends to \(P(F(Z)^2\le u q_\delta)<1-\delta\), including \(u=0\). Under the expectation calibration the expected-error to tolerance ratio tends to \(1/u>1\), interpreted as divergence at zero. These contradictions establish both lower bounds without assuming finite-sample monotonicity. This proves the positive-count inversion. At a nonzero raw truth the [zero-count calculation](no_probe.md) shows that the observational posterior mean alone fails both criteria. Thus allowing the additional count \(m=0\) gives the same minima for deterministic direct sampling. Other probe directions and adaptive policies require separate comparisons.
