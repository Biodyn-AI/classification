> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# The number of direct Bernoulli or Poisson experiments needed to revise a continuous posterior

A continuous observational posterior can favor one target value so strongly that a sequence of informative direct observations initially leaves its mean prediction there. The escape cost from the observational posterior, the KL divergence per new observation, and the variance of its log likelihood ratio determine a sharp transition. This calculation allows experimentally distinct response distributions even when their local Fisher information agrees.

## Transfer theorem

Let \(\nu_N\) be the possibly random **observational** posterior of a scalar natural parameter \(\eta\) supported on a compact interval \(I\) interior to an open natural parameter domain. Fix distinct interior values \(\eta_0,\eta_1\), the favored value and the actual experimental truth. New observations are conditionally independent of the observational data given the truth and are i.i.d. from
\[
 dP_\eta(y)=\exp(\eta X(y)-A(\eta))\,dH(y).
\]
Assume \(A\) is twice continuously differentiable on a neighborhood of \(I\), with \(0<c\le A''\le C\) on \(I\). Write \(a_N=e^{-\ell_N}\) with deterministic \(\ell_N\to\infty\). Suppose there exist \(j>0\), a fixed open interval \(J\subset I\) about \(\eta_1\), and nonnegative \(e_N=o_P(\sqrt{\ell_N})\) such that, with probability tending to one under the actual observational law,
\[
 \int |\eta-\eta_0|^j \nu_N(d\eta)\ \le\ a_N e^{e_N},\qquad
 \nu_N(d\eta)\big|_J\ \ge\ a_N e^{-e_N}{\bf1}_J\,d\eta. \tag{1}
\]
The second inequality only requires a lower density component on \(J\); atoms are unnecessary. The proof also applies when the bounds hold with tight random constants in place of \(e^{\pm e_N}\). The truth may be observationally indistinguishable from a baseline truth, as in the matrix specialization below.

For any bounded continuous target \(g\) on \(I\), with \(\Delta_g=g(\eta_1)-g(\eta_0)\ne0\), use the actual posterior mean \(\widehat g\) after \(m\) direct observations. This includes \(g(\eta)=\eta\) and the future mean \(g(\eta)=A'(\eta)\) of the sufficient statistic. Define
\[
 K=D_{\rm KL}(P_{\eta_1}\Vert P_{\eta_0})
   =(\eta_1-\eta_0)A'(\eta_1)-A(\eta_1)+A(\eta_0),\qquad
 V=(\eta_1-\eta_0)^2 A''(\eta_1)>0 .
\]
For integer budgets satisfying \((mK-\ell_N)/\sqrt{m V}\to s\) with \(s\) finite or infinite, the posterior mean tends to the two endpoints in the following sense. Under the truth its limiting law puts mass \(\Phi(s)\) at \(g(\eta_1)\) and mass \(\Phi(-s)\) at \(g(\eta_0)\). Thus
\[
 \Pr\{|\widehat g-g(\eta_1)|\le h\}\longrightarrow\Phi(s)
 \quad(0<h<|\Delta_g|),\qquad
 E(\widehat g-g(\eta_1))^2\longrightarrow\Delta_g^2\Phi(-s).
\]
The expectation averages over both stages. Any bounded continuous loss follows by taking its value at each endpoint with these same probabilities. For squared prediction of a fresh noisy response \(X\), add \(A''(\eta_1)\) to the squared error of its conditional mean. The threshold concerns this specified posterior estimator. A direct sample average of \(X\) consistently estimates \(A'(\eta_1)\) for every diverging count.

For a fixed miss probability \(0<\delta<1\), the **minimum direct count** giving success at least \(1-\delta\) has expansion
\[
 m_\delta=\frac{\ell_N}{K}+\sqrt{\frac{V\ell_N}{K^3}}\ \Phi^{-1}(1-\delta)
              +o(\sqrt{\ell_N}). \tag{2}
\]
For expected squared-error tolerance \(0<R<\Delta_g^2\), use \(\delta=R/\Delta_g^2\). The same two terms hold if the decision may stop early while collecting the same direct observation type, or may take zero observations. No comparison across arbitrary nonlinear sensors follows from this theorem.

## Proof

Under \(P_{\eta_1}\), \(S_m=\log(dP_{\eta_1}^m/dP_{\eta_0}^m)\) has mean \(mK\), variance \(mV\), and the ordinary central limit theorem applies. In the critical regime \(m\asymp\ell_N\), choose a deterministic \(w_N\to\infty\) with \(w_N=o(\sqrt{\ell_N})\) and \(w_N\gg\log\ell_N\) such that \(e_N=o_P(w_N)\). Existence follows from \(e_N/\sqrt{\ell_N}\to_P0\) by a diagonal choice. The probability of \(|S_m-\ell_N|\le 3w_N\) tends to zero for finite standardized offsets and also when the absolute standardized offset diverges. The CLT has a continuous limit, which suffices even for lattice Bernoulli and Poisson statistics.

Take the favored interval \(C_N=\{|\eta-\eta_0|\le \ell_N^{-2}\}\). Its prior complement has mass at most \(\exp(-\ell_N+e_N+2j\log\ell_N)\). For \(m=O(\ell_N)\), uniformly in \(\eta\in C_N\) and every prefix through \(m\), its log likelihood differs from the likelihood at \(\eta_0\) by \(o_P(1)\): the difference is bounded by \(\ell_N^{-2}(\sum_{i\le m}|X_i|+m\sup_I|A'|)\). Let \(L_i(\eta)=dP_\eta^i/dP_{\eta_1}^i\). Conditional on the first-stage data, \(\int_{C_N^c} L_i(\eta)\nu_N(d\eta)\) is a nonnegative martingale. Its maximum exceeds \(e^{w_N}\nu_N(C_N^c)\) with conditional probability at most \(e^{-w_N}\). On the low side \(S_m\le\ell_N-3w_N\), the denominator is at least \((1-o_P(1))e^{-S_m}\). Hence posterior mass outside \(C_N\) tends to zero there and \(\widehat g\) stays near \(g(\eta_0)\). Bounded \(m\) obeys the same conclusion. When \(m=o(\ell_N)\), the law of large numbers or a first-moment bound gives \(S_m=o_P(\ell_N)\) as well.

On the high side \(S_m\ge\ell_N+3w_N\), compare all likelihoods to that at \(\eta_1\). For \(|\eta-\eta_1|\le m^{-1/2}\),
\[
 \log L_m(\eta)=m(\eta-\eta_1)(\overline X-A'(\eta_1))
    -m[A(\eta)-A(\eta_1)-A'(\eta_1)(\eta-\eta_1)]=O_P(1)
\]
uniformly. By (1) the posterior denominator is at least \(a_N e^{-e_N}m^{-1/2}e^{-O_P(1)}\) for large \(m\). The mass from \(C_N\) before dividing is at most \(e^{-S_m+o_P(1)}\), negligible against this denominator. Outside any fixed \(\epsilon\)-neighborhood of \(\eta_1\) the likelihood ratio is at most \(e^{-c_\epsilon m}\) with high probability, by curvature and concentration of \(\overline X\). The remaining mass outside \(C_N\) costs at most \(a_N e^{e_N}\ell_N^{2j}\) before this likelihood factor, so its normalized contribution also vanishes if \(m\asymp\ell_N\). If \(m/\ell_N\to\infty\) the unsplit \(e^{-c_\epsilon m}\) bound beats the entire denominator cost, including its \(m^{-1/2}\) factor. Continuity and boundedness of \(g\) now give the distribution and averaged-loss assertions. The \(\log m\) from integration over the alternative and \(2j\log\ell_N\) from excluding the baseline are both \(o(\sqrt{\ell_N})\) in the critical window. Logarithmic accuracy only to order \(o(\ell_N)\) in (1) need not preserve that window.

For stopping with at most \(m=O(\ell_N)\) direct data, couple every policy to all \(m\) observations. Reversing their independent log-likelihood increments gives \(\Pr_1(\max_{i\le m}(S_i-S_m)>w_N)\le e^{-w_N}\), by the maximal inequality applied to the reversed product of \(dP_{\eta_0}/dP_{\eta_1}\). Adjust the numerical margin from \(3w_N\) to \(5w_N\). The preceding core lower bound and off-core martingale bound then hold simultaneously for every stopping time on the low side. Thus success cannot exceed \(\Phi(s)+o(1)\) and risk cannot go below \(\Delta_g^2\Phi(-s)-o(1)\). Fixed-count acquisition attains both. This gives monotonicity for the class with an available budget; equivalently, counts below the candidate second-order term can be excluded along subsequences. Positive or negative fixed perturbations of order \(\epsilon\sqrt{\ell_N}\) in (2) yield strict slack, which proves the inversion.

The Gaussian limit of a simple-hypothesis log likelihood ratio and second-order testing theory are established results. What (1) checks here is when that simple-hypothesis transition also controls the *mean of a continuous random posterior*, including the integrated mass of intermediate parameter values. Related sequential testing work uses a different decision criterion and stopping-length constraints. [Li and Tan, Second-Order Asymptotics of Sequential Hypothesis Testing](https://arxiv.org/abs/2001.04598)

## Matrix anchors and two direct measurement channels

Use the \(3\times5\) rank-at-most-two prior and original unit-Gaussian observational anchors with upper truth \((1,0,0,1,1)\), lower slopes \((0.2,-0.15)\) and raw target \(T=W_{14}\). The favored value is \(t_0=0.2\). Change only the true target to \(t_1=t_0+\operatorname{arctanh}(1/2)\). Parameterize the direct sensor by \(u=\tanh(T-t_0)\in[-1,1]\), so the true change is from \(u_0=0\) to \(u_1=1/2\). The centering constant is part of the declared sensor. The observational laws at these two matrix truths coincide. The anchor moment bound passes to \(u\) because \(\tanh\) is Lipschitz. The anchor density lower bound at \(t_1\) passes to an interval about \(1/2\) by the locally invertible smooth link. Scaling \(u\) to each natural parameter preserves (1). Thus the already-derived critical cost is \(\ell_N=\log\log N\); one additional fully observed zero anchor increases it to \((\log N)/2\). [Anchor mass and density proof](../mean_budget/departures.md)

| One response | Baseline and alternative response means | \(K\) per probe | \(V\) per probe |
|---|---|---:|---:|
| Bernoulli, \(\eta=2u,\ A(\eta)=\log(1+e^\eta)\) | \(1/2,\ p=e/(1+e)\) | \(p-\log((1+e)/2)\) | \(p(1-p)\) |
| Poisson, \(\eta=u,\ A(\eta)=e^\eta\) | \(1,\ e^{1/2}\) | \(1-e^{1/2}/2\) | \(e^{1/2}/4\) |

Both channels have Fisher information 1 with respect to \(u\) at baseline: \(4(1/2)(1-1/2)=1\) and \(e^0=1\). Composition with the same matrix observable gives the same parameter-space Fisher matrix. The positive KLs differ (about 0.111 and 0.176), hence the leading Poisson count is about 63% of the Bernoulli count at equal per-observation cost. This is a comparison of declared sensor types for a fixed finite departure. The two sensor likelihoods have different global shapes. One can report posterior mean of the common bounded scalar \(u\), or posterior mean response probability/intensity in its own units. For the latter the loss limits use the corresponding response-mean change in the table. The theorem does not require extending the Gaussian raw-target result to an unbounded log-intensity.

## Numerical checks

The frozen protocol and data (`outcome_check/protocol.json`) specify two verifications. A continuous uniform-core/uniform-background prior with mass \(e^{-\ell}\) in its broad component checks both channels and their confidence windows. A separate finite check takes the actual \(3\times5\) anchor-updated Gaussian mixture, transforms each conditional target through the sensor link, and integrates the non-Gaussian likelihood. Both enumerate the binomial or Poisson sufficient-statistic law under the true alternative, omit at most \(2\times10^{-12}\) of its probability, and use two quadrature refinements. The recorded MSE is for the posterior mean of the scientific scalar \(u\); plain bounded maximum-likelihood estimates are compared at identical counts. Raw results (`outcome_check/results.csv`) · Reproduction and checks (`outcome_check/README.md`)

All 17 frozen comparisons passed. At \(\ell=512\), the central-window counts were 4,615 for Bernoulli and 2,915 for Poisson, with success probabilities 0.4526 and 0.4504 against the limit 0.5. In the actual matrix mixture at \(N=2^{24}\) and zero-centered observational scores, moving from 16 to 64 probes raised success from 0.1539 to 0.8194 for Bernoulli and from 0.3251 to 0.9156 for Poisson. The largest change in success across matrix quadrature refinements was 0.00668. The continuous-prior sweep and finite matrix calculation use different log costs and provide distinct checks.
