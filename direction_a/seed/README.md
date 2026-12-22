# What the motivating scalar gate predicts

Take independent priors, uniform for \(a,c\in[-1,1]\) and uniform in area for \(b\) on the unit disk in \(\mathbb R^2\). The three axis means are \((ab_1,ab_2,ac)\). The truth is zero. Each observed axis supplies \(N\) replicates and the intervention axis supplies \(M\). Thus the observational count in this normalization is \(2N\). Squared risk is for prediction of the noiseless target mean \(ac\). Add \(1/2\) for MSE against a fresh noisy label. Observation-error variance is \(1/2\) throughout. Constants depend on the prior domain and the likelihood temperature.

## A fixed-score result for Gaussian observations

Write \(s=\sqrt N(\bar Y_1,\bar Y_2)\) and \(t=\sqrt M\bar Y_3\). These are independent, with component law \(\mathcal N(0,1/2)\). The reduced likelihood kernel is

\[
L=\exp[-|\sqrt N a b-s|^2-(\sqrt M a c-t)^2].
\]

The evidence \(Z\) below is the integral of this kernel. The omitted within-group residual and Gaussian constants are parameter-independent. Let \(\mu=E[ac\mid s,t]\), \(R_d=E[(ac)^2\mid s,t]\), and let \(F\) be Dawson's integral \(e^{-t^2}\int_0^t e^{v^2}dv\). Define \(D(s)=\sqrt\pi\,e^{-|s|^2/2}I_0(|s|^2/2)\), where \(I_0\) is the modified Bessel function. For any fixed scores, along any sequence with \(N,M\to\infty\) and \(M/N\to0\),

\[
\sqrt N Z\longrightarrow e^{-t^2}D(s),\qquad
\sqrt{NM}\,R_d\longrightarrow \frac{\sqrt\pi e^{t^2}}{4D(s)},\qquad
\sqrt N\,\mu\longrightarrow \frac{\sqrt\pi e^{t^2}F(t)}{2D(s)}.
\]

At \(s=t=0\) this gives population-Gibbs evidence \(Z\sim\sqrt{\pi/N}\), draw MSE \(R_d\sim1/(4\sqrt{NM})\), and an identically zero mean predictor. For random standardized scores, the scaled quantities converge jointly in distribution to the displayed functions of Gaussian scores. Indeed each finite law can be realized on the same score vector, to which the pointwise limit applies almost surely. The draw risk is of order \((NM)^{-1/2}\) in probability and the squared mean-prediction error is of order \(N^{-1}\) in probability. The limiting draw constant has infinite expectation in \(t\); its pointwise equivalent cannot be integrated to obtain an expected risk. The squared mean-prediction constant also has infinite expectation.

### Derivation

Replace \(a\) by \(|a|\) using joint sign symmetry of \((b,c)\). Put \(x=\sqrt N|a|\), \(\delta=\sqrt{M/N}\), \(q(x,s)=E_b e^{-|xb-s|^2}\), and \(h_j(u,t)=\tfrac12\int_{-1}^1 c^j e^{-(uc-t)^2}dc\). Then \(\sqrt NZ=\int_0^{\sqrt N}q(x,s)h_0(\delta x,t)dx\). For all \(x>0\),

\[
q(x,s)=\frac1{\pi x^2}\int_{|z|\le x}e^{-|z-s|^2}dz,\qquad q\le\min(1,x^{-2}),\qquad x^2q\to1.
\]

Dominated convergence gives the first limit, with \(D(s)=\int_0^\infty q(x,s)dx\). Integrating the disk indicator in \(x\) gives \(D(s)=\pi^{-1}\int e^{-|z-s|^2}|z|^{-1}d^2z\). Angular integration gives \(2 e^{-|s|^2}\int_0^\infty e^{-r^2}I_0(2r|s|)dr\). To evaluate the last integral, average \(e^{2r|s|\cos\theta}\) over a uniform angle, symmetrize in \(r\), and complete the Gaussian square. The remaining angular average is \(\sqrt\pi\,E_\theta e^{-|s|^2\sin^2\theta}=D(s)\) as displayed above.

For the draw numerator, \(N\sqrt M\int (ac)^2L\,d\pi=\int_0^{\sqrt M} x^2q(x,s)h_2(u,t)du\) with \(x=u/\delta\). The first factor tends to one and is bounded by one. Tonelli's theorem and the substitution \(v=u|c|\) give \(\int_0^\infty h_2(u,t)du=\sqrt\pi/4\) for every \(t\). For the first moment, \(N\int ac L\,d\pi=\int_0^{\sqrt M}x^2q(x,s)h_1(u,t)du/u\). For fixed \(t\), \(h_1(u,t)=O_t(u)\) near zero by symmetry, and \(O_t(u^{-2})\) at infinity by substitution. Its integral after division by \(u\) is

\[
\frac14\int_0^\infty\frac{e^{-(v-t)^2}-e^{-(v+t)^2}}{v}dv
=\frac{\sqrt\pi}{2}F(t).
\]

For the equality multiply the integral without the prefactor by \(e^{t^2}\), differentiate in \(t\), and integrate the resulting \(4e^{-v^2}\cosh(2vt)\) over the half-line. The value at \(t=0\) fixes the integration constant. Dominated convergence and division by the evidence complete both moment limits.

## Frozen numerical check

`predictions.json` fixes the alpha grid, standardized scores, exponents, constants, and endpoint tolerance. `predictions.sha256` records its digest. The freeze was local and has no independently timestamped registration. Each of 36 rows in `heldout.csv` records both the finite integral and its prediction. Across nine held-out endpoint settings at \(N=2^{48}\), all 24 nonzero checks passed, with a largest relative error of 0.4804% against the declared 4% tolerance. Symmetric population rows returned zero for the mean. Those very large counts index a sufficient-statistic integral evaluated on a CPU.

From this directory use `python3 -m unittest -v test_seed` for an independent finite quadrature in the original four parameters and a target-reflection check. Run `python3 seed.py` to reproduce the frozen table. Python 3.9.6, NumPy 1.26.4 and SciPy 1.13.1 were used. The main integral uses a noncentral chi-square CDF for the disk probability and one-dimensional quadrature across the common scale. Rows at different counts are deterministic quadratures conditional on the specified scores. No IID replication error bars apply.

[The rare-score derivation](annealed.md) separately averages over both sources of Gaussian randomness under polynomial allocations. It gives a logarithmic ratio between the dataset-averaged draw and posterior-mean risks. Its score-integral check is reproduced with `python3 annealed_check.py`.
