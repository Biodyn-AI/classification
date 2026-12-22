# Rare target scores change the dataset-averaged rates

Use the model and notation of the [seed derivation](README.md). Fix \(0<\alpha<1\), set \(M=\lfloor N^\alpha\rfloor\), \(\delta=\sqrt{M/N}\), and \(L=\sqrt{\log(1/\delta)}\). Let \(E_0\) average over the actual Gaussian observational and intervention datasets at zero truth. Then

\[
 E_0[R_d]\sim \frac{L}{2\sqrt{NM}}E_s[D(s)^{-1}],\qquad
 E_0[\mu^2]\sim \frac{1}{4L\sqrt{NM}}E_s[D(s)^{-1}].
\]

The expectation in the constants uses the two-dimensional Gaussian observational score. In particular the ratio of these two risks is asymptotic to \(2\log(1/\delta)=\log(N/M)\). This contrasts with the typical-data orders \((NM)^{-1/2}\) and \(N^{-1}\), respectively. The discrepancy arises because a Gaussian target score on the scale \(L\) can move posterior mass to an otherwise unlikely target value. The proof below uses the polynomial allocation to ensure \(L^j/\sqrt M\to0\) for any fixed \(j\), and \(\log N=O_\alpha(L^2)\).

## Scaled target prior

Condition on the upper score \(s\). Give the scaled experimental mean \(u=\sqrt M ac\) its unnormalized prior density after the observational likelihood has been applied, with the common \(N^{-1/2}\) removed. Conditional on \(x=\sqrt N|a|\), it is uniform on \([-\delta x,\delta x]\), hence

\[
 g(u)=\int_{|u|/\delta}^{\sqrt N}\frac{q(x,s)}{2\delta x}dx,\qquad |u|\le\sqrt M,
\]

and \(g=0\) outside this interval. Define \(J_j(t)=\int u^j g(u)e^{-(u-t)^2}du\). Draw and mean-squared risks in \(u\) units are \(J_2/J_0\) and \((J_1/J_0)^2\). Convert these to target units by division by \(M\).

The following estimates are used throughout. All bounds specified as uniform in \(s\) hold for \(\|s\|\le3L\).

1. The total mass differs from \(D=D(s)\) by at most \(1/\sqrt N\), since \(q(x,s)\le x^{-2}\). Also \(D\ge c/(1+\|s\|)\) by restricting the Gaussian convolution for \(D\) to \(|z-s|\le1\).
2. \(u^2g(u)\le\delta/4\) for every \(u\). On \(\delta^{1/2}\le|u|\le4L\), \(u^2g(u)=(\delta/4)(1+o(1))\) uniformly in the stated scores. Indeed \(x\ge|u|/\delta\) then exceeds \(\|s\|\) by at least \(\delta^{-1/2}-3L\). The Gaussian disk mass \(x^2 q(x,s)\) differs from one by at most \(e^{-(x-\|s\|)^2}\). Ending the integral at \(\sqrt N\) instead of infinity subtracts a relative fraction at most \(u^2/M=o(1)\) from its constant-kernel approximation.
3. With \(b=L^{-2}\), \(\int_{|u|>b} g(u)du\le\delta/(2b)\). Also \(\int |u|g(u)du\le C\delta(1+\log N)\), by integrating the conditional uniform first absolute moment \(\delta x/2\) against \(q(x,s)\le\min(1,x^{-2})\).
4. For all \(s,t\), \(J_2/J_0\le t^2+1/2\). The unweighted \(|U|\) for \(U\sim\mathcal N(t,1/2)\) has folded-normal law. Reweighting it by the decreasing function \(g(|U|)\) can only decrease the expectation of the increasing function \(|U|^2\) (the covariance has nonpositive sign, by an independent-copy argument). This also bounds the squared posterior mean by Jensen's inequality.

## Dataset average for a posterior draw

On \(|t|\le 2L\), the region \(|u|\le b\) contributes \(D(1+o(1))\) to \(e^{t^2}J_0\), uniformly for \(\|s\|\le3L\), by estimates 1 and 3 and \(|2tu-u^2|=O(1/L)\). Its complement contributes at most \(C\delta L^2 e^{t^2}\). Thus \(e^{t^2}J_0\sim D\) uniformly for \(|t|\le(1-\eta)L\) for each fixed \(0<\eta<1/2\), and it is bounded below by \(cD\) on the full interval. Estimate 2 yields \(J_2\sim\sqrt\pi\delta/4\) uniformly for \(|t|\le 2L\): exclude \(|u|<\delta^{1/2}\) and \(|u|>4L\) at negligible Gaussian mass cost.

For fixed \(s\), the Gaussian \(t\)-average of the draw risk on \(|t|\le(1-\eta)L\) is therefore \((1-\eta)\delta L/(2D)(1+o(1))\), in \(u\) units. The two strips \((1-\eta)L\le |t|\le(1+\eta)L\) contribute \(O(\eta\delta L/D)\) by the preceding uniform bound, while the remainder beyond \((1+\eta)L\) contributes \(o(\delta L)\) by estimate 4 and a Gaussian tail integral. Sending \(\eta\downarrow0\) gives the first constant conditional on \(s\).

## Dataset average for the posterior mean

For \(L/2\le t\le2L\), split each integral into \(|u|\le b\), \(t/2\le u\le3t/2\), and the remainder. The first region contributes \(D e^{-t^2}(1+o(1))\) to \(J_0\), and \(O(\delta(1+\log N)e^{-t^2})=o(\delta/t)\) in absolute value to \(J_1\). Estimate 2 and Gaussian integration give on the middle region

\[
 J_{0,\mathrm{mid}}\sim\frac{\delta\sqrt\pi}{4t^2},\qquad J_{1,\mathrm{mid}}\sim\frac{\delta\sqrt\pi}{4t}.
\]

The approximation is uniform: for \(|u-t|\le\sqrt t\), replace the relevant powers of \(u/t\) by one with an error tending to zero. The rest of the middle region has a Gaussian tail bounded by \(O(e^{-t/2})\) and comparable powers of \(u/t\). On the remaining region \(|u|>b\) and \(|u-t|\ge t/2\). Its zeroth and absolute first contributions are bounded by \(C\delta L^2 e^{-t^2/4}\) and \(C\delta(1+\log N)e^{-t^2/4}\) using estimate 3. These are negligible compared to the two middle-region equivalents. All relative errors here are uniform for \(\|s\|\le3L\).

It follows that \(J_1/J_0\sim t r/(1+r)\) uniformly in this interval, where

\[
 r(t)=\frac{\delta\sqrt\pi\,e^{t^2}}{4D t^2}.
\]

By sign symmetry the negative-score interval contributes identically. Averaging this approximation against the two Gaussian tails gives

\[
 \frac{2}{\sqrt\pi}\int_{L/2}^{2L} e^{-t^2}\left(\frac{tr}{1+r}\right)^2dt
 =\frac{\delta}{4D}\int_{r(L/2)}^{r(2L)}\frac{dr}{(1+r)^2(t-1/t)}
 \sim\frac{\delta}{4DL}.
\]

Here \(dr/dt=2(t-1/t)r\). For each fixed \(r>0\), \(t/L\to1\); the integration endpoints tend to zero and infinity. Dominated convergence applies after multiplication by \(L\) because \(L/(t-1/t)\le3\) for large \(L\) throughout the interval. For \(|t|\le L/2\), estimate 3 bounds \(|J_1|\le C\delta(1+\log N)\). The core lower bound on \(J_0\) shows the contribution here is \(O(L\delta^{7/4}(1+\log N)^2/D^2)\), negligible on the claimed scale. For \(|t|\ge2L\), estimate 4 controls both tails by \(O(L\delta^4)\).

## Averaging over the observational data

For \(\|s\|\le3L\), the preceding estimates bound the conditional expectations divided by their respective scales \(\delta L\) and \(\delta/L\) by \(C(1+\|s\|)\). For the mean, use the integral bound \(L/(t-1/t)\le3\) and the estimates outside its integration interval. For \(\|s\|>3L\), the unconditional contribution in \(u\) units is at most \(P(\|s\|>3L)=e^{-9L^2}\), since estimate 4 averages to one over \(t\). Dominated convergence on the truncated scores gives the stated two expectations, using \(\delta/M=1/\sqrt{NM}\). This argument controls score tails before integrating asymptotic equivalents.

## Independent numerical check of the target-score transition

At \(s=0\), the identity \(q(x,0)=(1-e^{-x^2})/x^2\) permits direct integration of \(g\) via \(P(z)=(1-e^{-z})/z+E_1(z)\), giving \(g(u)=[P((u/\delta)^2)-P(N)]/(4\delta)\) on its support. `annealed_check.py` uses this density, integrates \(u\) on a log grid and integrates over the Gaussian target scores. The locally frozen `annealed_predictions.json` fixes five values of \(\delta\), two quadrature refinements and the endpoint tolerance. At \(\delta=2^{-192}\), the ratios of the draw and mean-squared risks to their respective fixed-\(s\) predictions were 1.02342 and 0.98070, both within the 12% tolerance. At \(\delta=2^{-8}\) the ratios were 1.25088 and 0.89035. `annealed_heldout.csv` records both quadrature orders. This check averages over the target score at \(s=0\); the integral over the distribution of observational scores is justified above.
