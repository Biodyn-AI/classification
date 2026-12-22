> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Weak reference signals with uneven anchor precisions

In the uneven-anchor experiment (`anchors.md`), allow the true upper signals in the \(k\) complete columns to depend on \(N\), to change sign, or to vanish. Denote them by \(x_j=x_{j,N}\) and assume they are uniformly bounded. The lower truth in each column is \(v x_j\) with \(\|v\|_\infty\le 1/4\). All upper entries retain precision \(N\). Lower entries of anchor \(j\) have known precision \(1\le n_j\le N\). The number of columns, the number of lower rows \(p\ge2\), and the radial prior power \(s>0\) are fixed. The remaining upper signals are bounded and may include a fixed nonzero target-column signal. Keep the same reference factor prior or any joint prior bounded above and below relative to it as in the linked note.

## Relative cost and its estimate

Put \(h_j=\tfrac12\log n_j\), with \(\log 0=-\infty\) for a zero signal, and define
\[
 Q(u)=\log\!\left(1\vee\max_j |x_j|e^{\min(u,h_j)}\right),\qquad
 \ell=\log\int_0^\infty
     \exp\left\{\sum_{j=1}^k\min(u,h_j)-s u-Q(u)\right\}du .           \tag{1}
\]
For the observational posterior the log reciprocal probability of a fixed macroscopic radial shell, e.g. \(1/4<\|a\|<1/2\), equals \(\ell+O_P(1)\). This statement needs no positive lower bound on any signal and describes the *radius*. To interpret it as the cost of moving a prediction, retain an informative witness: some observed column has \(|x_{j_0}|\ge b>0\) and precision \(n_0=n_{j_0}\). In particular a fixed nonzero reference signal suffices. If \(\ell\to\infty\) and \(\ell=O(\log n_0)\), the posterior has mass \(\asymp_P e^{-\ell}\) on every fixed target interval of positive length uniformly separated from the rank-one prediction and has the moment and local-density bounds needed for the departure theorem. When all witness signals decay, (1) still evaluates relative radial mass. Uncertainty in the slopes can then change a missing prediction even at small radius, so the predictive conclusion requires separate control.

Replacing \(x_j\) by its observed upper mean \(\bar x_j\) in (1) gives a directly computable \(\hat\ell\). Uniformly over \(u\),
\[
 |\widehat Q(u)-Q(u)|\le
   \log\!\left(1+\max_j \sqrt N|\bar x_j-x_j|\right).
\]
Indeed \(e^{\min(u,h_j)}\le\sqrt{n_j}\le\sqrt N\), and the two maxima clipped below at one differ by at most the largest standardized error. Taking ratios before logging gives the displayed bound. The same bound applies to \(|\hat\ell-\ell|\) by integration. For fixed \(k\) it is \(O_P(1)\), hence negligible in a budget window of width \(\sqrt\ell\) when the cost diverges. Known precision ratios and the fixed radial power remain inputs to this estimate.

## Likelihood calculation with several weak signals

Let \(r=\|a\|\in(0,1)\), \(D_j=I+n_j aa^\top\). Conditional on the row factors and upper data, each lower column has mean \(g\bar x_j q\), \(g=N\rho/(1+N\rho^2)\), and covariance \(S=aa^\top+qq^\top/(1+N\rho^2)\). The determinant satisfies \(\det(I+n_j S)\asymp1+n_jr^2\). On bounded standardized score events the standardized residual before covariance whitening equals \(-\sqrt{n_j}(x_j/\rho)(q-\rho v)\), plus a vector bounded uniformly in the counts and the signals. Use
\[
 H=\sum_j x_j^2 n_j D_j^{-1},\qquad z=(I+H)^{1/2}(q-\rho v).
\]
The whitened covariance lies between \(D_j\) and a fixed multiple of \(D_j\) before normalization, and \(1\le\rho\le2\). Thus the joint likelihood is bounded above by the product of determinant factors times \(C_L e^{-c\|z\|^2}\); it is bounded below by that product times \(c_L\) on a fixed \(z\)-ball. Adding \(I\) to \(H\) is legitimate because \(q-\rho v\) is bounded on the prior cube. The fixed ball is always inside this cube after inverse transformation since \(\rho v\) is uniformly interior. No expansion about a large or uniquely identified slope is needed.

The transverse eigenvalue of \(I+H\) is \(1+\sum_j x_j^2 n_j\), independent of \(r\). Its \(p-1\) Jacobian factors therefore cancel from relative radial masses. The remaining longitudinal eigenvalue is \(1+\sum_j x_j^2n_j/(1+n_j r^2)\). After removing factors common to all radii the observational weight is comparable to
\[
 r^{s-1}\prod_j(1+n_j r^2)^{-1/2}
       \left(1+\sum_j\frac{x_j^2 n_j}{1+n_jr^2}\right)^{-1/2}.
\]
On the indicated macroscopic shell its integral is comparable to \(b_N=\prod_j n_j^{-1/2}\), since all \(x_j\) are bounded. Set \(u=-\log r\), which runs from zero to infinity exactly because the prior radius is at most one. Each determinant divided by its shell scale is comparable to \(e^{\min(u,h_j)}\). The longitudinal standard deviation is comparable to \(e^{-Q(u)}\), because \(\sqrt{n_j/(1+n_jr^2)}\) is within fixed factors of \(e^{\min(u,h_j)}\) and \(k\) is fixed. Dividing the full radial integral by the shell mass proves (1), including at ties or when all signal terms lie below one. A bounded joint tilt of the original prior preserves all posterior nonnegative-integral comparisons.

For predictive use, the witness gives
\[
 \lambda_{\min}(I+H)\ge 1+\frac{b^2 n_0}{1+n_0 r^2},\qquad
 \|q-\rho v\|\le C(r+n_0^{-1/2})\|z\|.
\]
As in the fixed-signal argument (`anchors.md`), all matrix entries after observational conditioning have centered conditional means and standard deviations bounded by \(C_L(1+\|z\|)(r+n_0^{-1/2})\). For the additional update of an upper entry, its standardized lower innovation is \(O_L(1+\|z\|)\), since each signal term \(x_j^2 n_jD_j^{-1}\) is bounded by \(H\). In particular a high-precision weak column introduces no unbounded multiplier. For any integer \(J>\max(1,k-s)\), the unnormalized \(r^J\) integral divided by \(b_N\) is at most \(C\int_0^\infty e^{(k-s-J)u}du\), using \(Q\ge0\). The full centered matrix \(J\)-th moment is thus \(O_P(e^{-\ell}+n_0^{-J/2})\). Under \(\ell=O(\log n_0)\), choose a fixed sufficiently large \(J\) to absorb the second term. The same proof works whenever this moment condition holds directly. A macroscopic shell, an angular cap \(|a_1|/r>1/2\), and the interior \(z\)-ball give a missing lower row's conditional target Gaussian a positive variance bounded uniformly away from zero and bounded mean. Thus the observational posterior has a density component of order at least \(e^{-\ell}\) on any fixed compact target interval. Markov's inequality applied to the centered moment bounds the mass above by that order on intervals separated from the baseline.

Consequently a fixed feasible raw-target departure \(\Delta\ne0\) can use this \(\ell\) in the Gaussian cost \([2/\Delta^2][\ell+\sqrt{2\ell}\Phi^{-1}(1-\delta)+o(\sqrt\ell)]\). Keep the conditions of the [direct and adaptive departure theorem](../mean_budget/departures.md), including the specified posterior-mean predictor and a fixed success radius between zero and \(|\Delta|\). The same moment and density estimates supply the anchor assumptions for the [bounded non-Gaussian direct response theorem](outcomes.md).

## Four complete columns

Take \(p=s=2\), lower precisions \((N^\alpha,N,N,N)\), upper anchor signals \((1,N^{-\omega/2},0,0)\), with \(0<\alpha\le1,\ \omega\ge0\) fixed. Let \(H_0=(\log N)/2,\ B=\min(1,\alpha+\omega)H_0\). The exponent in (1) is \(u\) for \(0\le u\le B\), is \(B\) for \(B\le u\le H_0\), and is \(B-2(u-H_0)\) above \(H_0\). Thus the integral in (1) equals \(e^B(3/2+H_0-B)-1\), giving the log escape cost
\[
  \min(1,\alpha+\omega)\frac{\log N}{2}
     +\log\!\left(1+(1-\alpha-\omega)_+\frac{\log N}{2}\right)+O_P(1).
\]
The first anchor supplies the nonvanishing witness at \(n_0=N^\alpha\), so the predictive criterion holds. At \(\alpha+\omega\ge1\) there is no growing log-plateau correction. At \(\omega=0\) the higher-precision nonzero anchor agrees with the previous strongest-informative-column calculation. The change between these cases depends on both precision and signal strength, which is why deleting a column based only on whether its true upper mean is exactly zero can yield an incorrect budget.
