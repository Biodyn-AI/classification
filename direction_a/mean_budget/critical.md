> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# The posterior mean needs a different intervention budget

Consider the nonzero rank-one truth, Gaussian regression likelihood and factor prior in the [rank-one calculation](../nonzero_rank.md). Take \(p\ge2,\ k=p+1\), including the \(3\times5\) case. The target \(T\) is the raw entry in the first lower row of the first missing column; \(T_* = v_1\gamma_1\) can be nonzero. Write \(1\le M\le N,\ G=1+\log(N/M)\), \(\widehat T=E[T\mid D]\), and \(R_\mu=(\widehat T-T_*)^2\). All Gaussian errors have variance one. Each observational entry has \(N\) replicates. The random experimental sample contains \(M\) scalar responses.

## Sharp typical-data law

For a fixed schedule that measures the raw target directly, or a deterministic schedule of unit probes on the two missing entries with Gram matrix \(C_D\succeq\kappa M I\) for fixed \(\kappa>0\),
\[
                 R_\mu\ \asymp_P\ \frac{1}{M G^2}.
\]
For each \(0<\delta<1\) the two bounding constants are positive, uniform in \(M,N\), and the probability of the two bounds is at least \(1-\delta\) under repeated data at the declared truth. The constants may depend on the compact truth class, \(p,\kappa,\delta\). This is a squared-error statement conditional on the realized training data as evaluated over repeated samples. It is **not** an equivalent for the true-data expectation. The corresponding posterior-draw error is of order \(1/(MG)\).

At \(M\to\infty\), \(M/N\to0\), a fixed-confidence budget for these designs must make \(M[1+\log(N/M)]^2\) of order at least the reciprocal squared-risk tolerance. In particular, for tolerance \(N^{-\beta}\), \(0<\beta<1\) fixed, the count is of order \(N^\beta/(\log N)^2\) in these schedules. This inversion is an interior regime: \(M G^2\) need not be monotone near \(M=N\). The result gives no universal lower bound for adaptive posterior means. A lower bound for all estimators at this single truth is impossible because the constant estimator \(T_*\) has zero error there. For the larger class of observationally indistinguishable alternatives in the rank-one calculation, a fixed orthogonal probe cannot achieve uniform target recovery.

### Control of the centered conditional means

Let \(r=\|a\|\), \(c=|a_1|/r\), \(x=rc\), and let \(z\) denote the whitened nuisance slope in the rank-one calculation. On bounded observational scores the shape density, after removing common likelihood factors, is bounded above by
\[
       C_L A(r)e^{-b\|z\|^2},\qquad A(r)=r^{p-1}(1+Nr^2)^{-p/2},
\]
with a matching constant lower bound times \(A(r)\) on a fixed \(z\)-ball. Sphere angle and \(\rho\) are integrated against bounded prior measures. Conditional on this shape and the observations, the two missing row entries are independent Gaussians with common variance \(u\) satisfying \(x^2\le u\le x^2+1/N\). In every unit direction the initial conditional prediction mean error \(b_0\) obeys
\[
 |b_0|\le C_L(1+\|z\|)(x+N^{-1/2}).
\]
The term proportional to \(x\) permits a nonzero upper missing signal; dropping it would give an unjustified bound on the offset. After measuring a Gram eigendirection of weight \(m\), its conditional mean error is
\[
              (b_0+\sqrt m\,u\,s)/(1+mu)
\]
for centered unit Gaussian score \(s\). For bounded scores the experimental shape factor is bounded above by a constant times \(\prod_i(1+m_i x^2)^{-1/2}\) and below by a constant times that expression on the fixed \(z\)-ball. The joint shape normalizer is comparable to \(N^{-p/2}G\).

In a measured eigendirection with \(m\asymp M\), the contribution from the standardized score has size at most a constant times \(\sqrt M/(MG)\) since the integrated conditional variance in that direction is \(O(1/(MG))\). The \(N^{-1/2}\) part of the initial offset contributes \(O(1/\sqrt N)\); the shape moment of \(1+\|z\|\) is bounded by the upper envelope and lower normalizer. For the \(x\) part use \(A(r)\le N^{-p/2}/r\), retain this direction's determinant and its mean-update denominator, and bound the unnormalized integral by
\[
 C N^{-p/2}\int_0^1 \frac{c\,dr}{(1+m r^2c^2)^{3/2}}\le C N^{-p/2}/\sqrt m .
\]
The bound stays valid at \(c=0\). Dividing by the shape normalizer proves \(|\widehat T-T_*|\lesssim1/(\sqrt M G)\), since \(G\sqrt{M/N}\) is bounded. A spanning design measures both eigendirections with comparable weight, so this argument applies to both components of any target.

For a single orthogonal probe the target mean contains the unmeasured offset and does not gain the mean-update denominator. The same absolute bound then has \(\operatorname{asinh}(\sqrt M c)/\sqrt M\) in the last integral. Thus the general orthogonal upper bound is \(O_P(N^{-1}+\log(eM)^2/(MG^2))\) for squared error; no matching assertion follows by this calculation. If the target's upper truth is zero, its unsensed conditional mean is always \(O_P(1/\sqrt N)\) and its squared error is \(O_P(1/N)\). These observations show why a variance lower bound on an unmeasured raw target does not supply a lower bound on its posterior-mean error.

### A small-ball bound using the random experimental score

For direct acquisition changing the standardized score \(s\) changes \(\widehat T\) at derivative \(\sqrt M\,\operatorname{Var}(T\mid D)\). For a spanning design, the centered sufficient score \(\xi\) is standard bivariate Gaussian; the score-dependent likelihood term is \(\xi^\top C_D^{1/2}(w-w_*)\). Vary \(\xi\) in the unit direction \(e=C_D^{-1/2}t/\|C_D^{-1/2}t\|\). Then
\[
 \partial_e\widehat T=\frac{\operatorname{Var}(T\mid D)}{\|C_D^{-1/2}t\|}.
\]
Differentiating under the integral is justified by the finite Gaussian moments on bounded score intervals. This is the Gaussian conditional-mean derivative identity. [Dytso, Poor and Shamai, Theorem 1](https://arxiv.org/abs/2104.01883)

Uniformly for all scores in a bounded box, the posterior variance is at least the integrated within-shape variance, which is \(\gtrsim1/(M G)\): restrict \(1/(2\sqrt M)\le r\le1/\sqrt M,\ c\ge1/2\), and the fixed \(z\)-ball. The shell contributes constant times \(1/G\) to posterior probability and conditional target variance at least \(c'/M\). Thus the displayed derivatives are at least \(c_L/(\sqrt M G)\). Conditional on all other scores, the scalar score in the varied direction is independent standard Gaussian. On the bounded interval monotonicity and this derivative lower bound give an interval of length at most \(2\epsilon/c_L\) where \(|\widehat T-T_*|\le\epsilon/(\sqrt M G)\). Its probability is bounded by this length times the maximum standard Gaussian density. Choose the score box large and then \(\epsilon\) small for the desired confidence. This gives the matching lower order even if the point-mean error vanishes for particular deterministic draws of the scores.

## Averaging over the experimental score gives a larger error

For the **direct raw-target** design, fix \(0<\alpha<1\), \(M=\lfloor N^\alpha\rfloor\). For any fixed \(L\), uniformly conditional on observational data whose standardized centered scores have norm at most \(L\),
\[
 \mathbb E_{*,{\rm experimental}}\!\left[R_\mu\mid D_0\right]\asymp_{L,\alpha}\frac{1}{MG}.
\]
Consequently the unconditional true-data expectation is at least \(c_\alpha/(MG)\), a factor \(G\) above the typical squared error. A separate [growing-score proof and sharp constants](full_average.md) gives the unconditional equivalent \(2/(MG)\) in the \(3\times5\) model. The fixed-box argument by itself cannot be integrated without controlling rare observational scores.

### Proof of the conditional expectation

Let \(Y=\sqrt M(T-T_*)\), \(s\) the standard Gaussian experimental score, and \(\nu\) the observational posterior law of \(Y\) multiplied by its unnormalized shape mass and by \(N^{p/2}\) after removing the common likelihood factors from above. Its total mass is comparable to \(\log(eN)\asymp_\alpha G\). Denote \(J_j(s)=\int y^j e^{-(s-y)^2/2}\nu(dy)\). The squared point error in \(Y\)-units is \((J_1/J_0)^2\). Let \(s_0>1\) be the large solution of \(G s_0 e^{-s_0^2/2}=1\). Then \(s_0\sim\sqrt{2\log G}\).

We give the integral bounds used around this transition. At a fixed shape put \(x'=\sqrt M\,r c\) and \(h=\sqrt{M/N}\). The conditional prior for \(Y\) is normal with mean \(b\) and variance \(\sigma^2\) satisfying
\[
 |b|\le C_L(1+\|z\|)(x'+h),\qquad (x')^2\le\sigma^2\le (x')^2+h^2.
\]
After integrating \(Y\), its contribution to \(J_0\) is \(K=(1+\sigma^2)^{-1/2}\exp[-(s-b)^2/(2(1+\sigma^2))]\), and its signed contribution to \(J_1\) is \(K(b+\sigma^2s)/(1+\sigma^2)\). The \(z\)-envelope from the observations gives, also with a fixed polynomial in \(\|z\|\) inserted,
\[
 \int K e^{-b_1\|z\|^2} P(\|z\|)\,dz
 \le \frac{C_{L,P}}{1+x'}\exp\!\left(-c_Ls^2/(1+(x')^2)\right).
\]
For this bound split at \(1+\|z\|=|s|/[2C_L(x'+h)]\): below it \(|s-b|\ge |s|/2\); above it the Gaussian \(z\)-tail suffices, absorbing the polynomial. Constants cover small \(|s|/\sqrt{1+(x')^2}\). In radial integrals \(N^{p/2}A(r)\,dr\le dr/r=dx'/x'\) at fixed \(c>0\). For terms proportional to \(h\) or \(h^2\) one can instead use total radial mass \(O(G)\); \(hG\to0\).

1. For \(|s|\le s_0\), \(J_0(s)\gtrsim G e^{-s^2/2}\). Restrict \(r\le1/[\sqrt M(1+s_0)]\) and \(z\) to its core. This retains radial mass comparable to \(G\) after scaling and gives \(|b|(1+|s|)=O_L(1)\), \(\sigma^2=O(1)\). For the same scores \(|J_1(s)|\lesssim1\). In the conditional-mean formula above, integrate the \(x'+h\) term divided by \(1+(x')^2\): the piece with \(h\) is \(O(hG)\), and the \(x'\) integral is bounded using \(dx'/x'\) at zero and the determinant at infinity. For the score term the \(h^2\) part is \(O(s_0h^2G)\). On \(x'\le1\) the \(x'^2\) part has bound \(C|s|e^{-c s^2}\int_0^1 x'\,dx'\). On \(x'\ge1\) its bound is \(C |s|\int_1^\infty e^{-cs^2/(x')^2}\,dx'/(x')^2=O(1)\). This proves the low-score first-moment bound without assuming a symmetric prior.

2. For \(s\in[s_0,s_0+1/s_0]\), \(J_0(s)\lesssim1/s_0\). On \(x'\le1/s_0\), \(s|b|\le C_L(1+\|z\|)\) and \(s^2\sigma^2=O(1)\). There \(K\le e^{-s^2/2+C_L(1+\|z\|)}\), giving \(O(G e^{-s^2/2})\). On \(1/s_0<x'\le1\) the Gaussian-envelope bound gives \(O(e^{-cs^2}\log s_0)\). Above \(x'=1\) integrate \(e^{-cs^2/(x')^2}\,dx'/(x')^2\) to obtain \(O(1/s_0)\).

3. For any \(s\) with \(s_0\le|s|\le\sqrt M/4\), \(\nu([s-1,s+1])\gtrsim1/|s|\). Restrict \(r\in[|s|/\sqrt M,2|s|/\sqrt M],\ c\ge1/2,\ \|z\|\le c_0\), whose unnormalized observational mass in \(\nu\)-units is bounded below. On it the normal density of \(Y\) is at least \(c_L/|s|\) over the specified interval: its standard deviation is comparable to \(|s|\), and its mean is \(O_L(|s|)\). It follows that \(J_0(s)\gtrsim1/|s|\). On the positive transition interval the positive numerator from this same set is at least a fixed constant, while its negative contribution in absolute value is at most \(C G e^{-s^2/2}/(e s)\), since \(\sup_{y<0}|y|e^{sy}=1/(e s)\). Hence \(J_1(s)/J_0(s)\gtrsim s_0\) throughout that interval by step 2.

The Gaussian probability of the transition interval is comparable to \(e^{-s_0^2/2}/s_0=1/(G s_0^2)\), giving \(c/G\) as a lower bound on the expected squared mean in \(Y\)-units. For the upper bound, step 1 gives \(C G^{-2}\int_0^{s_0}e^{s^2/2}ds=O(1/G)\), using the Gaussian endpoint estimate \(O(e^{s_0^2/2}/s_0)\). For \(s_0\le|s|\le\sqrt M/4\) the posterior second moment is \(O(s^2)\): on \(|y|\le4|s|\) this is immediate; outside, the unnormalized second moment is at most \(C G s^2 e^{-9s^2/2}\), by applying the Gaussian kernel bound and the total prior mass. Divide by step 3's denominator lower bound. Its integrated Gaussian tail is \(O(s_0 e^{-s_0^2/2})=O(1/G)\). Finally \(|s|>\sqrt M/4\) has exponentially small probability; for all shapes the pre-experimental raw target mean is bounded on the observational score event and the posterior mean in \(Y\)-units is a convex combination of this scaled centered mean and \(s\), so its square is \(O_L(M+s^2)\). Division by \(M\) proves the conditional claim.

## Why the fixed-schedule lower bound fails for adaptive posterior means

There is also a counterexample using this exact prior and predictor at the nonzero \(3\times5\) truth with \(T_*=1/5\). Prespecify the number \(1/5\) as a reference. Acquire direct observations up to budget \(M\). From count \(m_0=\lfloor M/2\rfloor\) onward, stop at the first upward crossing of the reference by the posterior mean (a below-reference value on the preceding step and an above-or-equal value on the current one). Pad unused probes with unit-cost zero matrices. This policy uses only the observed data. It has no uniform accuracy guarantee on alternatives; its special behavior at the selected truth is the point.

Fix \(M=\lfloor N^\alpha\rfloor,\ 0<\alpha<1\), and a bounded observational-score event of positive probability. On this event the direct fixed-score limit (`limit.md`) at scores \(-1\) and \(+1\) has strictly negative and positive signs respectively, at both counts \(m_0,M\) for all sufficiently large \(N\). The limit is uniform on the bounded observational set, and multiplying either count by a fixed factor preserves its interior polynomial regime. Monotonicity extends the signs to scores below \(-1\) or above \(+1\). The pair of centered standardized Gaussian scores at \(m_0,M\) has correlation tending to \(1/\sqrt2\). It thus has probability bounded below to start below \(-1\) and end above \(+1\). By a maximal inequality on the Gaussian partial sums, a fixed sufficiently large \(L'\) restricts the full window to standardized scores in \([-L',L']\) while retaining positive probability. Also, the largest absolute centered individual response is at most \(\sqrt{4\log M}\) with probability tending to one.

Couple the stopping policy to this full direct sequence until stopping. On the stated event a crossing occurs. Along the fractional likelihood update by a new response with centered noise \(\xi\), the derivative of the posterior mean with respect to the fraction included is
\[
 \xi\,\operatorname{Var}(T\mid D_\tau)
 -\tfrac12\operatorname{Cov}\big(T-T_*,(T-T_*)^2\mid D_\tau\big),\qquad 0\le\tau\le1 .
\]
Throughout this update, the effective count is between \(m_0\) and \(M\), and the standardized sufficient score stays bounded (adjust the score box by a fixed amount). The integrated draw bound gives \(\operatorname{Var}(T\mid D_\tau)=O(1/(M G))\). Also \(E[|T-T_*|^3\mid D_\tau]=O(M^{-3/2})\): conditional on shape the updated standard deviation is at most \(m^{-1/2}\), its absolute centered mean is at most \(C(1+\|z\|)/\sqrt m\) by the measured-direction formula, and the bounded-score shape posterior has a bounded third \(z\)-moment. These bounds hold at fractional counts by the same likelihood formulas. Hence the absolute size of the crossing step is
\[
 O\!\left(\frac{\sqrt{\log M}}{MG}+M^{-3/2}\right)
 =o\!\left(\frac1{\sqrt M G}\right).
\]
The final posterior mean lies this close to \(1/5\) on an event of probability bounded below independently of \(N\). Choosing a failure probability smaller than that event rules out the fixed-design \(\Omega_P(1/(M G^2))\) squared-error bound for all adaptive policies. This example does not contradict the high-confidence posterior-*draw* lower bound for the same adaptive class.
