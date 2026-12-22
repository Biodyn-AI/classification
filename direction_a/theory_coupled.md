# Target-specific acquisition in a rank-two trace regression

## Result and scope

Consider a rank-two matrix factorization at the zero matrix truth. Six observed entries constrain a singular family of explanations. There are two missing entries. The squared error of a draw from the actual Gaussian posterior at one missing entry depends on which linear combination of those entries is measured. With observation count \(N\) per observed entry and experimental count \(1\le M\le N\), measuring the target gives risk of order \((NM)^{-1/2}\). Measuring only the other missing entry costs a factor of \(1+\log M\) in risk. Repeating a measured entry leaves risk of order \(N^{-1/2}\). A matching lower bound applies to every adaptive policy choosing unit-norm matrix measurements. These are high-probability statements over the randomly sampled training and experimental responses.

The loss measures a posterior draw's excess squared error at a specified entry. The squared error of the posterior mean has a different bound. Both conclusions are pointwise at the zero truth. The prior localizes the first row factor away from zero. The calculation below does not establish priority, applicability to a biological dataset, or a minimax result across unknown truths.

## Statistical experiment

Let \(W=UV^\top\), with \(U\in\mathbb R^{2\times2}\) and \(V\in\mathbb R^{4\times2}\). Write the rows of \(U\) as

\[
U_1=\rho e_\theta,\qquad U_2=q e_\theta+a e_\theta^\perp,
\qquad e_\theta=(\cos\theta,\sin\theta).
\]

Independently draw \(\theta\) uniformly on a circle, \(\rho\) uniformly on \([1,2]\), and \(q,a\) uniformly on \([-1,1]\). Give the rows of \(V\) independent standard bivariate Gaussian priors. The row-factor prior has a density proportional to \(1/\rho\) on a full-dimensional compact subset of the four-dimensional factor space. In the rotated basis, \(V_j=b_j e_\theta+c_j e_\theta^\perp\) for independent standard Gaussian coordinates, hence

\[
             W_{1j}=\rho b_j,\qquad W_{2j}=q b_j+a c_j.
\]

The model generically has matrix rank two. For \(a=0\) its rows are proportional. The two terms in the second row can cancel and the row coefficients are shared across all four columns. Conditioning the first row changes the residual variance for every subsequent measurement in the second row.

Each response to a matrix \(A\) is independently \(Y=\langle A,W_*\rangle_F+\xi\) with fresh \(\xi\sim\mathcal N(0,1)\), conditional on previously acquired data and the chosen measurement. Set \(W_*=0\). The observational sample contains \(N\) responses per entry at all four upper-row entries and the first two lower-row entries (\(6N\) responses in total). Denote this data by \(D_0\). Let \(w=(W_{23},W_{24})^\top\), \(t=(1,0)^\top\), and take \(T=t^\top w\) as the target. An experiment can measure a unit projection \(h^\top w\); the adaptive lower bound permits any matrix \(A\) of Frobenius norm at most one. Responses use the same likelihood for inference and data generation.

For all acquired data \(D\), define \(R(D)=\mathbb E[T^2\mid D]\) and \(R_{\rm mean}(D)=(\mathbb E[T\mid D])^2\). These are excess prediction errors above the unit irreducible noise when predicting a new response using a parameter draw and the posterior mean, respectively. The observer's posterior and the repeated-sampling probability \(P_0\) at the zero truth play distinct roles below.

## Statements

For deterministic repeated unit direction \(h\), put \(d=1-(h^\top t)^2\). For each \(0<\delta<1\) there are \(0<c_\delta<C_\delta<\infty\), independent of \(N,M,h\), such that with \(P_0\)-probability at least \(1-\delta\),

\[
c_\delta\frac{1+d\log(eM)}{\sqrt{NM}}
\ \le R(D)\le\ C_\delta\frac{1+d\log(eM)}{\sqrt{NM}},
\qquad 1\le M\le N. \tag{1}
\]

The probability bound holds for each prescribed design, including directions depending deterministically on \(N,M\). For the same designs \(R_{\rm mean}(D)\le C_\delta/N\) with the same probability after increasing the constant. With no experiment, or with \(M\le N\) repeats of a lower-row anchor, \(R(D)\) is between \(c_\delta/\sqrt N\) and \(C_\delta/\sqrt N\).

For every sequential policy choosing \(A_j\) from earlier observations, experimental outcomes, and independent randomization, with \(\|A_j\|_F\le1\),

\[
        P_0\left(R(D)\ge c_\delta/\sqrt{NM}\right)\ge1-\delta,
        \qquad 1\le M\le N. \tag{2}
\]

Constants are uniform in the policy; the probability statement is for each policy separately. By (1) direct target acquisition attains this order. At a fixed confidence level greater than one half the acquisition count for achieving draw risk \(r\) is consequently of order \(1/(Nr^2)\) in the interior \(N^{-1}\ll r\ll N^{-1/2}\). Equivalently, for \(r=N^{-\beta}\), \(1/2<\beta<1\), the optimal count exponent is \(2\beta-1\). The endpoint constants and budgets beyond \(N\) are outside this inversion. The policy guarantee assumes access to a direct unit measurement of the target; use on unseen targets requires a different design set.

**Exact identifiability.** On the observational zero fibre, \(b_j=0\) for all \(j\) and \(a c_1=a c_2=0\). For any fixed set of exact noiseless experimental projections of \(w\), \(T\) is constant on the joint zero fibre precisely when \(t\) belongs to their linear span. Sufficiency follows by linearity. For necessity take \(a\ne0\), \(c_1=c_2=0\), and choose \((a c_3,a c_4)\) in the kernel of all experimental projections with nonzero inner product with \(t\). This example separates global identification from pointwise posterior contraction caused by relative prior mass near a singular fibre.

**Matching local Fisher information.** At a representative fit with \(U_2=0\) and all \(V_j=0\), the derivative of every lower-row entry with respect to every factor coordinate vanishes. Any unit projection \(h^\top w\) has the same zero Fisher matrix there. The target and its orthogonal missing-entry competitor are equally normalized and each adds a previously unmeasured observable. Equation (1) distinguishes them by a logarithmic factor. The polynomial gap against an anchor repeat involves an already observed comparator. This calculation is specific to that representative fit; other points of the zero fibre can have different Fisher matrices.

## Proof using the random likelihood

Let \(x_j\) be the empirical mean of the \(N\) upper-row responses in column \(j\). Conditional on \((\rho,q,a)\) and these responses, the four lower entries are independent Gaussian variables with means and common variance

\[
 \mu_j=\frac{qN\rho}{1+N\rho^2}x_j,\qquad
 u=a^2+\frac{q^2}{1+N\rho^2}.
 \tag{3}
\]

These formulas integrate the Gaussian column factors exactly. At the true zero, each observational mean times \(\sqrt N\) is standard normal. For a fixed repeated direction, the experimental mean times \(\sqrt M\), denoted \(z\), is an independent standard normal. Work on the event that all seven standardized means have magnitude at most \(L_\delta\), chosen by the Gaussian tail bound. All ensuing comparison constants may depend on this bound. Write \(f\asymp g\) for bounds above and below by positive constants uniform in \(N,M,h\) on this event.

The four upper-row likelihoods integrated against the column prior, relative to the zero-truth likelihood, jointly contribute a factor comparable to \(N^{-2}\) across all \(\rho\). In fact each determinant factor is \((1+N\rho^2)^{-1/2}\) and its exponential factor lies in \([1,\exp(L_\delta^2/2)]\). For a measurement with \(k\) repeats and prior \(\mathcal N(v,u)\) for the response mean, the corresponding exact factor is

\[
 (1+ku)^{-1/2}
 \exp\!\left[\frac{z_k^2}{2}-\frac{(z_k-\sqrt k\,v)^2}{2(1+ku)}\right],
 \qquad z_k=\sqrt{k}\,\overline Y.
 \tag{4}
\]

Apply (4) to the two lower-row anchors and to the experimental projection. The projection mean is \(h^\top(\mu_3,\mu_4)\) and its variance is \(u\). Since \(|\mu_j|\le L_\delta/\sqrt N\) and \(M\le N\), all three exponential factors are bounded above and below. Up to a common \(N^{-2}\), the density over \((\rho,q,a)\) before normalization is comparable to

\[
        B(a,q,\rho)=\frac{1}{1+Nu}\frac{1}{\sqrt{1+Mu}}. \tag{5}
\]

Here \(a^2\le u\le a^2+1/N\), so replacing \(u\) by \(a^2\) in these two denominators changes the weight by at most fixed factors. Integrating (5) gives a normalizing integral comparable to \(N^{-1/2}\), by integrating over \(|a|\le1/\sqrt N\) for the lower bound and bounding the integrand by \((1+Na^2)^{-1}\) for the upper bound.

Resolve the missing entries in the orthogonal directions \(h,h^\perp\). Their conditional posterior variances are \(u/(1+Mu)\) and \(u\). Their conditional means are

\[
      \frac{\mu_{h}+\sqrt M\,u z}{1+Mu},\qquad \mu_{h^\perp}.
\]

From (3), \(|\mu_j|\le L_\delta\sqrt u\). Each conditional posterior mean is bounded by a constant times its own posterior standard deviation. Independence of the two directions and Cauchy–Schwarz therefore sandwich the conditional target second moment between its variance and a constant multiple of its variance,

\[
               (1-d)\frac{u}{1+Mu}+d u. \tag{6}
\]

The unnormalized integrals of the two terms without direction coefficients, using (5), have orders

\[
 I_\parallel\asymp\frac{1}{N\sqrt M},\qquad
 I_\perp\asymp\frac{\log(eM)}{N\sqrt M}. \tag{7}
\]

For the upper bounds use \(u/(1+Nu)\le1/N\) and \(u\ge a^2\). This leaves one-dimensional integrals over \(0\le a\le1\) of \((1+Ma^2)^{-3/2}\) and \((1+Ma^2)^{-1/2}\), respectively. They equal \(1/\sqrt{1+M}\) and \(\operatorname{asinh}(\sqrt M)/\sqrt M\). For the parallel lower bound integrate over \(1/(2\sqrt M)\le a\le1/\sqrt M\). Throughout, \(u/(1+Nu)\ge1/(5N)\) and \(Mu\le2\). This interval gives the same base order for the perpendicular lower bound. On \(1/\sqrt M\le a\le1\), \(u/(1+Nu)\ge1/(2N)\) and \(1+Mu\le3Ma^2\), giving the additional \(\log M\) factor. Integrating over the other compact coordinates preserves the bounds. Dividing by the normalizer proves (1). Without experimental measurements remove the last factor in (5) and use the variance \(u\), giving unnormalized numerator of order \(1/N\). Repeating an anchor changes its count from \(N\) to at most \(2N\), leaving the same bounds; use its pooled standardized empirical mean in (4).

For the posterior mean, both terms involving \(\mu\) are \(O(1/\sqrt N)\). The experimental-score contribution has magnitude bounded by \((|z|/\sqrt M)\,\mathbb E[Mu/(1+Mu)\mid D]\). This expectation is at most \(C\sqrt{M/N}\). To see it, use (5), discard its second factor in the upper bound, and split the \(a\)-integral at \(1/\sqrt M\). On the inner interval use \(Mu/(1+Nu)\le M/N\), and on the outer interval integrate \((Na^2)^{-1}\). The sum is \(O(\sqrt M/N)\) before division by the normalizer. Thus the squared posterior mean is \(O(1/N)\) on the stated event. In particular (2) concerns the draw loss. The identically zero predictor has zero excess squared error at this truth.

## A pool with no direct measurement of the target

For any deterministic sequence of unit probes on the two missing entries, define the experimental Gram matrix \(G=\sum_{j=1}^M h_jh_j^\top\). Let its eigenvalues be \(\lambda_1\ge\lambda_2\ge0\), and let \(d\) be the squared target component in the second eigendirection. Set \(K=1+\lambda_1\) and \(J=1+\lambda_2\). Then the empirical posterior obeys
\[
 R(D)\asymp_P \frac{1+d\log(K/J)}{\sqrt{NK}},
 \qquad 1\le M\le N. \tag{9}
\]
Here \(\lambda_1+\lambda_2=M\). The comparison constants are independent of the directions and eigenvalues. The orientation when the eigenvalues coincide does not affect the formula.

To prove (9), rotate into the measurement Gram eigenbasis. Each nonzero eigenvalue yields an independent unit Gaussian score at the null, by projecting the response vector onto the corresponding left singular vector of the design. Its weight has form (4) with \(k=\lambda_i\), including for noninteger eigenvalues. A zero eigenvalue contributes a factor one. The bounded-score comparison and mean bound thus apply coordinate by coordinate, with weight
\[
 (1+Nu)^{-1}(1+\lambda_1u)^{-1/2}(1+\lambda_2u)^{-1/2}
\]
and conditional variances \(u/(1+\lambda_i u)\). The normalizer remains of order \(N^{-1/2}\). Both unnormalized variance integrals receive at least order \(1/(N\sqrt K)\) from \(1/(2\sqrt K)\le a\le1/\sqrt K\), where \(Nu\) is bounded below since \(K\le1+N\). For the major direction this is also an upper bound, by comparison with \(N^{-1}\int_0^1(1+\lambda_1 a^2)^{-3/2}da\). For the minor direction the upper integrand is
\[
 N^{-1}(1+\lambda_1 a^2)^{-1/2}(1+\lambda_2 a^2)^{-3/2}.
\]
The pieces below \(1/\sqrt K\) and above \(1/\sqrt J\) each contribute at most \(C/(N\sqrt K)\). For the latter use \(1+\lambda_i a^2\ge(1+\lambda_i)a^2\) for \(0<a\le1\) and integrate \(a^{-4}/(\sqrt K J^{3/2})\). On the middle interval the actual minor-direction integrand is comparable to \(1/(N\sqrt K\,a)\): \(Nu\) is bounded below, \(u\le a^2+1/N\le 3a^2\), the first experimental factor is comparable to \(1/(\sqrt K\,a)\), and the second is bounded below. This adds \(\log(K/J)/(2N\sqrt K)\), which proves (9). For two fixed eigen-directions the conditional mean argument from (6) bounds the squared conditional mean contribution by a constant times the variance.

**Acquisition rule.** If an available finite pool spans the two missing coordinates, choose a pair of unit directions maximizing the absolute determinant and split the budget as evenly as possible. For \(M\ge2\), the smaller count is at least \(M/3\). If the maximum absolute determinant is \(\eta>0\), the smaller eigenvalue of \(hh^\top+gg^\top\) is \(1-|h^\top g|\ge\eta^2/2\). Thus \(\lambda_2\ge M\eta^2/6\). Equation (9) gives a bound \(C_\delta[1+\log(6/\eta^2)]/\sqrt{NM}\) for every unit target, which matches (2) up to a constant for a fixed spanning pool. The target itself may be absent from the pool. For a pool with both target and orthogonal probes, direct acquisition also attains the optimal order. The split rule uses familiar conditioning of the design Gram matrix; the extra prediction here is the explicit logarithmic dependence on its spectrum and on target alignment in the singular model.

For a weak-axis target, (9) also gives a necessary allocation condition within deterministic unit-probe schedules. Keeping the risk within a fixed factor of \(1/\sqrt{NM}\) requires \((1+\lambda_2)/(1+\lambda_1)\) bounded below. In particular, spending \(M/\log M\) measurements on an orthogonal weak axis and the rest on the major axis incurs a \(\log\log M\) loss for the weak target. Spending \(M^\gamma\) there for fixed \(0<\gamma<1\) incurs a loss of order \((1-\gamma)\log M\). The count on each direction can diverge while this efficiency gap grows.

## Adaptive lower bound

Let \(\Pi_0\) be the actual posterior after \(D_0\). On the event that the six standardized means have magnitude at most \(L\), there are constants \(C_L,c_L>0\) with

\[
\Pi_0\{\|W\|_F\le C_L/\sqrt M,\ |T|\ge 1/(8\sqrt M)\}
       \ \ge\ c_L\sqrt{M/N}. \tag{8}
\]

Indeed the unnormalized observational density over the row factors is comparable to \(N^{-2}(1+Nu)^{-1}\). The shell \(1/(2\sqrt M)\le a\le1/\sqrt M\) therefore has posterior mass at least a constant times \(\sqrt{M/N}\). On this shell \(1/(4M)\le u\le2/M\). The marginal conditional law of \(T\) from (3) has probability bounded below of \(|T|\ge1/(8\sqrt M)\), by its bounded Gaussian density. Every matrix entry has conditional posterior standard deviation at most \(\sqrt{2/M}\) and absolute mean at most \(C'_L/\sqrt M\). For an upper-row entry paired with a lower anchor, start with its posterior given the upper observations, which has standard deviation at most \(1/\sqrt N\). Its additional Gaussian update shifts its mean by at most this standard deviation times \(|\overline Y-\mu_j|/\sqrt{u+1/N}\le 2L\). Each measured lower anchor has posterior standard deviation at most \(1/\sqrt N\) and its mean is a convex combination of \(\mu_j\) and \(\overline Y\). All other entries follow directly from (3) and the upper-row Gaussian update. A Gaussian tail bound and a union bound over the eight entries give (8) by increasing \(C_L\). Correlation among entries is permitted.

Under the null, with \(M\) experimental observations define \(S_M=\sum_{j=1}^M A_jY_j\). Predictability and independent fresh Gaussian noise give \(\mathbb E_0[\|S_M\|_F^2\mid D_0]\le M\). The likelihood ratio of the acquired sequence at a fixed \(W\) versus the null is

\[
 L_M(W)=\exp\left(\langle S_M,W\rangle_F-
                 \tfrac12\sum_{j=1}^M\langle A_j,W\rangle_F^2\right).
\]

Each increment has conditional expectation one at the null. Since \(\Pi_0\) is fixed conditional on \(D_0\), the denominator \(H_M=\int L_M(W)\,\Pi_0(dW)\) satisfies \(\mathbb E_0[H_M\mid D_0]=1\) as well. Markov's inequality gives, jointly with high probability, \(\|S_M\|_F\le C_\delta\sqrt M\) and \(H_M\le C_\delta\), uniformly over policies. On the set in (8) the linear and quadratic terms in the log likelihood ratio are bounded below by \(-C_{\delta,L}\). Integrating \(T^2 L_M(W)\) over that set and dividing by \(H_M\) yields (2). A budget of at most \(M\) can be padded with zero matrices.

## Off-null counterpart

Take \(W_*\) zero except for \(W_{23}=b\ne0\), which is in the model support. With the orthogonal probe \(h=(0,1)\), the entire data law is identical to the null data law. Equation (1) and Jensen's inequality imply \(\mathbb E[T^2\mid D]\to0\) and \(\mathbb E[T\mid D]\to0\) in probability as \(N\to\infty\), \(1\le M\le N\). The posterior-draw and posterior-mean excess errors relative to the actual target \(b\) therefore both tend to \(b^2\). For any point estimator restricted to these measurements, the worst-case mean squared error over the two truths \(0,b\) is at least \(b^2/4\), by averaging the two pointwise squared errors under their common data law. The SGD experiment uses this pair with \(b=1\).

Across a full interval of possible target values there is a different budget law. Take two such matrices with targets separated by \(d/\sqrt M\) within that interval. The observational laws coincide. The chain rule gives joint KL at most \(d^2/2\) under any adaptive unit-norm matrix probe sequence. Pinsker's inequality and testing then bound the worst-case probability of squared error at least \(d^2/(4M)\) away from zero for \(d\) a small fixed constant. With direct target access the sample mean achieves expected squared error \(1/M\) uniformly. With two fixed spanning proxies the least-squares target estimate has variance \(t^\top G^{-1}t=O(1/M)\). These are elementary Gaussian location bounds on prediction over alternative truths. Their comparison with (1) explains why the faster null posterior-draw acquisition law is a pointwise result.

## Held-out predictions and remaining questions

For \(M=\lfloor N^\alpha\rfloor\), \(0<\alpha<1\), both direct and orthogonal single-direction experiments have base draw-risk exponent \((1+\alpha)/2\). The orthogonal risk carries an extra \(\log M\). For a varying angle, (1) predicts a crossover at \(\sin^2(\angle(h,t))\log M\) of order one. Orthogonal-to-direct risk ratios should therefore be assessed against a log curve, including finite-range checks. A power-law-only comparison can misread the logarithm as a different exponent.

The theorem says nothing about superiority over a score that uses the full posterior. Pointwise contraction without identification depends on the zero truth and this prior. Sharp pool-dependent adaptive constants, posterior rates for nonzero targets with spanning designs in this row-factor prior, and general training dynamics require separate evidence.
