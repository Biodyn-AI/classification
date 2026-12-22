> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Equal-KL sensors with different optimal adaptive budgets

Two binary sensors can collect exactly the same expected evidence per observation at a specified departure while having very different probabilities of changing the posterior mean by a deadline. In the example below every schedule chosen before the experiments has limiting central success probability 0.500. One outcome-dependent sensor choice raises it to 0.623. Reconsidering the choice before every observation raises the optimum to 0.848. All three limits concern the posterior mean after updating a continuous prior.

## Model and result

Use the compact scalar parameter interval \(I\), the observational posterior \(\nu_N\), the distinct interior values \(\theta_0,\theta_1\), and the bounded continuous estimand \(g\) of the [direct-experiment theorem](outcomes.md). Under the actual observational law, assume its moment and density bounds:
\[
\int|\theta-\theta_0|^j\,d\nu_N\le e^{-\ell+e_N},\qquad
\nu_N|_J\ge e^{-\ell-e_N}\,d\theta|_J,
\qquad e_N=o_P(\sqrt\ell),\quad \ell=\ell_N\to\infty .
\tag{1}
\]
Here \(j>0\), \(J\) is a fixed neighborhood of \(\theta_1\), and the inequalities hold with probability tending to one. Put \(g_i=g(\theta_i)\) and \(\Delta=g_1-g_0\ne0\).

A finite menu of unit-cost sensors has densities
\[
p^a_\theta(y)=h_a(y)\exp\{(b_a+c_a\theta)T_a(y)-A_a(b_a+c_a\theta)\}.
\]
Their natural parameter intervals lie inside their open domains. Assume \(0<c\le c_a^2 A_a''(b_a+c_a\theta)\le C\) on \(I\). Conditional on the observational data and experimental past, the chosen sensor produces a fresh observation from its declared law at the common truth \(\theta_1\). Sensor choices may depend on the observational data, earlier experimental responses, and independent randomization. The likelihood conditions on the chosen predictable design. For all sensors suppose exactly
\[
E_1 Y_a=D>0,\qquad Y_a=\log(p^a_{\theta_1}/p^a_{\theta_0}),\quad V_a=\operatorname{var}_1(Y_a).
\]
Write \(\sigma_L^2=\min_a V_a>0,\ \sigma_H^2=\max_a V_a\), and \(p=\sigma_H/(\sigma_H+\sigma_L)\). A finite menu and open natural domains give uniformly bounded third absolute moments. Both the hypotheses and their sensor laws are available to the design. This is a pointwise experimental design comparison at a specified departure.

Let \(x_m=(mD-\ell)/\sqrt m\to x\in\mathbb R\), and let \(\widehat g_\tau\) be the actual posterior mean using \(\tau\le m\) experiments. For each \(0<h<|\Delta|\),
\[
\begin{split}
\sup_{\pi,\,\tau\le m}P_1(|\widehat g_\tau-g_1|\le h)&\ \longrightarrow F(x),\\
\inf_{\pi,\,\tau\le m}E_1(\widehat g_\tau-g_1)^2&\ \longrightarrow \Delta^2[1-F(x)],\\
F(x)&=\begin{cases}
2p\,\Phi(x/\sigma_H),&x\le0,\\
1-2(1-p)\Phi(-x/\sigma_L),&x\ge0 .
\end{cases}
\end{split}
\tag{2}
\]
Both limits include the observational-data expectation. A policy using all \(m\) observations achieves both: let \(S_i=\sum_{j\le i}Y_{a_j}\). Before the next observation choose a highest-variance sensor if \(x_m+(S_i-iD)/\sqrt m<0\) and a lowest-variance one if the quantity is positive. Either choice at zero suffices. The boundary compares accrued evidence with its projected position **at the deadline**.

The minimum available count for success probability \(1-\delta\), \(0<\delta<1\), has expansion
\[
m_\delta=\frac{\ell}{D}+\sqrt{\frac{\ell}{D^3}}\,F^{-1}(1-\delta)+o(\sqrt\ell).
\tag{3}
\]
Use \(\delta=R/\Delta^2\) for minimum expected squared loss at most \(0<R<\Delta^2\). Strict monotonicity of \(F\) and perturbing the proposed count by \(\pm\epsilon\sqrt\ell\) prove the inversion, since an available-budget policy can always stop early. The optimal adaptive and optimal static counts have the same leading term.

For a deterministic full schedule, the standard deviation of \(S_m\) is \((\sum_i V_{a_i})^{1/2}\), and a triangular-array CLT applies uniformly because the individual third moments are bounded and the variances are bounded away from zero. Conditioning gives the same bound for schedules chosen using only observational data and independent randomization. Their optimal limiting success is \(\max\{\Phi(x/\sigma_L),\Phi(x/\sigma_H)\}\), attained by one static sensor. At \(x=0\) *every* such full schedule has success \(1/2\). Early stopping cannot improve their upper envelope by the prefix bound below.

## Why the continuous posterior switches under feedback

Choose deterministic \(w\to\infty\) with \(e_N=o_P(w)\), \(\log m=o(w)\), \(w=o(\sqrt m)\). This is possible by (1) in the central window \(m\asymp\ell\). Write \(C_N=\{|\theta-\theta_0|\le\ell^{-2}\}\). Its prior complement has mass at most \(e^{-\ell+e_N}\ell^{2j}\). Uniformly over prefixes, log likelihoods within \(C_N\) differ from the likelihood at \(\theta_0\) by \(o_P(1)\). Indeed the first derivative is bounded by a menu constant times \(m+\sum_{i\le m}|T_{a_i}(Y_i^{\rm obs})|=O_P(m)\). Here \(Y_i^{\rm obs}\) denotes the response itself. All stochastic error bounds in this section are uniform in the predictable designs: the bounds use only (1) and fixed menu constants.

On the low side, the prior integral of the likelihood ratio to truth over \(C_N^c\) is a nonnegative martingale conditionally on the anchor data. Its maximum up to \(m\) is at most \(e^w\nu_N(C_N^c)\) except on an event of probability at most \(e^{-w}\). The denominator contributed by the core is \((1-o_P(1))e^{-S_i}\) at every prefix \(i\). Consequently, whenever \(S_i\le\ell-3w\), the posterior concentrates on \(C_N\), simultaneously over all such prefixes.

On the high side at the terminal count, the score at \(\theta_1\) is a centered martingale sum with variance bounded by \(Cm\). The uniform curvature bounds give log likelihood ratio to truth \(\ge-O_P(1)\) within \(|\theta-\theta_1|\le m^{-1/2}\), and \(\le-c_\epsilon m\) outside any fixed \(\epsilon\)-neighborhood of \(\theta_1\) with probability tending to one. By (1) the denominator is at least \(e^{-\ell-e_N-O_P(1)}/\sqrt m\). The core then contributes negligibly whenever \(S_m\ge\ell+3w\). Outside both the core and the true neighborhood, divide the likelihood bound times \(e^{-\ell+e_N}\ell^{2j}\) by this denominator. The ratio vanishes. The posterior concentrates near \(\theta_1\) on this event.

To cover arbitrary stopping, extend a stopped policy by any permissible choices. For \(0<q<1\), strict Hölder inequality gives
\[
r=\max_a E_1e^{-qY_a}=\max_a\int(p^a_1)^{1-q}(p^a_0)^q<1.
\]
Subscripts 0 and 1 in this display denote the two fixed parameter values. Iterated conditioning yields \(E_1\exp[-q(S_m-S_i)]\le r^{m-i}\). A union bound gives \(P_1(\max_{i\le m}(S_i-S_m)>w)\le e^{-qw}r/(1-r)\). If \(S_m\le\ell-4w\) on this high-probability event, every possible stopping time ends near \(g_0\). The low-side probability thus gives both the success upper bound and the loss lower bound for stopped policies. The high-side conclusion is needed only for the full-count policy.

## The controlled terminal crossing

The one-sided function \(F\) in (2) and the variance-switching rule are the explicit G-normal solution of Peng and Zhou, Theorem 2 and Section 4. Feedback control of unequal information dispersions is also the mechanism studied by Wagner, Shende and Altuğ in channel coding. Here the increments are *log likelihood ratios under the specified departure*. Condition (1), the finite-menu likelihood estimates, and the stopping argument establish when that classical controlled crossing law governs the mean of this continuous posterior. [Peng and Zhou, *A hypothesis-testing perspective on the G-normal distribution theory*](https://arxiv.org/pdf/1909.03530) · [Wagner, Shende and Altuğ, *A New Method for Employing Feedback to Improve Coding Performance*](https://arxiv.org/abs/1908.11428)

For completeness, the discrete recursion also deals with sensor-dependent non-Gaussian increments and lattice ties. Write \(X_i=x_m+(S_i-iD)/\sqrt m\) and use normalized time. The derivative \(F'\) is proportional to \(e^{-x^2/(2\sigma_H^2)}\) on the negative half-line and to \(e^{-x^2/(2\sigma_L^2)}\) on the positive half-line, with the same constant. Thus \(F\) is twice continuously differentiable with a Lipschitz second derivative. For fixed \(\epsilon>0\),
\[
U(t,z)=F(z/\sqrt{1+\epsilon^2-t}),\qquad
U_t+\tfrac12\max_a V_a U_{zz}=0.
\]
A one-step Taylor expansion gives \(E[U((i+1)/m,X_{i+1})\mid\mathcal F_i]\le U(i/m,X_i)+C_\epsilon m^{-3/2}\). Use the spatial Lipschitz second derivative, bounded time and mixed derivatives on the regularized interval, and the uniform third moment. For the stated sign policy the difference is bounded in absolute value by the same remainder. Hence the smoothed crossing is bounded by \(U(0,x_m)+O_\epsilon(m^{-1/2})\) for every policy and attains this value to that accuracy for the sign policy.

To remove smoothing uniformly, put \(b=\sigma_H^2\), \(\lambda=\sigma_L^2/(2b)\). For fixed \(d>0\) and remaining time \(r\), define
\[
H(r,z)=\left(\frac{d^2}{r+d^2}\right)^\lambda
\exp[-z^2/(2b(r+d^2))].
\]
For every menu variance \(v\) a direct derivative gives
\[
\frac{H_r-vH_{zz}/2}{H}
=\frac{v/(2b)-\lambda}{r+d^2}
 +\frac{(b-v)z^2}{2b^2(r+d^2)^2}\ \ge0 .
\]
Apply the same discrete expansion with time remaining. Since \(H(0,z)\ge e^{-1/(2b)}\) on \(|z|\le d\), uniformly over all policies and starting points,
\[
\limsup_{m\to\infty}\sup_\pi P_1(|X_m|\le d)
\le e^{1/(2b)}[d^2/(1+d^2)]^\lambda.
\tag{4}
\]
Let \(d\downarrow0\). This also handles an arbitrary band of width \(o(1)\) in the scaled coordinate. To replace \(F(X_m/\epsilon)\) by \({\bf1}_{X_m>0}\), take \(d=\sqrt\epsilon\) after the large-count limit and use Gaussian tails outside \([-d,d]\). We obtain the upper envelope \(F(x)\) and the equality for the sign policy. The same bounds apply after thresholds shift by \(O(w/\sqrt m)\). In particular every full-length policy has posterior mean within \(o_P(1)\) of \(g_0+\Delta {\bf1}_{S_m>\ell}\), uniformly. Boundedness gives the claimed averaged loss. Combining (4) with the stopping bound proves (2).

## Two blocks suffice to distinguish feedback from static schedules

At \(x=0\) assign a proportion \(t\in(0,1)\) of probes to a fixed sensor of variance \(V_0\). If their centered evidence is nonnegative, take all remaining probes at \(V_L=\sigma_L^2\); otherwise use \(V_H=\sigma_H^2\). Each prospective second block has an independent conditional CLT. With \(Z\sim N(0,1)\) for the first-block score, integrating the two half-lines gives
\[
P_{\rm two}
=\frac12+\frac1{2\pi}
\left[\arctan\sqrt{\frac{tV_0}{(1-t)V_L}}
      -\arctan\sqrt{\frac{tV_0}{(1-t)V_H}}\right].
\tag{5}
\]
For example \(\int_0^\infty\phi(z)\Phi(az)dz=1/4+\arctan(a)/(2\pi)\) follows by differentiation under the integral. Equation (5) exceeds \(1/2\) whenever \(V_L<V_H\). With \(V_0=V_L\), differentiating the bracket gives its maximum over \(t\) at \(t=p\).

## Equal-information Bernoulli sensors

Let \(I=[-2,2]\), \(\theta_0=0\), \(\theta_1=1\), and use an affine logit connecting a sensor's two specified response probabilities. One sensor rarely fires under the favored state. The other fires frequently there and almost always under the departure. Their likelihoods are fully identifiable on \(I\) and have positive curvature there. Put \(p_{H0}=0.01,\ p_{H1}=0.15,\ p_{L1}=0.999\) and define \(p_{L0}\) by the unique root in \((0,p_{L1})\) of \(D_{\rm Ber}(p_{L1}\Vert p_{L0})=D_{\rm Ber}(p_{H1}\Vert p_{H0})\). Monotonicity in the lower argument on that interval ensures exact equality. For a sensor with response probabilities \((p_0,p_1)\), its log-likelihood increment variance is \(p_1(1-p_1)[\operatorname{logit}p_1-\operatorname{logit}p_0]^2\).

| Sensor | Favored response probability | Departure response probability | KL | Variance under departure |
|---|---:|---:|---:|---:|
| High dispersion | 0.010000 | 0.150000 | 0.27660923 | 1.04327739 |
| Low dispersion | 0.75321796 | 0.999000 | 0.27660923 | 0.03350105 |

The variance ratio is 31.14. Equations (2) and (5) give optimal adaptive and two-block success probabilities 0.848035 and 0.622535 at the central budget. The corresponding limiting squared errors for estimating \(\theta\) are 0.151965 and 0.377465, compared with 0.5 for either static schedule. In the experimental [matrix-anchor model](outcomes.md), the common bounded observable \(\theta=2\tanh(W_{14}-0.2)\) attains these same two values at the specified truths and inherits (1). That gives a continuous, rank-constrained observational posterior to which this comparison applies.

## Finite-count checks

At \(m=65{,}536\), summing binomial count probabilities and integrating the continuous prior gave success 0.4571 for static low dispersion, 0.4903 for static high dispersion, and 0.5911 for two blocks. The every-step rule reached 0.7895 (Monte Carlo standard error 0.0041) on 10,000 independent transcripts. Its evidence crossed the simple-hypothesis threshold in 0.8462 of trials. The finite gap between evidence crossing and posterior-mean success is visible even at this count. At \(m=1{,}048{,}576\), exact two-block evidence crossing was 0.6231. The two locally frozen protocols, results and reproduction commands (`volatility_check/README.md`) distinguish the enumerated and simulated experiments. These numerical priors are continuous mixtures satisfying (1); the matrix specialization above follows analytically.
