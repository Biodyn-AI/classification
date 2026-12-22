> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Choosing experiments when the direction of departure is unknown

An observational posterior for a missing vector favors a baseline $w_0$. A new sensor $a$ returns $h_a^\top w+\sigma_a Z$ with standard-normal $Z$, intrinsic noise $\sigma_a>0$, and cost $c_a>0$. The finite menu is fixed as the observational count $N$ grows. The policy can adapt after each response, may stop, and must keep total cost at most $B$. The scientific loss is squared Euclidean error of the posterior mean of $w$ at the true departure $w_1=w_0+\theta$, $\theta\ne0$ fixed. Noise, costs and sensor rows are known.

For each sensor write
\[
 d_a(\theta)=\frac{(h_a^\top\theta)^2}{2\sigma_a^2c_a},
 \qquad D(\theta)=\max_a d_a(\theta).
\]
This is the KL divergence from the altered sensor distribution to its baseline per unit cost. One spanning pilot followed by repeated use of an estimated best sensor attains the same sharp budget as a policy told $\theta$ in advance. The pilot also resolves directions invisible to the best sensor.

## Gaussian budget theorem

First consider the actual rank-factor posterior of the [critical matrix model](../../nonzero_rank.md). Take the vector $w$ of the **two** missing entries in the first lower row, the nonzero rank-one observational truth, and a true matrix obtained by changing those entries by any fixed $\theta\in\mathbb R^2$. Let $d=k-1-p\ge0$ and use the [observational escape scale](../../mean_budget/departures.md)
\[
 a_N=1/\log N\quad(d=0),\qquad a_N=N^{-d/2}\quad(d>0),
 \qquad \ell=\log(1/a_N).
\]
Suppose the menu spans the plane. For budgets with
\[
 b_N=\frac{B D(\theta)-\ell}{\sqrt{2B D(\theta)}}\ \longrightarrow\ b
 \quad (-\infty\le b\le\infty),
\]
the following bounds hold:

* For **every predictable policy**, with probability at least $\Phi(-b)-o(1)$ the posterior mean is in any fixed neighborhood of $w_0$.
* A single policy independent of $\theta$ has a limiting two-point distribution for its posterior mean, with masses $\Phi(-b)$ at $w_0$ and $\Phi(b)$ at $w_1$. Consequently the optimal limiting success probability at any fixed error radius $0<h<\|\theta\|$ is $\Phi(b)$. The optimal expected squared error divided by $\|\theta\|^2$ tends to $\Phi(-b)$.
* The minimum available budget for miss probability $\delta\in(0,1)$ has the expansion
  \[
   B_\delta(\theta)=\frac{\ell+\sqrt{2\ell}\,\Phi^{-1}(1-\delta)+o(\sqrt\ell)}{D(\theta)}.
  \]
  The same expansion applies to a target expected squared error $\delta\|\theta\|^2$. Hard-budget optima are monotone because a policy can leave budget unspent. Rounding costs changes these scales by $O(1)$.

These statements are pointwise in any fixed continuous departure vector and hold simultaneously on any fixed finite list. The pointwise second-order proof does not assert uniformity for sequences of departure vectors approaching ties between distinct sensors. With fixed dimension and a compact set of departures separated from zero, a uniform *first-order* assertion follows when the spanning menu is fixed: pilot estimation error is uniformly $o_P(1)$, the finite scores $d_a$ are uniformly Lipschitz there, and the density and moment bounds below are uniform. The target is the specified posterior mean. A direct least-squares estimator after a growing spanning pilot consistently estimates $w$ at both truths without waiting for the posterior threshold.

The theorem also holds for a prior on $w_0$ and finitely many departures $w_j$, with odds $\pi_j/\pi_0=C_j a_N$ for fixed $C_j>0$. Pairwise-distinct sensor signatures suffice in that case: cycling through the menu identifies the correct finite state. With a spanning menu, the same proof covers a baseline atom and finitely many lines with fixed positive mixture weights times $a_N$, with an unknown amplitude on each line having a Gaussian slab. Every fixed nonzero on-line amplitude has positive local density, and costs reflect its actual $\theta$. For a rank-deficient menu in the unrestricted continuous model, $w$ can be identified from the available means exactly when its possible values are separated by the rows; a linear target $t^\top w$ on an open parameter set is identifiable exactly when $t$ is in their span. If two full vectors yield the same signature but different targets, their transcript laws coincide under every policy. The posterior can consistently learn a common identifiable target in some such models; vector recovery guarantees above assume the indicated separation.

## Why the continuous matrix posterior satisfies the assumptions

Let $\Pi_0$ denote the posterior updated by the observational data only. Work first on a fixed bounded box of standardized observational scores. The two truths yield identical observations. For an integer $j>\max(d,1)$ and each fixed nonzero departure vector, the same bounds hold at both:
\[
 \int\|w-w_0\|^j\,d\Pi_0\le C a_N,\qquad
 \Pi_0(dw)\ge c\,a_N\,dw
 \quad\text{on a fixed ball about }w_1.
\]
The first is the full-matrix moment bound. For the second, restrict the factor radius to $1/4<r<1/2$, its target-row angular component to absolute value greater than $1/2$, and the whitened slope to a fixed interior ball. This region has anchor-posterior probability at least $c a_N$. At each retained shape the missing coordinates are independent normals of the same variance bounded above and below by positive constants and with uniformly bounded means. Their joint density is bounded below on any fixed compact target region. The alternative itself is in support: choose the second left-factor direction parallel to the target lower row and adjust its two missing right coefficients to realize $\theta$. A rank-one plug-in for $w_0$ uses the observed first-anchor lower/upper ratio times the upper missing sample means. The identifying upper truth is bounded away from zero, so this estimate has $O_P(N^{-1/2})$ error also under $w_1$. One may truncate the estimated dividing coefficient away from zero. The factor posterior used for prediction is unchanged.

The argument extends to any fixed $K$ missing columns with their upper entries observed. Each adds one independent conditional missing-column normal and a bounded upper marginal factor on the score box. The $k$ anchor determinants, their slope Jacobian and the normalized radial weight $r^{p-1}(1+Nr^2)^{-(k-1)/2}$ are unchanged. Gaussian moment integration in the additional finitely many coordinates keeps the bound above, and the shell lower bounds the $K$-dimensional density. Any list of $K$ departures in the first lower row is realized by the corresponding $K$ right coefficients. For $K>2$ this is a rectangular extension of the given model. Constants, pilots and dimensions are fixed; no growing-$K$ result is claimed.

### Corollary for heterogeneous anchors and dependent factor priors

The same Gaussian budget theorem and the factor-$K$ comparison below hold in the following **continuous** rank-at-most-two model. Fix $p\ge2$, the number $k$ of complete anchors, the number $K$ of upper-only columns, and the radial exponent $s>0$. Every upper entry has precision $N$, and complete anchor $j$ has common lower precision $1\le n_j\le N$. The observed truth has lower rows $v_i x$ with $\|v\|_\infty\le1/4$ and fixed bounded upper values $x$; one or several complete anchors have nonzero fixed upper signals. Select an informative $j_*$ of highest precision and put $n_*=n_{j_*}$. Under the reference prior the lower transverse vector has uniform direction and radius density $s r^{s-1}$ on $(0,1)$, the longitudinal slopes and upper scale have the original cube and interval priors, and the right-factor pairs are independent standard Gaussians. A fixed joint tilt of **all** factors with density ratio in $[c,C]$, $0<c<C<\infty$, is allowed.

Compute the log escape cost from the remaining complete-anchor precisions as
\[
 \ell=\log\int_0^\infty
  \exp\!\left(\sum_{i\ne j_*}\min(u,\tfrac12\log n_i)-s u\right)\,du .
\]
Require $\ell\to\infty$ and a fixed $J>\max(k-1-s,1)$ such that $n_*^{-J/2}=O(e^{-\ell})$. The sorted explicit evaluation up to $O(1)$ can be substituted throughout; this changes neither the leading budget nor its $\sqrt\ell$ correction. The target $w$ is the $K$-vector of missing entries in the first lower row, and the truth may change the entire $K$-vector by any fixed $\theta$. Heterogeneous-anchor mass calculation (`../anchors.md`)

Under the reference prior the anchor moment bound gives $\int\|w-w_0\|^J d\Pi_0\le C_L e^{-\ell}$ on bounded score sets. A macroscopic radius, an angular cap with $|a_1|/r>1/2$ and an interior whitened-slope ball have mass at least $c_L e^{-\ell}$. Conditional on this set's shape, the $K$ missing entries are independent Gaussians with common variance bounded away from zero and bounded means. Their product density therefore supplies $c_L e^{-\ell}\,dw$ throughout a fixed compact neighborhood of $w_1$. A bounded tilt changes the probability of every event, and the integral of every nonnegative function, by a factor between $c/C$ and $C/c$ under **both** the observational and the full posterior at the same dataset. Thus these vector bounds also hold under the joint tilt, where conditional Gaussian independence itself need not persist.

The estimator used to pick the action need not know which upper signals are nonzero. Estimate the row slope by $\sum_j n_j\bar x_j\bar y_{1j}/\sum_j n_j\bar x_j^2$, using a bounded fallback for a denominator below one and clipping the slope to a compact interval containing $v_1$. Multiply by the missing upper sample means. The denominator is of order $n_*$ with probability tending to one. Informative columns contribute centered lower noise of order $O_P(\sqrt{n_*})$ and upper errors of order $O_P(n_*/\sqrt N)$. Zero-upper columns contribute $O_P(1)$ since $n_j\le N$. Thus the baseline estimate is consistent at both indistinguishable truths. Under the reference Gaussian prior the shape-specific covariance after any of the pilot/exploitation designs is bounded by its bounded initial covariance. The fourth posterior moment of $\|w\|$ is consequently bounded by a constant times one plus the fourth powers of the observed upper sample means and $\|w_1+G^{-1}U\|$ from the proof below. Their true-data expectations are uniformly bounded. The bounded tilt transfers this fourth-moment bound and Jensen's inequality supplies uniform integrability for the tilted posterior mean. These observations establish both the probability and the expected-risk claims under dependent priors.

For a concrete instance, take $p=s=2$, four complete lower-anchor precisions $(N,N,N,m_N)$ and upper anchor signals $(1,1,0,0)$. Then $\ell=\tfrac12\log m_N+\log[1+\tfrac12\log(N/m_N)]+O(1)$. Taking $m_N\asymp(\log N)^2$ gives $\ell=2\log\log N+O(1)$. For any fixed $K$ upper-only columns and the equal-efficiency, orthogonal sensor menu below, the optimal leading hard budgets are $\ell/D$ adaptively and $K\ell/D$ with deterministic advance allocations, under every stated bounded joint tilt. This includes several nonzero anchors, unequal precision, and a continuous unknown departure magnitude. Growing $K$, vanishing informative upper signals, unbounded prior-density ratios, and bounded $\ell$ would require additional analysis.

## Lower bound for every predictable cost-constrained policy

Fix $\theta$, the observational data, and let $Q_0,Q_1$ be the experimental transcript laws under $w_0,w_1$, including policy randomness. Put $S_\pi=\log(dQ_1/dQ_0)$. The binary comparison with a single maximally informative Gaussian experiment is exact for every budget. Start a Brownian path on $[0,2BD(\theta)]$ with drift zero under $Q_0$ and drift one under $Q_1$. For each chosen sensor take the next increment over duration $\kappa_a^2$, where $\kappa_a=h_a^\top\theta/\sigma_a$. Its variance is $\kappa_a^2$ and its mean is zero or $\kappa_a^2$. Dividing the increment by $\kappa_a$, scaling by $\sigma_a$ and adding $h_a^\top w_0$ exactly simulates the response. When $\kappa_a=0$, use independent Gaussian noise. The total duration consumed is at most $2BD(\theta)$ even for adaptive, cost-dependent stopping. The comparison simulator can know the two laws; the policy receives only the simulated history.

The full path log likelihood $S_*=X_{2BD}-BD$ under $Q_1$ has law $BD+\sqrt{2BD}\,Z$. On the enlarged space $E_1 e^{S_\pi-S_*}=E_0 e^{S_\pi}=1$. Consequently $S_\pi\le S_*+u$ except with probability at most $e^{-u}$. This is the two-hypothesis Gaussian comparison underlying the sharp constant; a bound on mean KL alone would not give the quantile.

For $B=O(\ell)$ put the anchor core at $\|w-w_0\|\le\ell^{-3}$. It has mass $1-o(1)$. On the core the transcript likelihood relative to truth is $e^{-S_\pi+o_P(1)}$ uniformly. The Gaussian noise score has norm $O_P(\sqrt B)$ from the martingale second moment; the change in the quadratic and drift terms is $O(B\ell^{-3})$ because the menu is bounded. The off-core integral of $(1+\|w-w_0\|)$ times the likelihood relative to truth is $O_P(a_N\ell^{3j})$: each likelihood ratio has conditional mean one, and Markov's inequality and the anchor moment bound apply. Therefore with $u=\ell^{1/4}$, on $S_\pi\le\ell-2u$ the posterior mean is $w_0+o_P(1)$. These probability bounds are uniform over all allowed policies. Comparing with $S_*$ gives the first assertion, including bounded $B$ and $b=-\infty$. At $b=+\infty$ the claimed lower bound is zero. Finally enlarge the original fixed anchor box to remove its arbitrarily small probability complement. This proves the probability and expected-loss lower bounds, for the latter by nonnegativity and a vanishing fixed neighborhood of $w_0$.

## Pilot, best sensor and recovery of every coordinate

For the continuous model, buy order $q=B^{1/3}$ pilot cost in a fixed spanning subset, distributing it in positive fractions among its members. Regress the pilot responses on the known rows and subtract the observational plug-in estimate of $w_0$. Choose a sensor maximizing $d_a$ at this pilot estimate and repeat it with the remaining cost. At small bounded budgets any feasible allocation suffices for the subcritical conclusion. When $B$ is extremely large the policy may cap spending at $\ell^2$, which preserves the supercritical limit and makes the following polynomial bounds uniform. In the proof let $B$ denote planned spending after this cap.

At each fixed $\theta$, a sensor maximizing the **true** $d_a(\theta)$ is selected with probability tending to one. Exact ties cause no cost because every tied sensor has the same information per cost. The pilot lowers the total information $I=\sum c_a d_a(\theta)$ by at most $O(q+1)=o(\sqrt B)$ relative to $BD(\theta)$. Its centered log likelihood is $O_P(\sqrt q)$. Conditional on the pilot the remaining centered log likelihood is normal with variance $2I_{\rm remaining}=2BD(\theta)+O(q+1)$ on the correct-selection event. Thus $(S_\pi-BD(\theta))/\sqrt{2BD(\theta)}\Rightarrow N(0,1)$. In a finite-state problem maximum pilot likelihood among the candidates serves the same purpose.

To see why the **posterior mean of the whole vector** switches, write $G=\sum h_a h_a^\top/\sigma_a^2$ for the experimental precision, repeated terms included. The pilot gives $\lambda_{\min}(G)\gtrsim q$ and $\lambda_{\max}(G)\lesssim B$. If $U=\sum h_a(Y_a-h_a^\top w_1)/\sigma_a^2$, then $\|G^{-1/2}U\|=O_P(1)$ with bounded fourth moment. For each fixed choice of exploitation sensor the deterministic combined design gives a standard normal in the whitened coordinates. Couple all finitely many choices to the same pilot and independent future standard noises and bound the selected value by their maximum. Thus the log likelihood relative to $w_1$ satisfies
\[
 (w-w_1)^\top U-\tfrac12(w-w_1)^\top G(w-w_1)
 \ \le O_P(1)-c q\|w-w_1\|^2,
\]
and is bounded below by $-O_P(1)$ uniformly on $\|w-w_1\|\le B^{-1/2}$. Its integrated denominator is at least $c a_N B^{-K/2}e^{-O_P(1)}$. A one-dimensional slab through the truth instead contributes $c a_N B^{-1/2}$, a finite atom $c a_N$. On $S_\pi\ge\ell+2\ell^{1/4}$ the baseline core contributes negligibly compared with this denominator, as its likelihood is $e^{-S_\pi+o_P(1)}$ and $\log B=O(\log\ell)$. Outside both the core and a fixed neighborhood of the truth the first absolute moment before likelihood weighting is $O(a_N\ell^{3j})$. The penalty $\exp(-c_\epsilon q)$ dominates every denominator polynomial when $B\asymp\ell$ or larger. The posterior mean is therefore $w_1+o_P(1)$ there. In the finite-state case with signatures separating the candidates, apply the same penalty to each incorrect alternative using its squared pilot signature distance. Eliminate the intermediate interval by the Gaussian limit, and use the low-side core proof on its other side.

For the matrix posterior the squared error under this policy is uniformly integrable. At fixed shape the prior for the missing vector after anchors is $N(\mu,\tau^2 I)$, with $\|\mu\|$ bounded by a constant times the norm of the observed upper means. The full mean at that shape is
\[
 (I+\tau^2G)^{-1}\mu+
 \big[I-(I+\tau^2G)^{-1}\big]\,\big(w_1+G^{-1}U\big).
\]
Both matrices have operator norm at most one and $\lambda_{\min}(G)\gtrsim q$. These bounds and the Gaussian score maximum give uniformly bounded fourth moments after shape averaging. Finite alternatives are bounded directly. In a Gaussian line mixture, for a fixed candidate line the posterior amplitude is a ridge regression with scalar precision from its measured signature. The deterministic mean term in that regression is bounded by the largest true-to-candidate absolute response ratio among the finitely many nonzero candidate signatures, and the standardized noise term again has bounded fourth moment. This proves the expected-loss assertion for all three listed posteriors.

## Static allocations, and a case with a factor-$K$ budget gap

For a fixed finite list of alternatives $\Theta$, define
\[
 V_{\rm active}=\min_{\theta\in\Theta}\max_a d_a(\theta),\qquad
 V_{\rm static}=\max_{\lambda_a\ge0,\ \sum\lambda_a=1}
                      \min_{\theta\in\Theta}\sum_a\lambda_a d_a(\theta).
\]
The $\lambda_a$ are fractions of **cost**. Among deterministic preallocated schedules the second quantity is sharp, even if its maximizing allocation by itself cannot identify the target. Reserve the same spanning $o(\sqrt B)$ pilot and distribute the rest deterministically according to the maximizing allocation; the high-side proof above applies with that fixed information. Conversely any deterministic allocation has some alternative with total information at most $BV_{\rm static}$, so the same binary lower bound applies there. For the normalized squared loss or a fixed relative target radius in $(0,1)$, the worst-case budget at a fixed error probability has the displayed quantile expansion with $D$ replaced by the respective $V$. For randomized adaptive policies the first quantity is sharp by the instancewise bound and the single pilot rule. The static comparison is specifically for deterministic advance allocations; randomized lotteries over such allocations can sacrifice different alternatives on different runs.

For one altered coordinate among $K$ orthogonal sensors, suppose $\theta_j=\Delta_j e_j$ and $\Delta_j^2/(2\sigma_j^2c_j)=D$ for each $j$. Then $V_{\rm active}=D$, whereas $V_{\rm static}=D/K$ because the worst cost fraction is at most $1/K$. This gives a factor $K$ between the leading budgets, including a factor two in the original two-missing-column continuous posterior. The identity of the best sensor is learned using a vanishing fraction of the budget. If a cheaper noisy shared sensor has the same response at all alternatives, its inclusion can raise $V_{\rm static}$ while carrying no information about which coordinate changed. A spanning pilot then remains necessary for vector recovery by a schedule exploiting only that shared sensor. Numerical illustration and original-matrix check (`README.md`)

**Randomization before observing any data.** The deterministic-static quantile above does not automatically transfer to lotteries over schedules. In the orthogonal example the first-order answer for intermediate budgets can be computed. If $BD/\ell\to x$ with $0<x<K$ noninteger, the best worst-axis limiting success probability over data-independent randomized schedules is $\lfloor x\rfloor/K$. For the upper bound, condition on the schedule. At most $\lfloor x\rfloor$ axes can receive information above $(1-\epsilon)\ell$ for any sufficiently small fixed $\epsilon$. On each other axis the binary Gaussian comparison and core bound imply $o(1)$ success uniformly. Average over axes and then over schedules to bound the worst-axis success. For $\lfloor x\rfloor\ge1$, randomly choose that many axes uniformly, share the cost equally among them after a small deterministic spanning pilot, and ignore the random choice when updating the likelihood except through the realized actions. Every selected axis has information strictly above $\ell$ to first order; every unselected axis has information $o(\ell)$. The posterior-mean recovery probability at each axis tends to the stated fraction. For $\lfloor x\rfloor=0$, all axes are subcritical. Thus confidence strictly above $1-1/K$ still requires leading cost $K\ell/D$ even for these lotteries. At lower confidences a randomized advance allocation can spend less by tolerating failure on a randomly chosen subset. This calculation gives no second-order optimum for randomized advance schedules at the integer boundaries.
