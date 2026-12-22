# A sharp adaptive budget for Gaussian panels

The experimenter trades precision between row directions as data arrive. All panels have the same size and the same total precision. The policy below uses the observed signal to equalize the evidence remaining after fitting a lower-rank competitor. This changes the leading budget for unequal signals and the confidence correction even for exactly equal signals.

## Statement

Use the [nested mass bounds](../theorem.md) with $p$ lower rows, $K$ missing columns, $r$ spare factors and a fixed centered change
$D=U S V^\top$, of known rank $1\le t\le\min(r,K)$ and unknown nonzero strengths $s_1\ge\cdots\ge s_t>0$, $S=\operatorname{diag}(s_i)$. Require $\ell_1\to\infty$ and $\ell_t=O(\log n_0)$. At each of $m$ rounds choose any symmetric $p$-by-$p$ matrix
\[
 H_i\succeq\eta I,\quad \operatorname{tr}H_i=p,\qquad 0<\eta<1.
\]
Then observe the entire missing block with independent Gaussian errors across columns and conditional row covariance $\sigma^2 H_i^{-1}$. Decisions may use anchors, past observations and independent randomization. Declare the total count in advance. The inverse covariance budget is fixed, with no economic claim that all such covariance changes cost the same outside this model.

Define
\[
 C=p-(p-t)\eta,\quad R=\sum_{i=1}^t s_i^{-2},\quad
 v=C/R,\quad P=S^{-2}/R,\quad
 d_*=\frac{v}{2\sigma^2},\qquad \rho=\sqrt{\operatorname{tr}P^2}.
\]
Suppose $v/s_1^2>\eta$, so the equalizing allocation is interior on the signal subspace. For Frobenius tolerance $0<h<1/\sqrt R$ and miss probability $0<\delta<1$, the optimal minimum count over predictable precision choices has expansion
\[
 \boxed{
 m_\delta=\frac{\ell_t+\rho\sqrt{2\ell_t}\,\Phi^{-1}(1-\delta)
                  +o(\sqrt{\ell_t})}{d_*}.}
\]
At $(m d_*-\ell_t)/\sqrt{2m d_*}\to x$, optimal limiting success equals $\Phi(x/\rho)$. The achievable high-side result holds at any positive tolerance. The smaller radius in the converse protects against posterior averaging of several lower-rank approximations chosen by feedback. This theorem fixes the final observation time. Crossing a threshold at a data-dependent earlier time is a separate problem.

For $D=I_t$, $p=t$, $\sigma=1$, the leading count is $2\ell_t$. Every schedule fixed in advance has limiting success at the center at most $\Pr(\lambda_{\max}(\operatorname{sym}G_t)<0)$ for an iid standard Gaussian matrix $G_t$, attained by $H_i=I$. Feedback attains $1/2$. For $t=2$ the two values are $0.14645$ and $0.5$. For $t=3$ they are $0.02492$ and $0.5$. For $D=\operatorname{diag}(2,1)$, $p=t=2$, $\sigma=1$, $\eta=0.1$, the equalizer is $\operatorname{diag}(0.4,1.6)$, reducing the leading count from $2\ell_2$ with identity precision to $1.25\ell_2$. A design given the true direction in advance can realize the latter leading constant. Feedback estimates it and also improves the confidence correction.

## Proof of the upper bound on success

For analysis subtract the true baseline. Let $Q=\sum H_i$, $M=\sum H_i(Y_i-D)$ and $\widehat D=D+Q^{-1}M$. The realized log likelihood relative to its maximum is $-\|Q^{1/2}(\widehat D-Z)\|_F^2/(2\sigma^2)$ for candidate centered block $Z$. Design probabilities cancel by predictability. Even under feedback $\|M\|=O_P(\sqrt m)$ uniformly, by the martingale second moment and the trace bound. Thus $\widehat D-D=O_P(m^{-1/2})$. No conditional Gaussian law given $Q$ is required.

Write $L=\ell_t$, $b=\sigma_t(Q^{1/2}\widehat D)^2/(2\sigma^2)$, where $\sigma_t$ means the $t$th singular value. The optimal rank-$(t-1)$ fit has likelihood loss $b+O_P(1)$, as the singular values past $t$ are $O_P(1)$. For $m\to\infty$, $m=O(L)$, let $\log m\ll w_m\ll\sqrt m$. On $b<L-w_m$ the mass and first moment with $\sigma_t(Z)>m^{-2}$ lose against a local ball around that best lower-rank fit, by the nested mass bounds. Each remaining layer concentrates near its own rank-constrained minimizers in the realized metric $Q/m$. Indeed within a layer the upper volume and the local lower bound have the same exponential cost, so a fixed positive gap in squared approximation error beats their polynomial ratio. Along any converging sequence of feasible normalized metrics, all limiting rank-$j$ minimizers are $D E_j$, with $E_j$ an orthogonal projector of rank $j<t$ inside the row space of $D$. This follows by truncating the singular values of the left-whitened signal and unwhitening. Compactness, the uniform eigenvalue floor and Gaussian tails give a uniform conclusion about distance to this common set of possibilities, even if the minimizers vary discontinuously. The matrix $B=US^{-1}V^\top$ has norm $\sqrt R$, and
$\langle B,D-D E_j\rangle=t-j\ge1$.
The same separation holds for their convex hull. Hence the posterior mean cannot succeed on the low side except with vanishing probability. Bounded counts retain the baseline.

For $H=Q/m$, the noiseless weakest squared strength is $\lambda_{\min}(S U^\top H U S)\le v$: its weighted average with weights $P$ is $\operatorname{tr}(U^\top H U)/R\le C/R$. Equality forces the compressed matrix to be $vI_t$ because $P$ is positive definite. The trace and floor then force the unique optimal design
\[
 H_* = v U S^{-2} U^\top +\eta(I-UU^\top).
\]
Consequently in the central window $b\ge L-w_m$ requires $H$ to approach $H_*$ in probability on that event. This uses compactness and the uniform $O_P(m^{-1/2})$ error in the sample block. It also excludes all diverging counts with a negative standardized offset tending to minus infinity.

For the second-order bound, compress $\widehat D^\top Q\widehat D$ to the true right subspace $V$. Its $t$ largest eigenvalues differ from the compressed ones by $O_P(1)$ uniformly: the signal block has a gap of order $m$ to the complementary block, the off-diagonal terms are $O_P(\sqrt m)$, and the complementary block is $O_P(1)$. The Schur complement or the min-max principle gives the assertion. Bounding the smallest compressed eigenvalue by its $P$-weighted average gives
\[
 b\le m d_* + \frac{\langle B,M\rangle}{\sigma^2 R}+O_P(1).
\]
The scalar martingale on the right has accumulated conditional variance
$A_m=\operatorname{tr}(B^\top Q B)/(\sigma^2 R^2)$. On competitive paths $A_m/m$ approaches $v\,\operatorname{tr}(S^{-4})/(\sigma^2R^2)=2d_*\rho^2$.

For clarity, the last conclusion does not justify conditioning the score on competition. Realize its increments on consecutive Brownian intervals of the prescribed predictable lengths, generating remaining orthogonal noise independently at each round. The Gaussian innovations have the correct joint law by independent increments at stopping times. The final score is $W(A_m)$. On $|A_m/m-2d_*\rho^2|\le\epsilon$ its difference from $W(2m d_*\rho^2)$ divided by $\sqrt m$ is bounded by the Brownian modulus over a deterministic interval of width $2\epsilon$ after scaling time by $m$. Letting $\epsilon\downarrow0$ gives an $o_P(1)$ error on competitive paths. The unrestricted deterministic-clock variable has the claimed normal law. This proves the upper bound uniformly over designs.

## Attainment with an unknown signal

The baseline can be supplied exactly or estimated once from the anchors. Weighted least squares for the lower slope has error $O_P(n_0^{-1/2})$ because the weighted residual norm at truth is tight, each lower precision is at most the upper precision, and the spanning group's least singular value in weighted coordinates is at least $c\sqrt{n_0}$. Applying the slope to the measured missing upper columns preserves this rate. Its error is negligible compared with $m^{-1/2}$ here. All fits used for control are centered weighted means, computed without evaluating the posterior.

First consider $p=t$. Take $\lceil m^{.66}\rceil$ identity panels. Use the plug-in equalizer from this pilot until $q=\lceil m^{.84}\rceil$ panels remain. With the new estimate $\widetilde D$ and precision already spent $Q_0$, use $(m H_*(\widetilde D)-Q_0)/q$ for every remaining panel. If an estimate is singular or a request infeasible, use a feasible fallback, for example contraction toward identity. The pilot error is $O_P(m^{-.33})$ and the pre-final estimate has error $O_P(m^{-1/2})$. The total correction to the preferred design is $O_P(m^{.67}+m^{.66})=o_P(q)$, so fallback probability tends to zero by the strict interior condition. The last $o(m)$ observations alter the estimated block by $o_P(m^{-1/2})$. Thus all nonzero signal eigenvalues of $\widehat D^\top Q\widehat D$ agree to $o_P(\sqrt m)$ and the trace bound above is an equality to this precision.

When $t<p$, the complement must receive its floor to second-order accuracy. The following four batches ensure this.

1. Use $\lceil m^{.4}\rceil$ identity panels. Estimate the top $t$ singular subspace and use the plug-in equalizer (truncating to rank $t$) for $\lceil m^{.7}\rceil$ more panels. Choose the active floor-constrained allocation as close as needed to the inverse-square rule, always keeping the complement at its floor.
2. Freeze the estimated left $t$-frame $F$ from the combined observations. Its projector differs from $UU^\top$ by $O_P(m^{-.35})$, since the true $t$th singular value is separated from zero. Use the active equalizer of $F^\top\widehat D_{\rm early}$ with trace $C$ in this frame, and the floor on its complement, until $q=\lceil m^{.84}\rceil$ panels remain.
3. With pre-final estimate $\widetilde D$, let $J$ be the trace-$C$ inverse-square equalizer for $F^\top\widetilde D$. Put $e=mC-\operatorname{tr}(F^\top Q_0 F)-qC$. Inside the frame, request
\[
 (mJ-F^\top Q_0 F-e I_t/t)/q
\]
for the last batch, with floor on the complement. This request has trace $C$. A fallback within the frame always exists.

The first two batches waste $e=O_P(m^{.4}+m^{.7}m^{-.4})=o_P(\sqrt m)$ of active trace in the frozen frame: projector leakage is quadratic in the angle, and the pilot frame differs from $F$ by $O_P(m^{-.2})$. Later batches have no such leakage. The projected adjustment from the two early batches is at most $O(m^{.7})$, while refreshing the active signal estimate costs $O_P(m^{.65})$ by smoothness of inversion on a neighborhood with positive smallest singular value. Hence the last request approaches the interior equalizer in its frame and is feasible with high probability. The resulting total satisfies $F^\top QF=mJ+o_P(\sqrt m)$. The component of $\widehat D$ perpendicular to $F$ is $O_P(m^{-.35})$. Its quadratic contribution is $O_P(m^{.30})$, and its cross term involves only the $O(m^{.7})$ early precision, giving $O_P(m^{.35})$. Both are $o_P(\sqrt m)$. As in the full-row case replacing $\widetilde D$ by $\widehat D$ in the compressed calculation costs $o_P(\sqrt m)$. Thus all top $t$ eigenvalues agree to this precision. The active trace in the true frame also equals $mC+o_P(\sqrt m)$, by the same leakage bounds. The projected trace bound is attained and $Q/m\to_P H_*$.

On $b>L+w_m$, every lower-rank layer loses to the true neighborhood. The rank-$(t-1)$ layer loses by the window margin. Earlier layers additionally lose order $m$ by separation of the successive anchor costs and the ordering of observed singular values. The union of the upper layers, outside any fixed neighborhood of truth, loses order $m$ by Gaussian curvature and the rank-$t$ mass upper bound. The posterior mean therefore succeeds. Inverting the continuous limiting probability and excluding all smaller subsequences by the converse gives the stated minimum. Roundings cost $O(1)$.

### Why advance allocations cannot reproduce the feedback benefit at a tie

For $p=K=t$ and $D=I$, deterministic designs near the center with $Q=m I+\sqrt m\,A_m$ have traceless symmetric $A_m$. If its norm diverges, the smallest eigenvalue loses more than the noise scale and success vanishes. Along bounded subsequences $A_m\to A$, the standardized crossing fluctuation is $\lambda_{\min}(\operatorname{sym}G+A/(2\sigma))$. The success event in the limit is positivity of this shifted matrix plus $xI$. The Gaussian probability of this translated convex cone is log-concave in $A$ by Prékopa's theorem. Orthogonal conjugation preserves it. Averaging over signed permutations gives zero shift, hence the maximum at zero. The isotropic limit is continuous and its low side has a unique random truncated fit almost surely, so identity measurements attain the bound. Conditioning on an advance randomized schedule gives the same upper envelope. For scalar variance $\sigma^2$ the center is $2\sigma^2\ell_t$.

### Qualification about the implementation

The numerical policy exercises the full-row case. Its supplemental implementation refreshes the equalizer repeatedly in successively shorter batches. In this case the proof also covers that variant. The first large allocation targets the total desired precision at the end of its batch. The next batch has size of order $m^{.84}$, enough to absorb the pilot estimation error. Continue halving the remaining count down to $m^{.4}$. With high probability the first such correction is feasible. On later steps the new target differs from the previous one by $O_P(\sqrt q)$ for a preceding batch of size $q$, uniformly up to a logarithmic factor. Indeed the conditional Gaussian score increment is $O_P(\sqrt{q\log m})$ simultaneously across these deterministic batches; the drift term is $O_P(q\sqrt{\log m/m})$. Smoothness after multiplying by the cumulative count gives this bound for the extra correction beyond the new batch's own equalizer contribution. Since adjacent batch sizes are comparable and diverge, feasibility continues with high probability until the remaining size is $O(m^{.4})$. Thereafter even arbitrary feasible allocations change total precision by $o(\sqrt m)$, and the estimator changes by $o_P(m^{-1/2})$. The same terminal expansion follows.
