# Intervention budgets for every resolvable rank

The observation stage changes the posterior price of introducing one more independent direction. At each subsequent transition the relevant evidence is the improvement over the best lower-rank fit. The improvement can be very noisy when several directions are equally strong.

## 1. Model and answer

All dimensions are fixed. Fit the aligned factor model
\[
 W_{Uj}=R b_j,\qquad W_{Lj}=Q b_j+A c_j,\qquad A\in\mathbb R^{p\times r}
\]
with $d$ upper rows and $p$ lower rows. The rank cap is $d+r$. In the reference prior, $R$ is a random invertible $d\times d$ matrix with singular values bounded above and away from zero, $Q$ is uniform on a bounded cube, and $A$ is uniform on the operator-norm unit ball **or** has independent standard normal entries. These matrices and all right factors $b_j\sim N(0,I_d),c_j\sim N(0,I_r)$ are independent. Bounded positive joint density ratios, bounded away from zero, are allowed. When upper profiles are known, the same proof allows a Gaussian slope prior with fixed nonsingular covariance and bounded center, since it is uniformly positive near the bounded true slopes and has a Gaussian upper bound. With noisy upper profiles we retain the bounded slope cube.

At truth the upper columns are bounded vectors $x_j$. There are $k$ complete anchors with lower truth $V_0x_j$, and $K$ columns with only the upper entries observed initially. The baseline for the latter is $T_0=V_0X_{\rm miss}$. Slopes $V_0R$ stay uniformly inside the cube. All initial errors are independent Gaussian. Upper precision is $N$ (or profiles are known exactly). Complete column $j$ has precision $1\le n_j\le N$ in each lower row. Some $d$ complete columns have profile matrix with smallest singular value bounded below and precisions at least $n_0\to\infty$. Profiles may otherwise vary, including weak and collinear profiles. The future target $T_0+D$ has a fixed nonzero change of rank $1\le t\le\min(p,r,K)$ with positive singular values $s_1\ge\cdots\ge s_t$. The anchors have the same distribution for all such changes.

Write $Z=W_{L,{\rm miss}}-T_0$. Prediction uses the **posterior mean** of the whole block after anchors and interventions. Success means Frobenius error at most $h$ at the changed truth. Probabilities include initial and new observation noise. One isotropic intervention reads **all** $pK$ entries with fresh independent Gaussian errors of variance $\sigma^2$. Counts below are deterministic deadlines. The minimum is pointwise at the specified truth and confidence, with no assumption that success is monotone in the count.

Let $X$ have the complete $x_j$ as columns. Order the eigenvalues $\lambda_1\le\cdots\le\lambda_k$ of
\[
  W=\operatorname{diag}(1/n_j)+X^\top X,\qquad
  c_i^*=\max(0,-\tfrac12\log\lambda_i)
\]
and pad the decreasing list $c_i^*$ with zeros. For $i=1,\ldots,\min(p,r)$ put
\[
 a_i=p+r+1-2i,\qquad
 \boxed{\ell_i=\sum_{l>a_i} c_l^*
       +\log(1+c_{a_i}^*-c_{a_i+1}^*)},\qquad
 L_j=\sum_{i=1}^j\ell_i,\quad L_0=0. \tag{1}
\]
All costs are defined up to bounded additive error. Compute the $c_i^*$ as negative log singular values of the matrix formed by stacking $X$ above $\operatorname{diag}(1/\sqrt{n_j})$ for better conditioning. Use a high-precision implementation for extreme ratios. Measured upper means can replace $X$ up to $O_P(1)$ in each cost. For equal precisions $n$, $q=k-d$, the answer reduces to
\[
 \ell_i=\tfrac12(q-a_i)_+\log n+
            {\bf1}_{q=a_i}\log\log n+O(1).
\]
In particular a single change of the redundancy $r$ affects every threshold.

**Theorem 1.** Suppose $\ell_1\to\infty$ and $\ell_t=O(\log n_0)$. Write $e_j^2=\sum_{l>j} s_l^2$. Fix any $j\le t$ with $e_j<h<e_{j-1}$. Let $d_j=s_j^2/(2\sigma^2)$ and let position $j$ be the $b$th member of a tie of size $g$ in descending order, allowing $b=g=1$. For a $g\times g$ standard iid normal matrix $G$ define
\[
 F_{g,b}(x)=\Pr\{\lambda_b^\downarrow((G+G^\top)/2)+x>0\}.
\]
It is continuous and strictly increasing from zero to one. For each fixed $0<\delta<1$ the minimum count has expansion
\[
 \boxed{
 m_{\delta,h}=
 \frac{\ell_j+\sqrt{2\ell_j}\, F_{g,b}^{-1}(1-\delta)
                  +o(\sqrt{\ell_j})}{d_j}.} \tag{2}
\]
At $(m d_j-\ell_j)/\sqrt{2m d_j}\to x$ finite, success tends to $F_{g,b}(x)$ and mean squared error tends to
$e_{j-1}^2-s_j^2 F_{g,b}(x)$. An isolated strength gives the normal CDF. For full recovery at a tie the function is the CDF of the largest eigenvalue of the symmetric Gaussian matrix, by reflection. At the center for two and three tied components it is respectively $(1-1/\sqrt2)/2$ and $1/4-1/(\pi\sqrt2)$. See the [three-direction calculation](three_check/README.md).

The same proof gives a local version. Within a group with common limiting strength $s$, take $s_{i,N}=s+\sigma\tau_i/\sqrt{m_0}+o(m_0^{-1/2})$, $m_0=\ell_j/(s^2/(2\sigma^2))$, bounded fixed ordered offsets, and fixed gaps to other groups. Use $s$ for $d_j$ and add $\operatorname{diag}(\tau_i)$ inside the eigenvalue. Use limiting tail errors and strict margins as above. This convention references the unshifted center. See the [two-direction application](crossover/README.md).

## 2. Why a single spectrum gives all costs

Write $h_j=\tfrac12\log n_j$, $w_j(u)=\min(u,h_j)$, and
\[
 F(u)=\sum_j w_j(u)-\tfrac12\log\det(I_d+X\operatorname{diag}(e^{2w_j(u)})X^\top),
 \qquad I(a)=\int_0^\infty e^{F(u)-au}\,du.
\]
By the determinant lemma,
\[
 e^{-2F(u)}=\det[\operatorname{diag}(\max(e^{-2u},n_j^{-1}))+X^\top X].
\]
The matrix inside is between $(e^{-2u}I+W)/2$ and $e^{-2u}I+W$ in positive semidefinite order. Thus $F(u)=\sum_l\min(u,c_l^*)+O(1)$ uniformly, since the eigenvalues are bounded above. For integer $a>0$ the piecewise-linear exponent has maximum $\sum_{l>a}c_l^*$ on $[c_{a+1}^*,c_a^*]$, with integer slopes of magnitude at least one elsewhere. The tail on the right contributes at least a constant times the peak, by bounded slopes. This proves $\log I(a_i)=\ell_i+O(1)$, including repeated eigenvalues. Perturbing $X$ by the measurement errors changes the weighted, identity-augmented profile matrix by at most $O_P(1)$ in norm, uniformly in $u$, since $e^{2w_j}\le N$. Both augmented matrices have smallest row singular value at least one. Their log determinants therefore differ by $O_P(1)$.

Successive large costs are separated by a fixed fraction. With $\alpha=1/(k+2)$, Hölder gives
\[
 I(a+2)\le I(a)^{1-\alpha} I(a+2/\alpha)^\alpha,
 \qquad \ell_{i-1}\le(1-\alpha)\ell_i+O(1).
\]
Here $F(u)\le ku$ bounds the last integral above, and all positive-argument integrals used have a uniform positive lower bound from $0\le u\le1$. In particular the separation applies even when the first cost grows only like $\log\log n$.

## 3. Nested posterior bounds

Let $\Pi$ be the posterior given the anchors and measured upper entries only. Uniformly for $1\le j\le t$ and all sufficiently large fixed integers $J$,
\[
 \mathbb E_\Pi[(1+\|Z\|_F)\sigma_j(Z)^J]\lesssim e^{-L_j}. \tag{3}
\]
For every fixed bound on $\|B\|_F$, all matrices of rank at most $j$ within that bound, **including** $j=0$, and $n_0^{-1/2}=o(\epsilon)$, $0<\epsilon<1$,
\[
 \Pi\{\|Z-B\|_F\le\epsilon\}\gtrsim e^{-L_j}\epsilon^{C}. \tag{4}
\]
Constants can be chosen uniformly on boxes of bounded standardized initial errors whose probabilities are arbitrarily close to one. The exponent $C$ is finite and fixed. These two inequalities suffice for all the Gaussian panel results below.

**Proof.** Work in the reference prior. Conditional on $R$ and the upper observations, $b_j$ has covariance $C_N=(I+NR^\top R)^{-1}$ and mean $NC_NR^\top\bar x_j$. The lower anchor observation has conditional covariance $AA^\top+Q C_N Q^\top+n_j^{-1}I$. For bounded $Q$, the middle term is $O(N^{-1})$ and changes the covariance comparison by at most a constant factor. The conditional mean differs from $QR^{-1}x_j$ by $O(N^{-1/2})$ on the indicated boxes. Thus Gaussian upper and lower bounds for the likelihood use constant multiples of the deterministic squared residuals in the metric $(AA^\top+n_j^{-1}I)^{-1}$. When the upper profiles are known, the middle term and mean error vanish. This also permits the Gaussian slope prior in that case.

Rotate $QR^{-1}-V_0$ into the left singular frame of $A$. For a row corresponding to singular radius $z$, integration in that slope row contributes, up to constants,
\[
 \prod_j(z^2+n_j^{-1})^{-1/2}\,
 \det\left(I_d+\sum_j \frac{x_jx_j^\top}{z^2+n_j^{-1}}\right)^{-1/2}.
\]
The identity in the slope precision follows by inserting a Gaussian envelope on the bounded cube. For the lower bound whiten with this precision and use a fixed small ball, available by interiority. The upper bound has Gaussian tails in the whitened coordinates. These arguments apply also to radius zero. The $p-\min(p,r)$ zero radii give common factors. For $z=e^{-u}$ the displayed product is comparable to $e^{F(u)}$, since $1/(z^2+n_j^{-1})$ is within a factor two of $e^{2w_j(u)}$.

Put $l=\min(p,r)$. The real rectangular singular-value Jacobian is proportional to $\prod z_i^{|p-r|}\prod_{i<h}(z_i^2-z_h^2)$ on the decreasing positive radii, with invariant angular measures. On $0\le u_1\le\cdots\le u_l$ the resulting integral has integrand
\[
 \prod_i e^{F(u_i)-a_i u_i}
 \prod_{i<h}(1-e^{-2(u_h-u_i)}).
\]
It is comparable after integration to $\prod_i I(a_i)$. Ignoring the last product gives the upper bound. Sorting increases the weight because larger penalties go to smaller log radii, retaining at least $1/l!$ of the integral. Shifting the sorted coordinates by $0,1,\ldots,l-1$ now bounds the last product below while changing each first factor by a bounded ratio, by the piecewise-linear comparison above. Restricting the first $j$ log radii to separated compact intervals and shifting the others past those intervals gives the same lower bound with the first $j$ integrals removed. This calculation uses the classical Jacobian and the separated-radius argument also found in [Treisman, §4.4, proof of Proposition 4.6](https://arxiv.org/abs/2612.21638). The [literature comparison](literature.md) explains the overlap.

For Gaussian $A$, the positive log-radius region retains a bounded density ratio. Each negative coordinate gets the additional factor $\exp(-e^{-2u}/2)$, making its integral uniformly bounded even with any fixed power of its radius. Here $F(u)\le ku$ also holds for $u<0$. These extensions leave the normalizer comparison unchanged.

Project off the first $j-1$ left directions. The spanning anchors bound the standard deviation of each remaining whitened-back slope error by $C'(z_j+n_0^{-1/2})$, by the displayed slope precision. Conditional Gaussian fluctuations in the missing columns are bounded in scale by the same quantity after projection. The projected norm bounds $\sigma_j(Z)$ above. Integrating out slope and right scores thus costs a constant times $(z_j^J+n_0^{-J/2})(1+z_1)$ for the moment in (3). For $u_j\ge0$, integrate the first $j$ nonnegative coordinates using $F(u_i)\le ku_i$, $u_i\le u_j$ and the multiplier $e^{-Ju_j}$, giving a bounded integral for $J>jk+1$. Negative coordinates are controlled as just proved, including the case $u_j<0$. Drop ordering for all remaining radii. Finally $n_0^{-J/2}\lesssim e^{-L_j}$ for sufficiently large $J$ by hypothesis. This proves (3).

For (4) retain $j$ separated macroscopic radii and restrict the left frame to within $c\epsilon$ of a frame including the target column space. Haar mass costs at most a fixed power in the lower-bound exponent. Restrict whitened slopes to a ball of radius $c\epsilon$, and missing right scores to such balls around bounded coefficients realizing $B$, taking unused scores near zero. The conditional upper errors can be kept within $O(N^{-1/2})$ at constant cost. All constants are uniform on the bounded target set. For $j=0$ only the small slope and score conditions are needed. This proves (4). A bounded joint tilt preserves both inequalities.

## 4. A rank-constrained likelihood comparison

For any positive definite operator $H$ on vectorized blocks with fixed upper and lower spectral bounds write $\|B\|_H=\|H^{1/2}\operatorname{vec}(B)\|_2$. Let $\mathcal R_i$ be the closed set of matrices of rank at most $i$. Suppose the new likelihood, after a common factor is removed, is $\exp[-m\|Y-Z\|_H^2/(2\sigma^2)]$ with $Y=D+O_P(m^{-1/2})$, $m\to\infty$, $m=O(\ell_t)$. This allows data-dependent $H,Y$. Then
\[
 \log\int e^{-m\|Y-Z\|_H^2/(2\sigma^2)}d\Pi
 = \max_{0\le i\le t}\left[-L_i-\frac{m}{2\sigma^2}
               \operatorname{dist}_H(Y,\mathcal R_i)^2\right]+O_P(\log m). \tag{5}
\]
For each $i<t$ group candidates with exactly $i$ singular values above $m^{-2}$, and place all remaining candidates with at least $t$ in the last group. Inequality (3) and Markov bound each group's mass **and first moment** by $e^{-L_i}$ times a polynomial in $m$, using bounded first moment for $i=0$. In the first groups truncating to rank $i$ moves a point by $O(m^{-2})$. The distance lower bound loses $O(m^{-2})$ on a bounded data set. In the last group the best rank-$t$ residual is $O_P(m^{-1/2})$, so the unrestricted likelihood upper bound suffices. For each lower bound apply (4) with $\epsilon=m^{-2}$ around a best fit, uniformly bounded since zero is available. The same comparisons suppress first moments outside any subset whose likelihood loses more than a sufficiently large multiple of $\log m$ against its group's best fit. No partition of a neighborhood into lower-bound groups is required.

## 5. Proof of the budget and of minimality

With isotropic readings write $Y=D+\sigma G_{\rm full}/\sqrt m$. The successive improvements of the scores in (5) are
\[
 \Delta_i=m\,\sigma_i(Y)^2/(2\sigma^2)-\ell_i .
\]
They decrease, with deterministic gaps at least $\ell_{i+1}-\ell_i$. For a positive singular value of multiplicity $g$, the first-order shifts in descending order, scaled by $\sqrt m/\sigma$, are the eigenvalues of $\operatorname{sym}G_g$. Indeed compress the symmetric dilation with off-diagonal blocks $Y,Y^\top$ to the positive eigenspace with orthonormal columns $(u_i,v_i)/\sqrt2$. The remaining spectrum is separated, so the Schur-complement error is $O_P(1/m)$. Deterministic local shifts contribute their diagonal matrix in the same compression. The Gaussian symmetric block has simple spectrum almost surely by its density. Its independent scalar trace component makes every ordered eigenvalue have a continuous strictly positive density on the line.

For every diverging count sequence $m=O(\ell_j)$, each $\Delta_i$ avoids any fixed multiple of $\log m$ around zero with probability tending to one. To see this, pass to a subsequence on which its deterministic offset divided by $\sqrt m$ converges in the extended line, and use the continuous limiting fluctuation or tightness. For local alternatives the shifts remain bounded on these sequences. Hence one winning rank has gap $\gg\log m$ in probability. Its best fit is followed by the posterior mean up to $o_P(1)$, even at a tie. For $i<t$, if $B_i$ is the truncated SVD and $y_i=\sigma_i(Y)$, every rank-$i$ candidate $B$ satisfies
\[
 \|Y-B\|_F^2-\|Y-B_i\|_F^2
 \ge (1-y_{i+1}/y_i)\|B-B_i\|_F^2 .
\]
Indeed $B_i$ remains an optimum for $B_i+(y_i/y_{i+1})(Y-B_i)$, so expansion proves the inequality, with the zero-residual case immediate. At a tie $m(1-y_{i+1}/y_i)/\log m\to_P\infty$ by simplicity of the limiting spectrum. For rank zero the claim is immediate, and in the last group Gaussian curvature suffices. Apply the first-moment comparisons in (5). The winning rank-$i$ fit has squared error $e_i^2+o_P(1)$ by continuity of the best residual. Thus success is equivalent up to $o(1)$ probability to $\Delta_j>0$.

At a finite standardized offset the separated costs force the winner to be $j-1$ or $j$. Spectral compression gives the asserted probability. Expected squared error follows by uniform integrability. Conditional on the left factors and initial observations, a missing column in the reference model has Gaussian prior. The posterior mean after isotropic readings uses a gain with eigenvalues in $[0,1]$ and conditional covariance bounded by $\sigma^2 I/m$. Its fourth moment is bounded by a constant times one plus the fourth powers of the observed means and upper readings for bounded slopes. With known profiles and Gaussian slopes, for $m\ge1$ a uniform bound follows instead by retaining the slope as a Gaussian parameter after conditioning on $A,R$ and the complete anchors. Its mean is bounded by the true slope plus a constant times the standardized anchor errors by the regularized least-squares objective. Joint Gaussian updating of the missing block gives the same contraction. Bounded tilts preserve these moment bounds.

At bounded counts the initial posterior concentrates at zero by (3), and bounded-score likelihoods preserve that conclusion, including for the mean. Every smaller diverging count with offset tending to minus infinity fails with probability tending to one. Finite offsets below the required quantile have strictly insufficient limiting probability. Taking counts on either side of the quantile by an arbitrarily small fixed standardized margin and applying this subsequence argument proves (2). The diverging first cost is used to exclude early success at bounded counts. Equalities $h=e_i$, increasing dimension, vanishing strengths and exact finite-sample confidence guarantees are outside this theorem.

For arbitrary fixed correlated Gaussian panels see the [general covariance theorem](correlated.md). For changing precisions see [adaptive acquisition](feedback/theorem.md).
