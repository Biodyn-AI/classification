> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# How many panels for a shrinking prediction error?

Paying enough to identify the last component need not pay for estimating its value accurately. In a regular neighborhood of the changed matrix, the number of free coordinates determines a second budget. The transition between the two requirements involves a **joint** probability because the same data select the rank and estimate the signal.

## Theorem 4

Use the [fixed isotropic experiment](theorem.md) with $r=t$, known upper profiles, zero upper profiles for the missing columns and independent unit-variance Gaussian entries of the effective slope matrix $QR^{-1}$ about the true slope (take $R=I$). Use the reference factor prior on $A$ (uniform operator-norm ball or iid Gaussian), with no extra tilt. Anchors may have different precisions and fresh noise. Require $\ell_1\to\infty$ and $\ell_t=O(\log n_0)$. Take any fixed rank-$t$ change $D$, including repeated positive singular values. Put
\[
  L=\ell_t,\quad d=s_t^2/(2\sigma^2),\quad m_0=L/d,\quad
  \nu=t(p+K-t),\qquad q=\operatorname{quantile}_{1-\delta}(\chi_\nu).
\]
Here $\chi_\nu$ is the Euclidean norm of $\nu$ independent standard normal variables. For **any** positive $h_N\to0$, the minimum deterministic count for the posterior mean is
\[
 \boxed{\quad m_{\delta,h_N}\ \sim\
          \max\{m_0,\ \sigma^2 q^2/h_N^2\}.\quad} \tag{1}
\]
The two terms are the cost of overcoming the anchor odds and the cost of ordinary estimation on the rank-$t$ manifold. They may be of comparable size.

For the sharp confidence correction, suppose $h_N\sqrt{m_0}/\sigma\to c\in(0,\infty]$. In singular bases of $D$, draw an iid standard Gaussian $p\times K$ matrix $G$. Set the bottom-right $(p-t)\times(K-t)$ block to zero to obtain $G_T$. Let $G_g$ be the principal block within the first $t$ indices corresponding to the $g$ weakest tied strengths. Use the **same draw** in both places. Define
\[
 J_c(x)=\Pr\{\lambda_{\min}(\operatorname{sym}G_g)>-x,\
                          \|G_T\|_F\le c\}.
\]
Success at $(md-L)/\sqrt{2md}\to x$ tends to $J_c(x)$. If $c>q$, including infinity, then
\[
 m_{\delta,h_N}=
    [L+\sqrt{2L}\,J_c^{-1}(1-\delta)+o(\sqrt L)]/d. \tag{2}
\]
For $c=q$ only the leading equivalence (1) is asserted. For $c<q$ the central window cannot deliver the requested confidence. For example, at a simple weakest strength the probability at $x=0$ is $\Pr(\chi_\nu\le c)/2$ by symmetry. Away from the center it generally differs from the product of a normal CDF and a chi CDF.

## Local prior on the changed manifold

Write $\mathcal M$ for the smooth manifold of matrices of rank exactly $t$. In any sufficiently small fixed chart about $D$, the conditional prior given the anchors has a density relative to chart volume of the form
\[
 e^{-L_t} a_N(Z),\qquad
 0<c_0\le a_N(Z)\le C_0,\quad \|\nabla a_N(Z)\|\le C_0 . \tag{3}
\]
Constants hold uniformly on fixed boxes of standardized anchor errors. The last regularity statement uses the reference prior. Mere bounds on a joint density tilt would not justify it.

To prove this, use the ordered singular radii $z_1>\cdots>z_t>0$ of $A$ and an orthonormal left frame $F$. The rotation of each independent Gaussian missing score can be absorbed on the right, so $Z=F\operatorname{diag}(z)C$ for a standard Gaussian $t\times K$ matrix $C$. Choose a smooth local orthonormal frame $F_0$ for the column space of $Z$. Write $F=F_0 O$ with Haar $O$ on the orthogonal group and use the full row rank matrix $Y=F_0^\top Z$ as remaining coordinates. Concretely, in the true left basis the column space is the graph of a small $(p-t)\times t$ matrix $B$, and $F_0=\binom{I}{B}(I+B^\top B)^{-1/2}$ in stacked notation. Invariant subspace measure has a smooth positive local density here, by smoothness of volume in a regular chart. Conditional on $z,O$, the density in $Y$ contributes the factor
\[
 (2\pi)^{-tK/2}\prod_i z_i^{-K}
       \exp\{-\|\operatorname{diag}(1/z)O^\top Y\|_F^2/2\}.
\]
The least singular value of $Y$ is bounded below, so this decays at least as fast as $\exp(-c\sum_i z_i^{-2})$ times the displayed powers. One derivative in $Y$ costs only additional fixed inverse powers.

After integrating the slope and the complete-column scores exactly, the residual anchor covariance in the $i$th left direction is $W+z_i^2 I_k$ with $W$ from [equation (1)](theorem.md), and $W$ in the perpendicular directions. After dropping the common perpendicular determinant, the determinant weight is $\prod_i\det(W+z_i^2 I)^{-1/2}\le\prod_i z_i^{-k}$. The anchor Gaussian exponential is bounded between fixed positive constants on score boxes. Its frame derivatives are uniformly bounded there too. Indeed in a smooth completion of $F_0O$, each rotated residual row and each differentiated row has bounded norm after multiplying column $j$ by $\sqrt{n_j}$. Every inverse covariance is dominated by $\operatorname{diag}(n_j)$, so Cauchy-Schwarz bounds the differentiated quadratic forms. This uses the profile and slope assumptions in the statement.

Combine with the rectangular Jacobian from Theorem 1. The preceding exponential bound at zero and the compact radius cutoff or Gaussian tails at infinity give integrable bounds also after one derivative. A fixed box of separated positive radii inside the support supplies a lower bound uniform across the chart. The global anchor normalizer after the same common factors are dropped is comparable to $\exp(L_t)$ by the radial calculation. This proves (3). It also explains why using exactly $t$ spare factors simplifies the accuracy claim.

## From local estimation to the minimum

Let the sample mean be $\bar Y=D+\sigma G/\sqrt m$. In a small chart use orthonormal tangent coordinates $v$ at $D$, so a point is $D+v+O(\|v\|^2)$ with a locally bi-Lipschitz parametrization. The tangent consists of the matrices with the stated bottom-right zero block, by differentiating the graph representation. On rescaling $v=\sigma w/\sqrt m$, the likelihood on bounded sets tends to $\exp(-\|G-w\|^2/2)$ and the prior density divided by its value at $D$ tends to one uniformly by (3). On bounded $G$ sets the tails in $w$ have a common bound $C\exp(-c'\|w\|^2)$ by the lower Lipschitz bound, including for integrals of the first moment after allowing a polynomial factor. Thus the mean restricted to the chart satisfies
\[
   \sqrt m\,(\widehat D_{\rm local}-D)/\sigma=G_T+o_P(1).
\]
This is a local integration argument. A global Gaussian approximation would miss the rank-selection event.

In the central window, restrict first to the positive last score increment exceeding $m^{1/4}$. The losing layers contribute $o_P(m^{-1/2})$ even in first moment by [equations (3)–(5) of Theorem 1](theorem.md), since the score advantage beats every polynomial. The remaining layer outside the chart loses order $m$. On the negative side below $-m^{1/4}$ the mean stays a fixed distance from truth with high probability. The unresolved strip has probability $o(1)$. Applying the spectral expansion of Theorem 1 and the local formula jointly proves the stated $J_c$. Its maximum is $\Pr(\chi_\nu\le c)$. The CDF increases strictly between zero and this maximum since the image of the open tangent ball by the continuous eigenvalue function is an interval and open neighborhoods have positive Gaussian mass. There are no atoms by the trace component of the Gaussian block.

If $m/m_0$ stays above one by a fixed amount, the same local estimate holds without selection. For bounded ratios use the separated score gaps. When $m/m_0\to\infty$ the chart integral is at least a constant times $e^{-L_t}m^{-\nu/2}$ on bounded scores. Outside the chart the likelihood is exponentially small in $m$, and the prior first moment is tight. Here $L_t=O(L)=o(m)$, so this also proves the local claim for arbitrarily large counts. If $m/m_0\to1$ and the standardized offset tends to positive infinity, the same argument via the growing score gap applies. Offsets tending to negative infinity cannot succeed by the fixed-tolerance theorem.

Finally counts a fixed fraction above the maximum in (1) yield limiting probability strictly above the goal along each subsequence. Counts a fixed fraction below it either miss the rank transition or have $\sqrt m\,h_N/\sigma$ bounded strictly below $q$. In the latter case the joint probability cannot exceed the corresponding chi mass, including in the transition window. These facts and the fixed-tolerance exclusion of bounded counts prove (1). When $c>q$, strict increase at the desired quantile and the same smaller-count argument give (2).

## When more factors are fitted than required

Both conclusions also hold for $r>t$ under the same known-profile and reference prior conditions. If $l=\min(p,r)>t$, require $\log(1/h_N)=o(\ell_{t+1})$. This is automatic throughout the central tolerance regime. When $l=t$ no extra condition is needed.

Indeed project $Z$ onto the leading $t$ left singular directions of $A$ to get $Z_t$. In the density proof for $Z_t$ integrate over the remaining ordered $l-t$ radii with the full Jacobian. Dropping the repulsion factors involving the extra radii gives an upper integral $C\prod_{i>t} I(a_i)$ times the first $t$ radial factors of Section 3 in [the main proof](theorem.md). For the lower bound fix separated leading radii and shift all remaining nonnegative log radii past them and apart. This gives the same product times a positive constant. The extra angular frame may be integrated in a smoothly completed local orthogonal basis with independent Haar coordinates. Its anchor derivatives obey the same uniform bounds, since column-standardized residuals stay bounded under orthogonal rotation. The extra score coordinates integrate out. Thus the product cancels in normalization, and (3) holds for the projected prior. When $p=t<r$ the only change is the power in the rectangular Jacobian.

With $l>t$ the moment of $(1+\|Z\|)\|Z-Z_t\|^J$ is at most $C e^{-L_{t+1}}$ for large $J$, directly by the ordered radial proof. Zero missing upper profiles remove the slope remainder, so this needs no bound on $\ell_{t+1}/\log n_0$. For $m\to\infty$ up to any fixed multiple of the right side of (1), $\log m=o(\ell_{t+1})$. Hence the set $\|Z-Z_t\|>m^{-2}$ is negligible even in first moment relative to $e^{-L_t}m^{-\nu/2-1/2}$ under either likelihood, by Markov's inequality and the unit likelihood bound. Elsewhere the log likelihood at the two blocks differs by $O_P(m^{-1})$ uniformly, by orthogonality of projected and omitted parts. The local posterior means therefore differ by $o_P(m^{-1/2})$ on the selected side. For the larger count range where $m/L\to\infty$ use the same local denominator and the global exponential bound outside the chart for the projected model. The low side in the selection window and earlier counts still use Theorem 1 for the original posterior. This proves the extension.

## Numerical check

We reused the [known-profile three-direction model](three_check/README.md) with fresh Gaussian scores, 2,048 trials per cell and $\log N=8192$. The full model here has $\nu=9$. The comparison applies the *same* simulated Gaussian matrix to the rank and norm tests. A separate 200,000-draw sample estimates the joint forecast, using the rounded count in both inequalities. The looser column uses tolerance 0.45 on the same posterior means.

| Strengths | Panels | Tight tolerance | Looser success | Tight success | Joint forecast |
|---|---:|---:|---:|---:|---:|
| 2, 1.5, 1 | 31,130 | .01700 | 50.15% | 28.86% | 28.01% |
| 2, 1.5, 1 | 31,482 | .01700 | 84.08% | 52.05% | 50.24% |
| 2, 1.5, 1 | 124,518 | .00850 | 100% | 58.06% | 56.19% |
| 1, 1, 1 | 31,130 | .01700 | 2.54% | 1.56% | 1.37% |
| 1, 1, 1 | 31,482 | .01700 | 27.44% | 18.16% | 19.91% |
| 1, 1, 1 | 124,518 | .00850 | 100% | 58.15% | 56.19% |

All six cells met the recorded criteria (`three_check/accuracy_protocol.json`). Refining the first 32 estimates per cell changed no decisions. These checks cover full-rank examples, conditional on centered anchors. They do not validate the overfitted extension directly or establish superiority of the joint approximation in every finite sample. Code (`three_check/accuracy.py`) · Values and Monte Carlo errors (`three_check/accuracy.csv`)
