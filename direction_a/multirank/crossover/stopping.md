> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# A change of scale under early stopping

With two equally strong directions, posterior averaging can improve a **loosely scored** forecast long before the second direction is learned. This happens when the direct readings have accumulated very little evidence favoring any particular rank-one approximation. Their traceless symmetric coordinates form a planar random walk. The chance of a sufficiently close return determines a different intervention budget.

The general theorem (`loose.md`) extends the calculation to rectangular blocks, heterogeneous anchor costs and shrinking gaps. The proof here is self-contained for a simple witness model and accompanies its numerical diagnostic.

## A sharp exponent and the range it covers

Consider a special case of the [two-direction setup](../../two_extra/theorem.md). There are two lower rows, two missing columns, and one upper direction. The upper profiles are known. One witness has upper value one, and three more complete anchors and both missing columns have upper value zero. Lower columns have the form $Qx_j+A c_j$, with $Q$ a two-vector, $A$ uniform on the real $2\times2$ operator-norm unit ball and all right factors independent standard Gaussian pairs. Use a unit-covariance Gaussian prior for $Q$ centered at the true slope. Each lower anchor has precision $N$ and true mean $Q_{\rm true} x_j$. The missing lower block $B$ has true value $D=s I_2$. Independent direct panels $Y_j$ have entrywise Gaussian noise of variance $\sigma^2$, with $s,\sigma>0$ fixed. The result holds with fresh noisy anchors and also for exactly centered anchor readings.

Write $L=\log\log N$, $H=(\log N)/2=e^L/2$. The incremental log costs are $\ell_1=L+O(1)$ and $\ell_2=e^L+O(1)$. Fix
\[
  s/\sqrt2<h<s,\qquad a>1,\qquad M=\lfloor L^a\rfloor .
\]
Let $\widehat D_i$ be the true Bayesian posterior mean given the anchors and first $i$ panels. Supremize over stopping times using these observations, with a hard deadline. Then
\[
 \sup_{T\le M}\Pr_D\{\|\widehat D_T-D\|_F<h\}
                 \longrightarrow 1-\frac1a .
 \tag{1}
\]
Thus for fixed miss probability $0<\delta<1$ the minimum available number of panels satisfies
\[
   \frac{\log m^{\rm stop}_{\delta}}{\log L}\ \longrightarrow\
       \frac1\delta,\qquad
   m^{\rm det}_{\delta}\sim\frac{2\sigma^2}{s^2}\,e^L .
 \tag{2}
\]
The first formula is sharp on the log scale. Bracket $1/\delta$ by $a_\pm>1$ and use monotonicity of the available budget in (1). The second follows from the [deterministic theorem](README.md). For $h\le s/\sqrt2$ that theorem and the boundary argument (`boundary.md`) give the full deterministic confidence expansion even with stopping.

Equations (1) and (2) also hold for $D_N=s I_2+\operatorname{diag}(g_N,0)$ with $0\le g_N=O(e^{-L/2})$. Up to the short deadline $M$ the full transcript has Gaussian relative entropy $Mg_N^2/(2\sigma^2)=o(1)$ from the tied transcript. Total variation tends to zero, and the change in loss is bounded by $g_N$. Sandwich using two nearby fixed tolerances inside the open interval. The deterministic formula still follows from the local-gap theorem.

This is a pointwise guarantee at these truths for a required posterior-mean report. The low-cost success mechanism predicts approximately $D/2$, whose distance from $D$ is $s/\sqrt2$. It does not certify recovery of the full block. The experimenter can use an observable rule in the proof below. Requiring observation through the deadline, a tighter tolerance or a different loss can change the conclusion.

## Prior and likelihood estimates

Let $r_1=e^{-u}\ge r_2=e^{-v}$ be the singular radii of $A$, $0\le u\le v$. With centered anchor readings, Gaussian integration over the witness slope and anchor factors gives the two factors per radius
\[
  h_N(r)=(1+1/N+r^2)^{-1/2},\qquad (1+Nr^2)^{-3/2}.
\]
The ordered singular-value Jacobian is proportional to $(r_1^2-r_2^2)\,dr_1\,dr_2$. After dropping constants the density in log radii is proportional to
\[
 f_H(u)g_H(v)(1-e^{-2(v-u)}),\quad
 f_H(t)=h_N(e^{-t})(1+e^{2(t-H)})^{-3/2},\qquad
 g_H(t)=e^{2(t-H)}f_H(t).
 \tag{3}
\]
The missing-column factors remain independent Gaussian pairs. The centered anchor law of $B$ is rotation invariant on both sides. For noisy anchor scores $z_j=\sqrt N(Y^{\rm anc}_j-Q_{\rm true}x_j)$ the additional unnormalized likelihood multiplier is
\[
 \exp\left[-\frac12\sum_j z_j^\top
 (I+NAA^\top+Nx_j^2 I)^{-1} z_j\right],
\]
between $\exp(-\sum_j\|z_j\|^2/2)$ and one. Restricting to any fixed bounded score box gives constant two-sided comparisons, including after any subsequent panel update. The box can exhaust the Gaussian law.

The normalizer in (3) is comparable to $H$. For the upper bound integrate $g_H$ on the whole line and $f_H$ on $[0,\infty)$. For the lower bound take $0\le u\le H-1$ and $H\le v\le H+1$. Macroscopic first-radius mass is of order $1/H$, while simultaneous macroscopic radii have mass of order $e^{-2H}/H$. For any fixed $J>2$ and $k\ge0$ the anchor law obeys
\[
 E\|B\|_F^J\le C/H,\qquad
 E[(1+\|B\|_F)^k\sigma_2(B)^J]\le C e^{-2H}/H.
\]
Use $\|B\|_F\le r_1\|C\|_F$, $\sigma_2(B)\le r_2\|C\|_F$ for the matrix $C$ of missing-column factors. For the second estimate, integrate $u$ first and bound the remaining integral by $e^{-2H}\int_0^\infty v e^{(2-J)v}dv$. A ball of radius $i^{-2}$ about any bounded rank-one center has mass at least $c H^{-1}i^{-C'}$ for all large $i\le M$. Keep $u$ in a fixed bounded interval and $v\in[H,H+1]$, take a cap of radius proportional to $i^{-2}$ for the leading left singular vector and Gaussian balls of that order for the two leading coefficients. The other coefficients can stay bounded.

For an average $Y$ the direct likelihood is proportional to $\exp(-i\|Y-B\|_F^2/(2\sigma^2))$. For $Y$ near $D$ the best rank-one approximant $Q_i$ has bounded norm and its radius-$i^{-2}$ ball has likelihood within a constant factor of that at $Q_i$. The integral outside the tube $\sigma_2(B)\le i^{-2}$ is negligible relative to this ball, also weighted by $1+\|B\|_F$. Indeed the ratio is bounded by $i^{C'}\exp(-2H+C'i)$, uniformly for $i\le M=o(H)$. Outside the zero ball $\|B\|_F\le i^{-2}$, mass and first moment are bounded by $H^{-1}i^{C'}$. These estimates will be used uniformly for $i$ between a positive multiple of $L$ and $M$.

These prior estimates also justify applying the deterministic and boundary proofs with this Gaussian slope prior. The rank-one ball estimate works for all $i=O(H)$ since $e^{-H}=o(i^{-2})$. For a rank-two ball retain two separated bounded log radii and restrict the Gaussian coefficients to the target within $O(i^{-2})$, giving mass at least $c e^{-2H}H^{-1}i^{-C'}$. The cost and moment bounds replace the compact slope estimates in the general proof. Only the short-horizon off-tube comparison in the preceding paragraph needs $M=o(H)$.

## Necessity of a near return

Define a linear map with orthonormal rows and its score
\[
  P(Y)=2^{-1/2}(Y_{11}-Y_{22},\,Y_{12}+Y_{21}),\qquad
  S_i=\sigma^{-1}\sum_{j=1}^i P(Y_j).
\]
Under $D=sI_2$, $S_i$ is a standard Gaussian planar walk independent of the trace and skew coordinates and of all anchors. Write $\bar Y_i$ for the panel average, $b_1\ge b_2$ for its singular values. Whenever $\det\bar Y_i>0$,
\[
 (b_1-b_2)^2=\|\bar Y_i\|_F^2-2\det \bar Y_i
              =2\sigma^2\|S_i\|^2/i^2 .
 \tag{4}
\]

For a sufficiently small $c>0$, all means before $n=\lfloor cL\rfloor$ converge uniformly to zero in probability. The maximum log likelihood gain over zero is at most $cL\|D\|^2/(2\sigma^2)+o_P(L)$, by the Gaussian maximal bound on partial sums and a union bound on their standardized norms. Choose $c\|D\|^2/(2\sigma^2)<1$. Prior mass and first moment outside the $L^{-2}$ zero ball are bounded by $H^{-1}L^{O(1)}$, while the likelihood throughout that ball is within $1+o_P(1)$ of its value at zero. This also covers a decision without panels.

For $n\le i\le M$, $\bar Y_i\to D$ uniformly in probability by the strong law, so (4) applies. For rank-one $C$ use the [rank-one curvature inequality](README.md)
\[
 \|\bar Y_i-C\|_F^2-\|\bar Y_i-Q_i\|_F^2
       \ge (b_1-b_2)\|C-Q_i\|_F^2/b_1 .
\]
The same estimate applies within the tube up to a change $O(i^{-2})$ in the squared likelihood distance. Indeed the rank-one truncation drops a singular dyad orthogonal to the retained term, and its cross term with $\bar Y_i$ is $O(i^{-2})$. Outside a fixed $\eta$-neighborhood of $Q_i$ and the zero ball, the posterior first moment and mass in the tube are then bounded by $i^{C'}\exp(-c_\eta\|S_i\|)$. If $\|S_i\|>R=C_\eta\log M$ for a large enough constant, the mean is within $\eta+o(1)$ of the segment $[0,Q_i]$. Every point there has distance at least $s$ from $D$. Take $\eta<s-h$. Thus every successful stop requires, up to probability $o(1)$, a hit of the radius-$R$ disk during $[n,M]$.

The hitting estimate uses only Gaussian occupation counts. The expected number of visits to this disk between $n$ and $2M$ is at most $(R^2/2)\sum_{j=n}^{2M}1/j$, by the maximal transition density. Given a first hit between $n$ and $M$, from any hit point the next $M$ steps yield expected visits at least
\[
 \frac{R^2}{2}\sum_{j=1}^{M}\frac{e^{-2R^2/j}}{j}
       \ge \frac{R^2}{2}[\log M-O(\log R+1)] .
\]
Use $e^{-t}\ge1-t$ above $j=R^2$. The ratio of the two bounds has limit $1-1/a$, proving the upper bound in (1).

## A feasible stop and sufficiency

Take $n'=\lceil C_0 L\rceil$ with $C_0>2\sigma^2/s^2$. Condition on bounded anchor scores and all trace and skew coordinates. Uniformly for $n'\le i\le M$, with probability tending to one over the latter coordinates,
\[
  Y_i^0=(I-P^*P)\bar Y_i=s I_2+o(1).
\]
Here $P^*$ is the Frobenius adjoint. Let $\nu_i$ be the posterior under the synthetic average $Y_i^0$. The origin layer is negligible. The rank-one ball gains $i b_1(Y_i^0)^2/(2\sigma^2)-\log H-O(\log i)\ge c'i$ in log weight over it. The off-tube estimate above applies. On the remaining set, coercivity and continuity of squared distance imply uniform concentration in every fixed neighborhood of the compact set
\[
    \mathcal Q_s=\{s vv^\top:\|v\|=1\}
\]
of best dyads for $sI_2$. Away from that set within the tube the likelihood loses an exponential in $i$ against the rank-one ball, beating every polynomial cost.

For centered anchor readings $\nu_i$ is invariant under $B\mapsto RBR^\top$ for $R\in SO(2)$, since $Y_i^0$ commutes with these rotations. The action is transitive on $\mathcal Q_s$. Every fixed-radius cap about any point of $\mathcal Q_s$ thus has a uniform positive lower mass, by a finite covering. Noisy scores in the box preserve the lower bound up to a fixed factor.

Now tilt by an arbitrary planar score $t$. The true posterior at $S_i=t$ has density with respect to $\nu_i$ proportional to $\exp(\langle t,PB\rangle/\sigma)$, since $\bar Y_i=Y_i^0+\sigma P^*S_i/i$. Define
\[
 f_i(t)=\log E_{\nu_i}\exp(\langle t,PB\rangle/\sigma).
\]
The cap bound and the fact that $P\mathcal Q_s$ is a circle of radius $s/\sqrt2$ give $f_i(t)\ge c_1\|t\|-c_2$ uniformly. As $f_i(0)=0$, minimizers $t_i$ are uniformly bounded. They are unique and measurable, by strict convexity from full-dimensional support and continuity. The tilted mean at a minimizer has zero $P$ projection by differentiation. All points of $\mathcal Q_s$ have the same complementary projection $sI_2/2$. Consequently the tilted mean there approaches $sI_2/2$ uniformly.

For detail on integrability, conditional on $A$ at $Y_i^0$ the missing block has independent Gaussian columns with mean matrix of norm at most $\|Y_i^0\|_F$ and covariance bounded by $(\sigma^2/i)I$ per column. All fixed exponential moments of the norm are uniformly bounded. This preserves first-moment concentration under bounded tilts and bounds the derivative of the tilted mean on compact sets by the covariance formula. Tilt denominators are bounded below by Jensen's inequality. It follows that for each small fixed $\epsilon>0$ there is $r>0$ independent of $N,i$ such that throughout $\|S_i-t_i\|\le r$ the mean lies within $\epsilon$ of $sI_2/2$ on the conditioning event for all large $N$.

An observable rule stops at the first $i\ge n'$ with $\|\widehat D_i-\bar Y_i/2\|_F<2\epsilon$ and otherwise stops at $M$. Choose $3\epsilon<h-s/\sqrt2$. By uniform convergence of the sample averages, every hit of a moving disk triggers the rule if still running, and any trigger succeeds, except on events of vanishing probability. The centers $t_i$ are needed only to prove the guarantee. They depend on the conditioned variables, which are independent of the planar walk. If the conditioning event fails one may assign arbitrary bounded centers there.

For any deterministic sequence of centers with $\sup_i\|t_i\|\le C$, the expected visits between $n'$ and $M$ are at least
\[
  \frac{r^2}{2}\sum_{i=n'}^M i^{-1} e^{-(C+r)^2/(2i)} .
\]
Given a first hit the expected visits including that hit are at most $1+(r^2/2)\sum_{j=1}^M1/j$ by the maximal transition density. The ratio tends to $1-1/a$. These bounds are uniform over the allowed centers. Removing the conditioning and exhausting the anchor boxes proves (1).

The logarithmic occupation phenomenon is classical. For a lattice predecessor see [Erdős and Taylor, *Some problems concerning the structure of random walk paths* (1960)](https://www.renyi.hu/~p_erdos/1960-17.pdf). The Gaussian disk bounds here follow directly from the transition densities. The model-specific steps are the necessary score bound and the existence of uniformly favorable disks for a continuous posterior mean.

## Finite diagnostic

The frozen protocol (`stopping_protocol.json`) used $s=\sigma=1$, centered anchor readings, 2,048 paired paths per row and $M=L^2$. It checked a simple observable rule using the first hit of $\|S_i\|\le1.5$ after $4L$ (including $4L$), defaulting to $M$. This rule differs from the general noisy-anchor rule in the proof. The hit probability tends to $1/2$ by the same occupation bounds with fixed radius. This convergence is slow. The finite diagnostic checks the direction of the improvement, not a 50% finite-sample forecast.

| $L$ | Deadline | Hit rate | Stopped, $h=.9$ | Fixed, $h=.9$ | Stopped, $h=.65$ |
|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 28.66% | 29.05% | 2.39% | 0.15% |
| 64 | 4,096 | 33.98% | 34.08% | 0.24% | 0% |
| 256 | 65,536 | 38.33% | 38.33% | 0% | 0% |

At the last deadline, the paired loose-tolerance gain was 38.33 percentage points with Monte Carlo standard error 1.07 points. Stopped MSE was 0.833 versus 0.997 at the deadline. The very large log precisions are a way to test an asymptotic separation. Full diagnostics (`stopping_results.csv`) · Code (`stopping.py`) · Tests (`test_stopping.py`)

### Numerical approximation

The original block quadrature (`../../two_extra/block_check/block.py`) integrates both log radii and uses an exact angular Bessel integral. For $H=e^L/2$ this diagnostic retains the continuous $u$ integral for $0\le u\le U=32$, uses $h_\infty(e^{-u})$ there, sets the second radius to zero and collapses the remaining mass to a zero block of unnormalized weight $H-U$. The following error bounds concern that reduction before one-dimensional quadrature.

Write $g_0(v)=e^{2(v-H)}(1+e^{2(v-H)})^{-3/2}$, of integral one on the real line. For $0\le u\le H$, the lost mass from $v<u$ is at most $\frac12 e^{2(u-H)}$, and the repulsion term costs at most $(H-u+1)e^{2(u-H)}$ by splitting at $H$. Restoring $h_N$ costs at most $1/(2N)+O((1+H)e^{-2H})$ per inner integral, using $1-h_N(r)\le(r^2+1/N)/2$. On $[U,H]$ the integral lost from $f_H$ relative to one is at most $3/4+e^{-2U}/4+H/(2N)$, and $\int_H^\infty f_H\le1/3$. Integrating the preceding losses gives absolute tail-weight error less than three in all cells, hence relative error at most $3/(H-U)$. On $[0,U]$ the relative marginal-weight correction is $O((1+H)e^{2(U-H)})$.

Dropping $v<H/2$ for the small-$u$ integral loses $O(e^{-H})$ mass per $u$ before the likelihood. The largest possible gain relative to zero is bounded by $\exp(i\|\bar Y_i\|_F^2/2)$, below $\exp(H/2)$ throughout the reported cells. For each discarded radius $r\le e^{-U}$, the absolute log likelihood change after integrating right factors is at most $(i+i^2\|\bar Y_i\|_F^2/2)e^{-2U}$, from $\log(1+i r^2)$ and the Gaussian shrinkage factor. The corresponding change in conditional mean is at most $i\|\bar Y_i\|_F e^{-2U}$. These bounds apply to both radii in the collapsed tail. At the observed norms below 1.69 the uniform relative weight error is below $7\times10^{-7}$ apart from exponentially negligible terms. Since every conditional mean has norm at most the observed norm, normalizing the weights changes the mean by less than $3\times10^{-6}$ before quadrature.

Increasing the one-dimensional quadrature order from 12 to 24 on the declared subsamples changed coordinates by at most $2.46\times10^{-12}$. At $L=16$, comparison with the full two-radius integral on eight hits and eight endpoints gave maximum coordinate discrepancy $1.24\times10^{-9}$. These are numerical checks on selected samples. They do not bound the quadrature error on every transcript.
