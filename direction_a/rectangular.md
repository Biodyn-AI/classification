# Intervention budgets in genuinely rank-constrained trace regression

At a zero matrix truth, three-row matrix factorization has a regime where two equally new scalar measurements with identical local Fisher information give target draw errors differing by a polynomial factor. The number of jointly observed anchor columns determines the regime.

## Matrix, data and scope

Fix \(p\ge2\) and \(k\ge p\). The matrix has \(p+1\) rows, \(k+2\) columns and rank at most two. A full three-by-three minor can be nonzero in the ambient space and vanishes identically in the model. In an independently and uniformly rotated orthonormal basis of \(\mathbb R^2\), take the first left-factor row to be \((\rho,0)\) and the remaining rows \((q_i,a_i)\), \(i=1,\ldots,p\). Independently use \(\rho\sim U[1,2]\), \(q\sim U([-1,1]^p)\), and \(a\) uniform on the unit \(p\)-ball. The \(k+2\) right-factor rows have independent standard bivariate Gaussian coordinates \((b_j,c_j)\) in the same basis. Thus
\[
 W_{0j}=\rho b_j,\qquad W_{ij}=q_i b_j+a_i c_j .
\]
Here row 0 denotes the first row. The left factors have a full-dimensional density on the stated support after including the common rotation. The two factor directions generate a rank-two matrix almost surely. For the smallest critical case \(p=k=2\), the output is \(3\times4\). With \(p=2,k=3\) it is \(3\times5\).

Each observation of \(A\) has independent fresh unit-variance Gaussian noise and true mean \(\langle A,W_*\rangle_F\). The observation stage samples each upper-row entry and all \(p\) lower rows of the first \(k\) anchor columns \(N\) times per entry. It contains \((k+2+pk)N\) scalar responses. For the first lower row of the last two columns write \(w=(W_{1,k+1},W_{1,k+2})\); the target is \(T=t^\top w\) for \(t=(1,0)\). A fixed repeated experiment makes \(M\) scalar observations of a unit projection \(h^\top w\), with \(1\le M\le N\). Write \(d=1-(t^\top h)^2\), and \(G_0=1+\log(N/M)\). The sequential lower bounds allow arbitrary predictable full-matrix measurements of Frobenius norm at most one, including combinations that measure the other lower rows.

Use the specified factor prior and the actual empirical likelihood. At \(W_*=0\), the posterior-draw excess squared error is \(R=\mathbb E[T^2\mid D]\). The notation \(\asymp_P\) bounds a quantity above and below with probability at least \(1-\delta\) for each fixed \(\delta>0\). Constants can depend on \(p,k,\delta\) and are uniform in \(N,M,h\). Statements concerning arbitrary policies hold for each policy with uniform constants. This is a fixed-truth result for a specified posterior. The posterior-mean predictor and minimax error over alternative truths have separate interpretations.

| Anchor count | Empirical posterior-draw risk for a repeated direction | Optimal order over predictable normalized probes |
|---|---|---|
| \(k=p\) | \(\displaystyle \frac{(1-d)/M+d/\sqrt M}{G_0}\) | \(\displaystyle \frac{1}{M G_0}\) |
| \(k=p+1\) | \(\displaystyle \frac{1+d\log(eM)}{\sqrt{NM}}\) | \(\displaystyle \frac{1}{\sqrt{NM}}\) |
| \(k=p+2\) | \(\displaystyle G_0/N\) | \(\displaystyle G_0/N\) |
| \(k\ge p+3\) | \(\displaystyle 1/N\) | \(\displaystyle 1/N\) |

For \(k=p\) the orthogonal-to-direct risk ratio is of order \(\sqrt M\), while for \(k=p+1\) it is of order \(1+\log M\). Each experiment measures a previously unseen scalar at the same cost. At the exact fit with \(q=a=0\) and all right factors zero, the derivatives of all lower-row entries vanish, so the two parameter-space Fisher matrices are equal. The equality holds at that representative. On the observational zero fibre \(b_j=0\) and \(a c_j=0\) for the anchor columns. Taking \(a_1\ne0\), the two missing entries in the first lower row can be arbitrary. The target is identified under a set of noiseless probes on \(w\) exactly when \(t\) belongs to their span.

For a fixed pool of unit probes on \(w\) that spans the plane, choose a pair maximizing the absolute determinant and split the count as evenly as possible. With \(M\ge2\) the experimental Gram matrix then has smallest eigenvalue at least \(M\eta^2/6\), where \(\eta>0\) is the determinant magnitude for the selected pair. This rule achieves the optimal order in every row of the table, up to fixed pool-dependent constants, including when the target is absent from the pool.

In the critical \(3\times4\) model the minimum count for a draw-risk tolerance \(\epsilon\) is characterized up to constants by \(M[1+\log(N/M)]\gtrsim1/\epsilon\). This quantity increases on \([1,N]\). For \(\epsilon=N^{-\beta}\), \(0<\beta<1\) fixed, the count is of order \(N^\beta/\log N\). At \(k=p+1\) the analogous count is of order \(1/(N\epsilon^2)\) for \(N^{-1}\ll\epsilon\ll N^{-1/2}\). These comparisons use a fixed success probability greater than one half and the schedule most favorable to the target.

## Exact likelihood reduction

Let \(x_j\) be each upper-row empirical mean. After observing these means the lower vector of every column, conditionally on the left factors, has independent-across-columns Gaussian law with mean and covariance
\[
 \mu_j=\frac{N\rho x_j}{1+N\rho^2}q,\qquad
 S=aa^\top+\frac{qq^\top}{1+N\rho^2}.
\]
The target-row conditional variance in either missing column is \(u=a_1^2+q_1^2/(1+N\rho^2)\). Write \(r=\|a\|\), \(C=|a_1|/r\) away from the null set \(r=0\), so \(r^2 C^2\le u\le r^2 C^2+1/N\). Under the ball prior the radius has density \(p r^{p-1}\) on \([0,1]\), independent of the direction.

For a lower anchor block with standardized empirical means \(z=\sqrt N\,\overline Y\), its conditional marginal likelihood relative to the null is
\[
 \det(I+NS)^{-1/2}
 \exp\left[\tfrac12\|z\|^2-
 \tfrac12(z-\sqrt N\mu_j)^\top(I+NS)^{-1}(z-\sqrt N\mu_j)\right].
\]
The \(k+2\) scalar upper likelihoods supply a common-order factor \(N^{-(k+2)/2}\). Choose an event on which all finitely many independent standardized observational scores, and the at-most-two experimental scores for a deterministic design on \(w\), have norm bounded by a constant \(L_\delta\). Its probability is at least \(1-\delta\) uniformly in the counts and the deterministic design. All exponentials above are bounded between positive constants because \(\sqrt N\|\mu_j\|\) is bounded. The determinant lemma gives
\[
 \det(I+NS)=(1+Nr^2)\left[1+\frac{N}{1+N\rho^2}\,
 q^\top(I+Naa^\top)^{-1}q\right]\asymp 1+Nr^2 .
\]
Thus the anchor-updated unnormalized radial weight, after dropping the common upper factor, is comparable to \(A(r)=r^{p-1}(1+Nr^2)^{-k/2}\), uniformly in angle, \(q,\rho\).

For a repeated probe the additional shape weight is comparable to \((1+Mu)^{-1/2}\). In its measured and perpendicular directions the conditional posterior variances are \(u/(1+Mu)\) and \(u\). Their posterior means have magnitude bounded by a fixed multiple of the corresponding posterior standard deviation. Indeed the unmeasured mean satisfies \(|\mu_{h^\perp}|\lesssim\sqrt u\), and the measured mean is \((\mu_h+\sqrt M u z_h)/(1+Mu)\) with \(|z_h|\le L_\delta\). Hence the entire target second moment is comparable to the angular and radial integral of
\[
 A(r)(1+Mu)^{-1/2}
 \left[(1-d)\frac{u}{1+Mu}+du\right]
\]
divided by the corresponding integrated shape weight. Bounds on \(u\) are uniform also in \(q,\rho\). The polar Jacobian is included in \(A(r)\).

## Radial integrals for the table

The integral without experimental weight is comparable to \(N^{-p/2}\log(eN)\) at \(k=p\), and \(N^{-p/2}\) at \(k>p\). This follows by splitting at \(r=N^{-1/2}\). With experimental weight the orders are respectively \(N^{-p/2}G_0\) and \(N^{-p/2}\).

For the critical case, the interval \(N^{-1/2}\le r\le M^{-1/2}\) contributes \(N^{-p/2}\log(N/M)/2\) up to constants, and \(r\lesssim N^{-1/2}\) supplies \(N^{-p/2}\). For \(r>M^{-1/2}\), sphere averaging gives
\[
 E_C[(1+M r^2 C^2)^{-1/2}]\le E[C^{-1/2}](\sqrt M r)^{-1/2}.
\]
The fractional moment is finite because the sphere coordinate has bounded density near zero for fixed \(p\ge2\). The resulting upper bound is integrable against \(dr/r\) above \(M^{-1/2}\) with a constant independent of \(M\). For \(k>p\), integrating \(r\lesssim N^{-1/2}\) already attains the full order.

Let \(I_\nu\) be the unnormalized integral of \(u(1+Mu)^{-\nu}A(r)\), with \(\nu=3/2\) for the measured direction and \(\nu=1/2\) for the perpendicular direction. In upper bounds the \(q_1\) contribution to \(u\) costs at most the experimental normalizer divided by \(N\), since \(\nu\ge1/2\). For the remaining term one may use \(r^2 C^2\) in both numerator and denominator.

**\(k=p\).** Use \(A(r)r^2\le N^{-p/2}r\). The two radial integrals of \(r C^2(1+Mr^2 C^2)^{-\nu}\) over \([0,1]\) are
\[
 \frac{1-(1+MC^2)^{-1/2}}{M},\qquad
 \frac{\sqrt{1+MC^2}-1}{M}.
\]
They are bounded above by \(1/M\) and \(1/\sqrt M\), respectively. Also \(G_0/N\le 1/M\). For a direct lower bound take \(r\in[1/(2\sqrt M),1/\sqrt M]\), \(C\ge1/2\), giving \(I_{3/2}\gtrsim N^{-p/2}/M\). For the perpendicular lower bound take \(r\in[1/2,1]\), \(C\ge1/2\), giving \(I_{1/2}\gtrsim N^{-p/2}/\sqrt M\). Division by \(N^{-p/2}G_0\) proves the first row.

**\(k=p+1\).** Now \(A(r)r^2\le N^{-k/2}\). Integrating \(C^2(1+Mr^2 C^2)^{-\nu}\) over \(r\) gives at most \(C/\sqrt M\) for \(\nu=3/2\), and \(C\,\operatorname{asinh}(\sqrt M C)/\sqrt M\) for \(\nu=1/2\). The \(1/N\) term is at most the direct rate after normalization. For both lower bounds use \(r\in[1/(2\sqrt M),1/\sqrt M]\), \(C\ge1/2\), giving \(I_\nu\gtrsim N^{-k/2}/\sqrt M\). For the perpendicular term the region \(M^{-1/2}\le r\le1\), \(C\ge1/2\), adds a constant times \(N^{-k/2}\log(M)/\sqrt M\). This proves the second row.

**\(k=p+2\).** Below \(r=N^{-1/2}\) each numerator contributes at most order \(N^{-p/2-1}\). Above that radius \(A(r)r^2\asymp N^{-k/2}/r\). The range up to \(M^{-1/2}\) adds order \(N^{-k/2}\log(N/M)\), using \(C\ge1/2\) for the lower bound. The remainder is at most \(O(N^{-k/2})\) by the same sphere-average bound as for the critical normalizer. The shell immediately below \(N^{-1/2}\) with \(C\ge1/2\) supplies a lower bound of order \(N^{-k/2}\). Division proves the third row.

**\(k>p+2\).** The observational radial distribution has second moment \(O(1/N)\), since after scaling \(x=\sqrt N r\) the integral of \(x^{p+1}(1+x^2)^{-k/2}\) on \([0,\infty)\) is finite. The experimental normalizer remains of comparable order to the observational normalizer. A shell at \(r\asymp1/\sqrt N\) again gives the matching lower bound.

For a fixed spanning schedule with Gram matrix between \(\kappa M I\) and \(M I\), the two missing-coordinate Gaussian scores in eigen-directions have prior variance \(u\). Its extra shape weight is comparable to \((1+Mu)^{-1}\), the conditional target variance to \(u/(1+Mu)\), and conditional squared mean is bounded by a constant times that variance. The core regions above give unchanged normalizer lower bounds, including the entire critical log range. All upper bounds for the repeated direct numerator still hold because the spanning shape weight is bounded above by a fixed multiple of the direct weight. This establishes the pool rule when combined with the next lower bound.

## Shape of a fixed design and posterior-mean error

At \(k=p\), a more precise fixed-design statement distinguishes budgets given to two independent proxy directions. For any deterministic unit-probe schedule on \(w\), let \(L\ge l\) be the eigenvalues of its Gram matrix and set \(K=1+L,\ J=1+l\). Let \(d\) now denote the squared target overlap with the smaller-eigenvalue axis. Then
\[
 R(D)\asymp_P
 \frac{(1-d)/K+d/\sqrt{KJ}}{1+\log((1+N)/K)} .
\]
The geometric cost along the weaker measured axis is \(\sqrt{K/J}\). Here \(K\) is comparable to \(1+M\) since \(L+l=M\).

To verify the formula, the two principal Gaussian scores contribute a shape factor \([(1+Lu)(1+lu)]^{-1/2}\), and their conditional variances are \(u/(1+Lu)\), \(u/(1+lu)\). The normalizer proof still applies, with the upper bound using only the stronger factor and the lower bound integrating up to \(1/\sqrt K\) together with the core. The additive variance \(q_1^2/(1+N\rho^2)\) contributes at most the normalizer divided by \(N\), within the asserted major-axis rate. For the radial part use \(A(r)r^2\le N^{-p/2}r\). Substituting \(v=rC\) gives \(r C^2dr=v\,dv\). For the minor direction the resulting unweighted one-dimensional upper integral to 1 is exactly
\[
 \int_0^1\!\frac{v\,dv}{\sqrt{1+Lv^2}(1+lv^2)^{3/2}}
 =\frac{1}{\sqrt J(\sqrt K+\sqrt J)}.
\]
This follows by differentiating \(\sqrt{(1+Lv^2)/(1+lv^2)}\) when \(L>l\); at equality take its continuous limit. Interchanging \(L,l\) gives \(1/[\sqrt K(\sqrt K+\sqrt J)]\) for the major direction. Matching lower orders come from \(C\ge1/2\) and \(r\in[1/(2\sqrt J),1/\sqrt J]\) for the minor direction or \(r\in[1/(2\sqrt K),1/\sqrt K]\) for the major direction. On those shells \(A(r)\asymp N^{-p/2}/r\) since \(K\le1+N\), and \(u\asymp r^2\). In particular, if the target is the weak axis, the count on it is \(M^\gamma\) with \(0<\gamma<1\), and the remaining probes measure the orthogonal axis, a diverging direct count still leaves a factor \(M^{(1-\gamma)/2}\) in draw risk compared with a balanced schedule.

For the original repeated unit direction, let \(R_{\rm mean}=(E[T\mid D])^2\) at the null. The contribution of the upper-row score to the conditional target mean in either rotated axis is \(O_\delta(1/\sqrt N)\). The additional measured-axis contribution after averaging over shape is \(\sqrt M z_h E[u/(1+Mu)\mid D]\); its projection onto the target has a factor \(\sqrt{1-d}\) in absolute value. The expectation is the integrated conditional variance in the measured direction, already bounded above by that direction's entry in the table. Consequently
\[
 R_{\rm mean}\ \lesssim_\delta\
 \begin{cases}
  N^{-1}+(1-d)/(M G_0^2),& k=p,\\
  N^{-1},&k\ge p+1 .
 \end{cases}
\]
For \(k=p+2\) the inequality uses \(\sqrt{M/N}[1+\log(N/M)]=O(1)\). These are upper bounds for a point predictor; the universal lower bounds in the table concern posterior-draw risk.

## Any predictable full-matrix design

After the observational data let \(\Pi_0\) denote the posterior and \(L_M(W)\) the experimental likelihood ratio against the zero truth. Conditional on observational data, each fixed \(L_M(W)\) is a positive mean-one martingale at the truth. Its log equals
\[
 \left\langle\sum_{j=1}^M A_jY_j,W\right\rangle_F-\tfrac12\sum_{j=1}^M\langle A_j,W\rangle_F^2 .
\]
Predictability gives \(\mathbb E_0[\|\sum_j A_jY_j\|_F^2\mid D_0]\le M\). With high probability \(L_M(W)\ge c_{\delta,L}>0\) simultaneously for \(\|W\|_F\le B_L/\sqrt M\), by Markov's inequality on the score norm. The integrated denominator \(H=\int L_M\,d\Pi_0\) has conditional expectation one.

On the bounded observational-score event restrict radii to \([1/(2\sqrt N),1/\sqrt M]\) and \(C\ge1/2\). The conditional missing target has Gaussian standard deviation at least \(r/2\). All entries have conditional standard deviation at most \(C_p r\) and absolute conditional mean at most \(C_{p,L}r\). For a missing lower column this follows from \(S\) and \(\mu_j\). For observed anchor entries the posterior of the lower vector after its measurements has covariance at most \(I/N\). Its mean is \(\mu_j+S(S+I/N)^{-1}(\overline Y-\mu_j)\), with the matrix multiplier of operator norm at most one. The upper row after conditioning on its own observations has standard deviation at most \(1/\sqrt N\); conditioning additionally on its lower anchor shifts its mean by at most this standard deviation times \(\|(S+I/N)^{-1/2}(\overline Y-\mu_j)\|=O_{p,L}(1)\) by Gaussian covariance contraction. Consequently a Gaussian small-interval bound for \(T\) and a tail union bound for all entries give a fixed conditional probability of \(|T|\ge r/8,\ \|W\|_F\le B_L r\). These arguments allow arbitrarily correlated entries.

On this set the likelihood ratio lower bound applies. Thus the experimental unnormalized target second moment is bounded below by a constant times the observational expectation of \(r^2\) truncated to this radial interval and angular cap. In the order \(k=p,p+1,p+2,>p+2\), these lower bounds are
\[
 \frac{1}{M\log(eN)},\qquad \frac{1}{\sqrt{NM}},\qquad
 \frac{G_0}{N},\qquad \frac1N .
\]
They follow by integrating \(r^2 A(r)\) as above, this time normalizing by the *observational* radial integral. In particular the shell at \(r\asymp1/\sqrt M\) is sufficient for the first two and the logarithmic radial range is needed for the third. For \(k>p\), dividing by \(H=O_P(1)\) proves the advertised adaptive lower bounds.

For the critical case \(k=p\), the observational posterior satisfies
\[
 \Pi_0\{|T|\le 1/\sqrt M\}\ \lesssim_L\ G_0/\log(eN).
\]
The inner range \(r\le1/\sqrt M\) has this probability order as an upper bound. In the outer range, conditional Gaussian small-ball probability is at most \(\min(1,B/(\sqrt M r C))\) for a universal \(B\), irrespective of the conditional mean. Its sphere average is bounded by \(B'(\sqrt M r)^{-1/2}\) by the fractional moment argument. This yields an additional \(O(1/\log(eN))\). Define \(H_{\rm small}=\int_{|T|\le1/\sqrt M} L_M\,d\Pi_0\). Its conditional expectation equals the displayed small-ball probability, so \(H_{\rm small}\lesssim_\delta G_0/\log(eN)\) with high probability. If \(H>2H_{\rm small}\), at least half of posterior mass lies at \(|T|>1/\sqrt M\) and \(R\ge1/(2M)\). Otherwise divide the first truncated lower bound by \(H\le2H_{\rm small}\). Both cases give \(R\gtrsim_\delta1/(M G_0)\), uniformly over predictable policies. Using a fixed confidence allocation across the finitely many events proves the full table.

## Limit on interpretation

If only the orthogonal entry is observed, the data laws at the zero matrix and at a matrix differing only in the target by \(b\ne0\) coincide. Both matrices are attainable by the rank-two family. Whenever the null draw risk tends to zero, its mean prediction tends to zero as well by Jensen, and the actual draw and posterior-mean excess risks at the second truth tend to \(b^2\). Over that pair any point predictor has worst-case expected squared error at least \(b^2/4\). This limits the meaning of contraction without exact identification. The sample complexity in the table is for posterior-draw risk at the stated singular truth and prior.
