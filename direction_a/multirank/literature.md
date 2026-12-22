> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# What the earlier theorems imply

**Assessment.** Equal-precision shell exponents follow from existing local learning-coefficient results. Spectral thresholding, the perturbation law at a cluster, maximin discrimination design and adaptive tracking all have specific precedents. The narrower potential contribution is a prediction theorem linking heterogeneous anchor evidence to the continuous posterior mean, with a matching confidence budget under a stated class of experiments. The strongest comparison for feedback is a scalar-quantile result in active anomaly testing. This targeted comparison leaves open whether other papers contain overlapping results.

## 1. Rank-dependent evidence

Take $p$ lower rows, $r$ spare factors and $l=\min(p,r)$. At a single precision $n$, fixed spanning upper profiles of rank $d$ leave $q=k-d$ residual anchor columns. After common regular costs cancel, the homogeneous residual product is a $p\times r$ left factor times an $r\times q$ right factor. For a neighborhood of a rank-$j$ left factor and zero right factor, let the evidence order be $n^{-\lambda_j}(\log n)^{\mu_j-1}$. Write $a_i=p+r+1-2i$. Then

$$
2\lambda_j=qj+\sum_{i=j+1}^{l}\min(q,a_i),\qquad
\mu_j=1+\sum_{i=j+1}^{l}{\bf1}_{q=a_i}.
$$

The global zero-product order is covered by [Aoyagi and Watanabe (2005)](https://doi.org/10.1016/j.neunet.2005.03.014), restated in [Aoyagi (2024), Theorem 2](https://www2.math.cst.nihon-u.ac.jp/aoyagi/wp/wp-content/uploads/2025/02/neuralnet.pdf). See also [Pepin Lehalleur and Rimányi, Theorem 8.6](https://arxiv.org/pdf/2411.19920) on product-fiber geometry. A chart with a nonsingular $j$-minor makes $qj$ output coordinates regular and reduces the residual product to dimensions $(p-j,r-j,q)$. Applying the homogeneous theorem again gives the displayed formula.

There is an even closer match. [Treisman, *Arcs, varieties of complexes, and the learning coefficient of reduced-rank regression*, Theorem A′](https://arxiv.org/pdf/2612.21638) gives both local quantities directly at each factorization. Set his dimensions $(M,N,H)=(q,p,r)$, target rank zero and factor ranks $(a,b)=(0,j)$. His Hessian rank is $qj$ and the residual term is $g^*(q,p-j,r-j)$. Reversing the singular-value ordering gives the sum above. The proof of Proposition 4.6 in §4.4 also uses the Vandermonde upper bound and separation of the ordered log radii by deterministic shifts. The paper cites a separate candidate solution to MAIS problem O70 by Sneiderman in §1.2. The preprint is recent and the local formula is independently checkable by the pivot argument.

It follows that the incremental homogeneous penalty is

$$
(\lambda_i-\lambda_{i-1})\log n+(\mu_{i-1}-\mu_i)\log\log n
=\tfrac12(q-a_i)_+\log n+{\bf1}_{q=a_i}\log\log n.
$$

A local threshold at one common rate does not by itself control a sequence of different column precisions, nearly dependent profiles, noisy anchor centering or moments of the induced missing-block law. Those are the important extra estimates. In particular one needs a **uniform lower bound** for small neighborhoods of lower-rank competitors, which may depend on fresh data, as well as a matching upper bound for the mass and first moment beyond each rank.

The [single-spectrum reduction](theorem.md) uses the matrix determinant identity and a scalar piecewise-linear integral. Its useful implication is that heterogeneous costs depend on the spectrum of the stacked design through all the gaps of the clipped negative log singular values. A fixed-rank, fixed-precision exponent loses that information. This reduction and the common shift argument are short. The statistical work is in the uniform shell and moment bounds.

## 2. Rank selection, local alternatives and prediction

| Reference | What carries over | Additional step here |
|---|---|---|
| [Drton and Plummer, *A Bayesian information criterion for singular models*](https://arxiv.org/pdf/1309.0911) | Rank selection in singular reduced-rank regression using learning coefficients and multiplicities | The ranks compared here are regions of one continuously parameterized posterior that received a separate anchor data set. |
| [Han, Theorem 2.3(3) and §3.1.1](https://arxiv.org/pdf/1704.07513) | Posterior mean oracle bounds and rank adaptation in trace regression under hierarchical priors | A sharp pointwise crossing probability for the specified factor prior requires control on the fluctuation scale. |
| [Bunea, She and Wegkamp, Proposition 1](https://arxiv.org/pdf/1004.2995) | Penalized least squares with a linear rank penalty thresholds singular values | Here the ordered penalties come from integrated anchor mass. A posterior mean can average several ranks. |
| [Huggins and Miller, Theorem 3.1 and Corollary 3.3](https://jwmi.github.io/publications/bayesbag-model-selection.pdf) | Random selection with Gaussian limiting probabilities when posterior model scores are close | A rank layer contains a continuum of parameters, potentially with a manifold of best approximations. The relevant scores are profiled over that manifold. |
| [Tyler (1983)](https://doi.org/10.1214/aos/1176346336) and [Eaton and Tyler (1994)](https://doi.org/10.1006/jmva.1994.1041) | Perturbation of repeated roots and singular values, including a fixed drift added to scaled matrix noise | Converting the projected spectrum to success of a posterior mean requires concentration inside the competing layers and a loss-specific low-side argument. |

To see the overlap, set $\Lambda_j=\sum_{i\le j}\ell_i$. For isotropic Gaussian panels the profiled score at rank $j$, up to a common term, is
$$
\frac{m}{2\sigma^2}\sum_{i\le j}s_i(\bar Y)^2-\Lambda_j .
$$
The successive gains decrease because the singular values decrease and the incremental penalties increase. The zero of each gain is immediate once the penalties are known. Likewise a cluster of strengths $s+\sigma \tau_i/\sqrt m$ produces the ordered eigenvalues of $\operatorname{diag}(\tau_i)+\operatorname{sym}G$ in the scaled sample singular values, with $G$ standard Gaussian on the cluster. This is the ordinary fixed-dimensional perturbation calculation. The posterior proof must still show that scores approximate **integrated** log masses well enough and that the losing layers cannot average to a successful prediction.

## 3. Design with several competing ranks

For a fixed truth $D$ of rank $t$ and sensor mixture $\xi$, write
$$
\kappa_j(\xi)=\inf_{\operatorname{rank}Z\le j}
\int {\rm KL}(P_{D,a}\Vert P_{Z,a})\,d\xi(a).
$$
Comparing the full fit with every lower rank gives the first-order design objective
$$
\max_\xi\min_{0\le j<t}\frac{\kappa_j(\xi)}{\Lambda_t-\Lambda_j}.
$$
This is a weighted version of maximin KL discrimination, with scales set by anchor odds. [Tommasi, Martín-Martín and López-Fidalgo (2016)](https://doi.org/10.1007/s11222-015-9606-1) standardize by pairwise optimal discrimination values. [Chen et al. (2020), equation (7)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0239864) state the maximin criterion and its Gaussian $T$-optimal specialization. [Braess and Dette, equations (2.2)–(2.4)](https://arxiv.org/pdf/1306.1320) consider weighted combinations for multiple regression competitors. An analogous maximin information rate appears in [Garivier and Kaufmann, Theorem 1](https://proceedings.mlr.press/v49/garivier16a.pdf) for identification with fixed confidence. Classical [$G$-optimality](https://doi.org/10.4153/CJM-1960-030-4) targets worst prediction variance. Its equivalence to determinant optimization has no general implication for distances to nonlinear sets of lower rank.

There is also a direct precedent for the fluctuation term. [Shapiro (1991), Theorems 3.1–3.2](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/4/1470/files/2021/03/Asym.Analysis.pdf) differentiates the optimal value on a compact feasible set in the direction of a perturbation. The derivative minimizes the perturbation over the full original minimizer set. Localizing to a compact ball and changing signs gives exactly the Gaussian support functions of the [correlated-panel theorem](correlated.md). Those value expansions still leave two tasks, comparing integrated masses for all the ranks and proving that the winning perturbation localizes the mean to one best fit almost surely. The [example with a trace-dependent precision](correlated.md) illustrates how the baseline constraint can be stricter than the rank-one constraint, so a last-singular-value comparison alone would give an incorrect budget.

## 4. Adaptive allocations and the confidence correction

Three earlier lines of work limit the novelty claim.

* [Hu, Zhang and He, Theorem 2.1, equation (2.11)](https://arxiv.org/pdf/0908.3435) prove that a two-treatment adaptive count tracks the currently estimated target to $o_P(\sqrt n)$. The principle of correcting a cumulative allocation to an estimated target is established. Here the control is a matrix precision and tracking must respect a trace budget and a spectral floor.
* [Lane (2020)](https://academic.oup.com/jrsssb/article/82/4/1029/7056028) and [Lane, Theorems 6.1 and 6.3](https://arxiv.org/pdf/1912.08162) use observed information in adaptive design and compare information or conditional mean squared error. In the Gaussian panel model the Hessian for the block mean at a given action already equals the corresponding Fisher information. What fluctuates is the realized signal after whitening. A related use of adaptive minimum-eigenvalue optimization appears in [Wagenmaker and Jamieson, Theorems 2.1–2.3](https://proceedings.mlr.press/v125/wagenmaker20a/wagenmaker20a.pdf) for estimating a linear dynamical system.
* **Closest second-order precedent.** [Kartik, Nayyar and Mitra, Lemma 3 and Theorem 2](https://arxiv.org/pdf/2005.07696) obtain upper and lower bounds governed by a scalar aggregate log-likelihood quantile in homogeneous active anomaly testing. A policy that samples the least-supported component balances several alternatives. Their aggregate has a policy-independent distribution, and their bounds permit logarithmic slack with a small quantile perturbation. Thus the mechanism of improving a multi-competitor threshold by adaptive balancing has a direct precedent. See also their [fixed-horizon active testing theorem](https://arxiv.org/pdf/1911.06912) for the first-order information rate.

The [Gaussian panel result](feedback/theorem.md) compares a continuum of right subspaces and evaluates a continuous posterior mean. Its converse needs a separation argument for convex mixtures of lower-rank fits. For unequal signals the projected score's variance can depend on the adaptive path. Competitive paths force the normalized precision toward the optimum, allowing comparison to a deterministic Gaussian law on those paths. The allocation also has to be realized with noisy estimates of singular directions. These steps are outside the displayed hypotheses and conclusions of the testing and allocation results reviewed here.

For a binding precision floor (`feedback/floor.md`), balancing the smallest squared strength under a trace constraint is an elementary diagonal allocation after rotation to the signal frame. At a boundary, positive parts of the perturbed eigenvalues arise by the directional delta method. See [Fang and Santos, Theorem 2.1](https://arxiv.org/pdf/1404.3763) for the general distributional principle. It gives the distribution once the perturbation law and active constraints are known. The remaining questions are whether any predictable policy can improve on that comparison, and whether a policy can realize the matrix allocation with sufficiently small cumulative error while preserving the floor at every step.

The gain is pointwise for the specified likelihood, prior and action set. It does not imply a minimax sample lower bound for all estimators. In particular, a direct estimator using the Gaussian panels alone can ignore the anchor odds. A leading-order improvement over identity allocation for an unequal signal is available to an oracle fixed design. The comparison with the **best** advance allocation at a tie isolates the additional benefit from feedback.

## 5. Accuracy, stopping and the scope of the comparison

The Gaussian approximation inside a smooth rank chart is standard local asymptotics. For a general manifold counterpart, [Tang, Bhattacharya, Pati and Yang, Theorem 1](https://arxiv.org/pdf/2310.18047) give a Bernstein-von Mises theorem for a Gibbs posterior on a submanifold. Once the changed rank is selected, the tangent norm calculation in the [accuracy note](accuracy.md) is elementary. The additional tasks here are to bound a sequence of anchor-conditioned chart densities whose mass can vanish exponentially, to suppress competing rank regions at the first-moment scale, and to keep the dependence between rank selection and the estimation error.

Two-dimensional return probabilities also have a long history. [Erdős and Taylor (1960)](https://www.renyi.hu/~p_erdos/1960-17.pdf) analyze recurrence on the lattice. [Dieci and Pugliese](https://dieci.math.gatech.edu/preps/DiPuSVD-Theory.pdf) study the conical geometry of coalescing singular values in smooth two-parameter families. We use direct Gaussian occupation estimates and the real singular-value density. The model-specific steps are showing how a successful posterior mean forces a near return on the low side, constructing favorable neighborhoods of scores despite random anchor weights and proving that the boundary tolerance cannot exploit those returns. See the loose tolerance proof (`crossover/loose.md`) and multiple-direction exclusion (`crossover/multiple.md`).

The [finite menu proof](feedback/menu.md) also uses standard optimization ingredients. It obtains its first variation by a compact minimax argument, and obtains a polynomial isolation bound from the semialgebraic [Łojasiewicz inequality](https://doi.org/10.1017/fms.2024.66). Such ingredients do not establish that the optimizing fluctuation can be attained using only past panels. The pilot, face selection and final feasible extrapolation address that point. The proof assumes a unique optimizing precision matrix and uniformly positive definite actions.

These comparisons cover specific source theorems. They leave open equivalence to results in other formulations of sequential decision theory or Bayesian asymptotics. No claim of priority rests solely on an unsuccessful keyword search.

## 6. Measuring one row combination

The exact projection schedule in [Theorem 5](feedback/projections.md) is a direct finite-frame construction, a case of [Cahill et al.](https://arxiv.org/abs/1106.0921). The ridge-stabilized score estimate is a Gaussian mixture martingale bound of the kind used by [Abbasi-Yadkori, Pál and Szepesvári](https://arxiv.org/abs/1102.2670). Neither ingredient alone excludes a posterior mean that succeeds after an adaptive design leaves whole rows unobserved. The additional step is a common separating functional for all near-optimal lower-rank fits, controlled even when the empirical precision can have zero eigenvalues. The proof uses full row rank, comparable costs and the specified light-tailed prior. The exact conversion of a prescribed batch only needs the Gaussian observation model and sufficient-statistic feedback.
