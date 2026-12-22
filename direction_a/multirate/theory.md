# A third observation block changes the value of an intervention continuously

In the genuinely rank-constrained \(3\times5\) model, the experimenter can obtain
additional information from either of two sources. One source reveals a shared
factor by measuring both lower entries of another anchor column. The other
measures a projection of two missing entries. These budgets need not grow at the
same rate. All observations here have independent Gaussian noise with unit variance.

## Result

Use the factor prior and row/column indexing of the [rectangular model](../rectangular.md)
with two lower rows. Observe all five upper entries and all four lower entries in
the first two anchor columns \(N\) times each. Observe both lower entries in a
third anchor \(K\) times each. The target is the first lower entry of column 4.
Spend \(M\) further observations on a unit projection of the first lower entries
of columns 4 and 5. Thus there are \(9N+2K+M\) scalar observations.
At the zero matrix truth take \(1\le K,M\le N\). Put
\[
 B=\max(K,M),\quad A=\min(K,M),\quad H=1+\log(N/B).
\]
The posterior-draw excess MSE is, up to constants at any fixed confidence level,
\[
 R_\parallel\asymp_P\frac{1}{H\sqrt{MB}},\qquad
 R_\perp\asymp_P\frac{1+\log A}{H\sqrt{MK}}.\tag{1}
\]
Here parallel means measuring the target and perpendicular means measuring
only the other missing entry. At a fixed intermediate angle the orders combine
with weights given by the squared cosine and sine, respectively.
At fixed \(K\), the first rate is a lower bound up to a constant for **every**
policy using \(M\) additional predictable unit-Frobenius-norm measurements.
For \(M\ge2\), two nonparallel projections of the missing entries in positive
proportions bounded away from zero attain it. The constants can depend on the confidence level and on the angle
between those two proxies. This is a statement about a specified posterior at
a specified truth, conditional on a fixed first-stage budget.

For example, take \(M=N^{1/3}\). Increasing \(K\) from order one to \(N^{1/6}\)
changes the power in perpendicular risk from \(-1/6\) to \(-1/4\), while
the direct risk retains power \(-1/3\). For \(K=N^{2/3}\), both powers are
\(-1/2\) and the perpendicular direction incurs a logarithmic penalty.

## Fixed-design proof

Use the empirical-score comparison and Gaussian conditioning in the
[rectangular proof](../rectangular.md). The third anchor contributes
\(\det(I+KS)^{-1/2}\asymp(1+Kr^2)^{-1/2}\). The constants are uniform because
\(K\le N\), the observational means have bounded standardized scores on the
confidence event, and \(S=aa^T+qq^T/(1+N\rho^2)\).
With \(c=|a_1|/r\), the remaining radial weight is comparable to
\[
 D_K(r)=\frac{r}{(1+Nr^2)\sqrt{1+Kr^2}},\qquad
 r^2c^2\le u\le r^2c^2+1/N .
\]
The additional experimental weight is \((1+Mu)^{-1/2}\). Its normalizer relative
to the common upper-entry factors is comparable to \(H/N\). Integrating up to
\(1/\sqrt B\) already attains this order. For the tail starting at that radius,
when \(K=B\) use the anchor factor bound \((\sqrt B r)^{-1}\). When \(M=B\) use
the angular average bound \(E[(1+Mr^2c^2)^{-1/2}]\le C(\sqrt B r)^{-1/2}\),
since \(E[c^{-1/2}]<\infty\). Both tails cost at most \(O(1/N)\).

For a principal direction the unnormalized moment is comparable to
\(\int D_K(r)u(1+Mu)^{-\nu}dr\) averaged over angles, with
\(\nu=3/2\) for measured and \(\nu=1/2\) for perpendicular. The extra \(1/N\) in
the numerator of \(u\) contributes at most \(1/N\) to normalized risk, within
even the direct rate because \(BH\le N\). For the radial term replace
\(r^2/(1+Nr^2)\) by its upper bound \(1/N\).
When \(K\le M\), the direct integral is at most \(1/(NM)\) by dropping the
third-anchor factor and integrating
\(r c^2(1+Mr^2c^2)^{-3/2}\). For \(K\ge M\), use
\((1+Kr^2)^{-1/2}\le1/(r\sqrt K)\) and integrate
\(c^2(1+Mr^2c^2)^{-3/2}\) to obtain \(O(1/[N\sqrt{KM}])\).
The shell \(1/(2\sqrt M)\le r\le1/\sqrt M,\ c\ge1/2\) gives the corresponding
lower bounds in both cases.

For the perpendicular numerator use
\(c^2/\sqrt{1+Mr^2c^2}\le 1/\sqrt{1+Mr^2}\).
The remaining upper bound is \(N^{-1}\) times the integral of
\(r/\sqrt{(1+Kr^2)(1+Mr^2)}\). Split it at \(B^{-1/2},A^{-1/2}\).
The first two pieces contribute at most order \(1/\sqrt{AB}\) together.
The last piece contributes order \(\log A/\sqrt{AB}\).
For the lower bound restrict to \(c\ge1/2\) and use
\(r\in[1/(2\sqrt A),1/\sqrt A]\) and \([1/\sqrt A,1]\).
Dividing by the normalizer proves (1). A fixed spanning schedule has conditional
target variance comparable to \(u/(1+Mu)\) and a shape weight comparable to
\((1+Mu)^{-1}\); the same core region gives the same normalizer lower bound.
Its numerator upper bound follows from the direct one.

## Adaptive lower bound

Condition on the bounded observational scores, including the third anchor block.
Before the final \(M\) measurements the radial normalizer is comparable to
\(H_K/N\), where \(H_K=1+\log(N/K)\). The shell
\(1/(2\sqrt M)\le r\le1/\sqrt M,\ c\ge1/2\) has prior-to-experiment posterior
mass at least order \(1/[H_K\sqrt{1+K/M}]\). On this shell there is uniformly
positive conditional probability that \(|T|\gtrsim1/\sqrt M\) and
\(\|W\|_F\lesssim1/\sqrt M\), by Gaussian conditioning as in the rectangular proof.
For the extra anchor, given its upper data the conditional standard deviations
are \(O(1/\sqrt M)\) here. The update by its lower observations shifts each
entry by at most its pre-update standard deviation times the standardized
innovation norm, bounded on the score event since \(K\le N\). This bound also
applies when \(K<M\).

For every predictable normalized policy the likelihood ratio against the null,
on this bounded shell, is bounded below with arbitrarily high fixed probability.
Indeed the score-vector martingale has second moment at most \(M\) and the
quadratic term costs at most \(M\|W\|_F^2/2\).
Consequently the experimental unnormalized target second moment is at least order
\(1/[H_K\sqrt{MB}]\). The starting posterior assigns mass at most
order \(H/H_K\) to \(|T|\le1/\sqrt M\). For \(K\ge M\) the bound is immediate.
Otherwise integrate up to \(1/\sqrt M\), then use the angularly averaged
Gaussian small-ball bound \(C(\sqrt M r)^{-1/2}\) above this scale.
The integrated likelihood ratio on this small-target set has conditional
expectation equal to its starting mass. Markov's inequality bounds it by the
same order with arbitrarily high fixed probability. If the full denominator
exceeds twice this value of the restricted denominator, posterior risk is
at least \(1/(2M)\). Otherwise dividing the shell numerator by the denominator
gives the claimed lower bound. Constants are uniform over policies and
probability is evaluated for each policy separately.

## Independent finite-score check

The frozen protocol crosses five values of \(\log K/\log N\) with eight sizes
and fixes nonzero standardized lower-anchor and experimental scores. It integrates
out all column factors exactly, then evaluates a radial Gaussian quadrature
and scrambled Sobol integrals over the four bounded nuisance coordinates.
Across ten curves, the largest absolute slope of log(observed risk/predicted order)
against log N in the final three sizes was 0.00860, below the declared 0.035.
Changing the integration order and scramble changed any draw risk by at most
0.263%. A dense bivariate Gaussian calculation checks the anchor contribution
separately. These calculations test the fixed schedules at specified scores.
The adaptive bound follows from the proof.
