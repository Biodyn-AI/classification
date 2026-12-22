> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Three spare directions in a continuous matrix posterior

**At the same leading count, recovery was 242/512 with distinct strengths and 10/512 at a three-way tie.** The count was 31,130 whole-panel replicates. Each experiment had a weakest singular value of one. Under the tie, experimental noise selects the two directions the rank-two competitor uses. The last component then has to overcome that optimized competitor. The three-way central forecast is about 2.49%, compared with 50% for a fixed gap.

## Experiment

Take one known upper row, $p$ lower rows, one informative anchor, six other complete columns, and three missing lower columns. For known upper value $x_j$ a lower column is $v x_j+A c_j$. The slope $v$ is Gaussian with identity covariance and mean at its true nonzero value. The real $p\times3$ factor $A$ is uniform on the operator-norm unit ball, and the $c_j$ are iid standard normal triples. All prior factors are independent. The first upper value is one and all others are zero. The first lower column has Gaussian precision $N$ and the six other complete columns have precisions $N^\alpha$, where $\alpha=(1,1,0.9,0.8,0.65,0.45)$. All lower anchor sample means are fixed at their true expectations. The posterior calculations condition on those initial observations. The Gaussian slope can be integrated exactly here because the upper values are known. The finite witness contributes a bounded positive factor per radius.

With $p=4$, the fitted matrix has size $5\times10$ and rank cap four. With $p=3$, its size is $4\times10$ and the rank cap equals the number of rows. The latter case still has a singular factor prior and allows the entire $3\times3$ missing block to have rank three. The shell check uses both models; the full posterior-mean check uses $p=3$. The reference complete matrix has rank one. Outcomes of the new panel measurements are independent with Gaussian variance one per entry, centered at the new truth $D$. One replicate measures all nine missing entries. We vary $\log N$ directly to test asymptotic predictions at mathematical scales. Primary protocol (`protocol.json`) · Supplemental protocol (`audit_protocol.json`)

## Three successive mass costs

Let $r_1\ge r_2\ge r_3$ be the singular values of $A$ and set $P_i=\Pi(r_i>0.4\mid\text{anchors})$, $P_0=1$. The numerical quantity in row $i$ is $-\log(P_i/P_{i-1})$. At fixed $p$ the predicted increment has form $a\log N+b\log\log N+O(1)$. The final column is the slope after subtracting $a\log N$, using the last two values $\log N=2048,8192$.

| Lower rows | Direction | $a$ | $b$ | Measured residual slope |
|---:|---:|---:|---:|---:|
| 3 | 1 | 0.225 | 1 | 0.99635 |
| 3 | 2 | 0.950 | 1 | 0.99274 |
| 3 | 3 | 1.900 | 0 | 0.00000 |
| 4 | 1 | 0 | 1 | 0.99941 |
| 4 | 2 | 0.550 | 1 | 0.99514 |
| 4 | 3 | 1.400 | 1 | 0.99635 |

All six slope checks passed. Increasing the quadrature order from 8 to 14 changed the largest measured increment by less than $7.4\times10^{-9}$ nat. Thirty increments (`shells.csv`) · Checks (`shell_checks.csv`)

To reproduce the mass calculation put $u_i=-\log r_i$ and $s_i=p+4-2i$. On $0\le u_1\le u_2\le u_3$ the shape density, up to normalization, is
\[
 \prod_{i=1}^{3} e^{-s_i u_i} H(e^{-u_i})
 \prod_{i<j}(1-e^{-2(u_j-u_i)}),\qquad
 H(r)=(1+N^{-1}+r^2)^{-1/2}\prod_{\alpha}(N^{-\alpha}+r^2)^{-1/2}.
\]
The product over $\alpha$ includes repeated powers. The six residual factors arise by integrating the right coefficients and the first factor of $H$ arises from the Gaussian witness. In the integration over $u\le v\le w$, the outside interaction equals
\[
 1-e^{-2(w-u)}
 =1-e^{-2(w-v)}+e^{-2(w-v)}(1-e^{-2(v-u)}).
\]
At fixed $v$ both resulting summands separate into nonnegative one-dimensional factors. Gaussian quadrature subdivides the log radii around each precision scale. The smallest-radius log extends 50 units beyond the last transition. An independent integration in ordinary singular values uses three triangular coordinates and the original real-product Jacobian. Integration code (`three_shells.py`) · Independent checks (`test_three.py`)

## Last-component recovery

For $p=3$ set $L=1.9\log N$, with centered offset $x=(m/2-L)/\sqrt m$. Each row below uses 512 independent Gaussian sufficient statistics $Y=D+G/\sqrt m$ conditional on the same initial readings. A common set of standard Gaussian matrices $G$ is reused across experimental designs. Success requires Frobenius error below 0.45 for the **continuous posterior mean**. The forecast for $D=\operatorname{diag}(2,1.5,1)$ is $\Phi(x)$. For $D=I_3$ the forecast is $F_3(x)$ below.

| Truth | Panel count $m$ at $\log N=8192$ | Forecast | Posterior success | Monte Carlo SE |
|---|---:|---:|---:|---:|
| Distinct | 30,777 | 0.15746 | 0.13281 | 0.0150 |
| Distinct | 31,130 | 0.50045 | 0.47266 | 0.0221 |
| Distinct | 31,482 | 0.83966 | 0.83984 | 0.0162 |
| Three-way tie | 30,777 | 0.00031 | 0/512 | — |
| Three-way tie | 31,130 | 0.02501 | 0.01953 | 0.0061 |
| Three-way tie | 31,482 | 0.27597 | 0.27344 | 0.0197 |

The forecasts use the rounded counts. The zero-success row has a one-sided 95% binomial upper limit of $1-0.05^{1/512}=0.00583$. At the central count for the smallest design, $\log N=128$, the observed rates were 0.420 and 0.0098, showing visible finite-count shifts. The original protocol used a separate 500,000-draw Gaussian simulation for the tied forecast. The table above uses the exact CDF computed in the supplement. Primary probabilities, MSE and simulated forecast (`panel.csv`) · Frozen checks (`panel_checks.csv`) · Closed-form forecast and refined estimates (`refined.csv`)

### Posterior integration

For $Y=U\operatorname{diag}(y)V^\top$, express the left principal axes of $A$ in the basis $U$, using an orthogonal matrix $O$. Conditional on $A$, the missing columns are independent centered normals with covariance $AA^\top$. Put $f_j=(1+mr_j^2)^{-1}$ and $b_i=\sum_j O_{ij}^2 f_j$. Integrating the three columns, the panel likelihood up to a common factor is
\[
 \prod_j(1+mr_j^2)^{-3/2}\exp\left(-\tfrac12 m\sum_i b_i y_i^2\right).
\]
Reflection symmetry cancels off-diagonal terms of the conditional shrinkage matrix after averaging over orientations. Thus the posterior mean is $U\operatorname{diag}(y_i(1-E[b_i\mid Y]))V^\top$. All three radii and the orientation distribution enter this update.

The numerical code uses scrambled Sobol points. For each radius the proposal mixes an exponential law on its log scale with the normalized piecewise-exponential anchor envelope. Points outside the ordered cone are discarded. The final axis is proposed on a hemisphere, with equal weights on the uniform law and an exponential tilt near the weakest sample direction. Conditional spin and azimuth are uniform. The calculation divides by the full proposal density. The proposal sharpens with $m$ for distinct signals and $\sqrt m$ at a tie. These choices affect integration accuracy only. All candidates use the same posterior model. Posterior code (`three_panel.py`)

### Numerical audit

The supplemental protocol was fixed after examining the primary results. It refines each of the 9,216 posterior predictions from $2^{15}$ to $2^{17}$ input Sobol points using an independent scramble. Two classifications changed, both outside the final-size comparisons. The largest success-rate shift across the 18 cases was 0.00391. The largest cell-average change in the posterior mean was 0.00157 in Frobenius norm. The maximum over individual predictions was 0.01711. These discrepancies measure numerical sensitivity, while the Monte Carlo standard errors concern sampling new panel data.

A separate small-count calculation at $N=8,m=6$ uses a non-diagonal $Y$ and integrates all nine Cartesian loadings with dense Gaussian inverses. Let $Z$ have nine independent standard Gaussian entries. Its direction is uniform on the Frobenius sphere. The corresponding maximal radius in the operator-norm ball is $\|Z\|_F/\|Z\|_{\rm op}$. Draw the radial fraction as $U_0^{1/9}$ for independent uniform $U_0$ and weight the direction by the ninth power of the maximal radius. This produces the uniform operator-ball integral without the ordered-radius Jacobian or orientation reduction. The Frobenius discrepancy from structured quadrature decreased from 0.00314 at $2^{17}$ points to 0.00116 at $2^{19}$. A further check at symmetric $Y=tI_3$ uses the derivative of the angularly constant marginal evidence. Cartesian estimates (`cartesian.csv`) · Supplement code (`three_audit.py`) · Checks (`test_audit.py`)

## Three-way tied forecast in closed form

For iid standard-normal $G$, $H=(G+G^\top)/2$ has the real Gaussian orthogonal ensemble density proportional to $\exp(-\operatorname{tr}(H^2)/2)$. The largest-eigenvalue CDF has known finite-dimensional formulas. Here is a short reduction for the normalization used above. [Chiani (2014), Theorem 2](https://arxiv.org/pdf/1209.3394)

At fixed middle eigenvalue $z$, let
\[
 A_j(z)=\int_{-\infty}^z (z-u)^j\phi(u)\,du,\quad
 B_j(z,x)=\int_z^x (v-z)^j\phi(v)\,dv .
\]
Expanding the outer gap as $(v-z)+(z-u)$ makes the unnormalized CDF
\[
 J(x)=\int_{-\infty}^x\phi(z)[A_1(z)B_2(z,x)+A_2(z)B_1(z,x)]\,dz .
\]
The terms in brackets simplify to
\[
 \Phi(x)\phi(z)+\phi(x)\left[
    (z^2-1-xz)\Phi(z)+(z-x)\phi(z)\right].
\]
Using $\phi'(z)=-z\phi(z)$ and $\int_{-\infty}^x \phi(z)^2\,dz=\Phi(\sqrt{2}x)/(2\sqrt\pi)$ gives $J(\infty)=1/(2\sqrt\pi)$ and
\[
 F_3(x)=\frac{J(x)}{J(\infty)}
 =\Phi(\sqrt2 x)\,[\Phi(x)-2x\phi(x)]-2\sqrt\pi\,\phi(x)^3.
\]
At the exact central offset $F_3(0)=1/4-1/(\pi\sqrt2)=0.02492092$. Independent quadrature of the ordered triple checks this expression at four offsets.

## Replay

From this directory, using Python 3, NumPy and SciPy, run the following in order. The primary and supplemental scripts check their protocol digests.

~~~sh
python3 -m unittest discover -v
python3 three_shells.py
python3 three_panel.py
python3 three_audit.py
~~~

A clean run from the scripts, two protocols and their digest files passed all six unit tests and regenerated all six CSVs (99 data rows) byte for byte in 10.3 seconds on CPU, using Python 3.9.6, NumPy 1.26.4 and SciPy 1.13.1. The 15 primary numerical criteria and the supplemental discrepancy criteria passed.
