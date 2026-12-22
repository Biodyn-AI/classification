> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Both probes see the raw target

In the three-row example use the normalized mixtures $(1,-2)/\sqrt5$ and $(-2,1)/\sqrt5$ of the two original column contrasts. Both include the target column. They have the same nonzero parameter Fisher matrix at the specified fit. The coefficient of the posterior mean's leading signed response to experimental noise vanishes for the first mixture. Its slope-prior boundary term still contributes to risk. [Theorem and full-data bound](../contrasts.md)

| $\log_2 N$ | First/second conditional expected squared error | Absolute odd-response ratio at scores ±1 |
|---|---:|---:|
| 24 | 0.01100 | 0.01305 |
| 48 | 0.00436 | 0.00018 |
| 96 | 0.00336 | 0.00056 |

The three numerical criteria in the locally frozen protocol (`protocol.json`) and the independent dense Gaussian update test passed. The final coarse-to-fine change in the risk ratio was 0.00058. The averaged experimental-score integrations condition on the same bounded observational scores as the earlier matched-Fisher study. The full-data theorem gives an upper bound of **0.0582** on the limiting ratio. At these particular anchor scores an independent integration of the theoretical boundary formula gives **0.00417**. The comparison to that exact conditional number was post hoc. A finite ratio below it is compatible with convergence. Neither ratio estimates performance on departures that violate the observational relation. Signed responses (`scores.csv`) · Coarse and fine ratios (`ratios.csv`) · Conditional risk by angle (`direction_curve.csv`)

Run `python3 -m unittest test_mix`, `python3 mixed.py`, and `python3 direction_curve.py` here. The mixed-probe computation imports the previous full-matrix Gaussian conditioning kernel. The separate angle curve integrates the derived ray-distance formula and uses no simulated experimental scores.
