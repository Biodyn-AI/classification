# From the article to the evidence

Read the [data dictionary](data.md) for array axes and metric definitions. The [CPU workflow](reproduction.md) writes fresh copies of the tables to `build/paa/` and `build/many/`. All linked tables here are the archived reference values.

## Main article

| Item | Files | What to check |
|---|---|---|
| Table 1 and Fig. 1 | [Budgets](../direction_a/paa/budgets.csv) · [Calculations](../direction_a/paa/budgets.py) · [Tests](../direction_a/paa/theory_checks.py) | The first budget whose expected naming loss is at most the chosen tolerance. The balanced finite pool contains six candidates per class. |
| Table 2 | [Overview](../direction_a/incomplete/many/overview.csv) | Filter to `main5` through `main50` and `domain=pooled`. The top planned alternative can change with budget and class count. |
| Table 3 | [Twenty classes](../direction_a/incomplete/many/main20_report.csv) · [Similar classes](../direction_a/incomplete/many/hard20_report.csv) | Compare `wide_mix+0.1` with the most accurate `comparator=1` row for the same domain and `random` configuration. |
| Table 4 | [Extended comparison](../direction_a/paa/extended.csv) | The fixed ensemble, branches, masked predictors, seed comparisons and additional controls are distinct rows. The minimum `simultaneous_low` applies to the 42 planned contrasts only. |
| Fig. 2 | [Gain components](../direction_a/paa/components.csv) | Use `b=k` and `k≥10`. The reference stays fixed at `wide_six+0.1`. Its score can differ from the best control in Table 2. |
| Table 5 and Fig. 3 | [Selection](../direction_a/incomplete/many/purchases.csv) · [Budgets](../direction_a/incomplete/many/savings.csv) · [Loss decomposition](../direction_a/paa/allocation.csv) | Compare `selected` and `uniform`. For Fig. 3 use `random_b=40` with `b=25` and `b=30` on the three panels with multiple groups. |
| Balanced support | [DINOv2 comparisons](../direction_a/incomplete/many/dino20_report.csv) | The `one` and `five` conditions have no unpaid pool. Their `_pool` counterparts have identical support with additional unpaid rows. |
| Table 6 | [Full query batch](../direction_a/paa/standard.csv) · [Held-out folds](../direction_a/paa/fold.csv) | Filter to `domain=pooled` and both shot counts. Use the same access protocol for all methods in a comparison. |

[Plotting code](../direction_a/paa/plots.py) generates the three figures. [Statistical code](../direction_a/paa/evidence.py) reconstructs the additional comparisons. [The original study](../direction_a/incomplete/many/README.md) includes an earlier design in which methods received different query information. That diagnostic is retained for provenance. Use the two matched designs for article comparisons.

## Online Resource 1

| Item | Evidence |
|---|---|
| Table S1 | [Sources, partitions and retained counts](data.md#external-evaluation-sources). Reconstructing counts from raw records requires provider access. |
| Tables S2–S3 | [Overview](../direction_a/incomplete/many/overview.csv) for the class-count comparison and [offsets](../direction_a/paa/extended.csv) for `wide_mix`. |
| Table S4 | [Finite-pool predictions](../direction_a/paa/pool_risk.csv) from [anonymous counts](../direction_a/paa/pool_counts.npz). |
| Table S5 | Per-split `oscr` in [standard.csv](../direction_a/paa/standard.csv) and [fold.csv](../direction_a/paa/fold.csv). |
| CPU timing | [Script](../direction_a/paa/timing.py) and [observed times](../direction_a/paa/timing.txt). Runtime depends on hardware. |
| Earlier theory, Tables S6–S7 and transfer studies | [Research record](../direction_a/paa/lineage.md) including the executable paired masking comparison and [historical file list](../direction_a/paa/history_files.txt). |

## Interpretation

The primary result averages 1,856 draws within 58 disjoint class groups across five fixed datasets. Draws reuse queries within groups. The analysis treats groups as sampling units and weights the five datasets equally. The improvement of 1.18 percentage points has a paired 95% interval of 1.05 to 1.30. The graph-only ablation gains about 0.07 points over the fixed ensemble and detects fewer unrepresented examples.

The acquisition result changes both the annotation count and the examples acquired. Its 3.13-point difference has a paired 95% interval of 2.77 to 3.49. The result is exploratory and applies to the tested budgets. [The follow-up plan](../direction_a/incomplete/many/savings_plan.md) describes the choice of kernel width.

The open-set metrics measure recognition and rejection. Correctly rejecting an example can earn full detection credit even when the learner cannot determine its exact ID. Repeated episodes on fixed image splits describe Monte Carlo uncertainty within those splits. They do not measure transfer to new datasets.
