# Local evaluation record, 21 December 2026

We inspected previous studies, training losses, new cache shapes and a pilot on old domains. We have not inspected classifier scores on DBpedia, LEDGAR, TU-Berlin or Places365. We chose the graph and pair ensemble with a 0.1 logit offset after the development pilot. The weights come only from the same 7,200 historical examples used by the last study's residual network. There is no new-domain fitting or offset selection. This is a local record without an external timestamp.

## Task

Use the previous five-way task. The first 5 of 60 shuffled pool rows have labels. Predict fixed IDs on each independent query using the pool, without other queries. The primary condition includes all draws with at least one ID missing from the labels. Eligibility uses labels already available to the classifier. Keep all eligible classes grouped by the first study's seeded permutation, discarding a last partial group. Use 48 draws per disjoint class group. Score expected accuracy with fractional tie credit. Give classes equal weight, then eligible draws equal weight per dataset, then the four datasets equal weight. Use paired 95% intervals clustered on disjoint groups of five classes within each fixed domain. Report the two label budgets 10 and 15 and the one-versus-several split as secondary results.

## Comparisons

The fixed primary model short_mix+0.1 averages raw logits of three short_graph and three short_pairs seeds, makes missing logits equal and adds 0.1 to each missing logit. Both learned from the same replayed episodes, with two different objectives. At most 7,200 distinct historical examples in total. The six old development datasets and eleven other previously studied datasets remain exploratory.

The primary reference is the previous residual classifier with +0.1, the stronger recall option in the last report. Also compare against its default, +0.2, +0.3, the conditional offset (+0.3 if only one missing, +0.1 otherwise), and the theoretical exact-recall offset log(1+0.40/r) with r absent IDs. Include the same comparisons for matched retraining of the previous architecture with 3 and 6 seeds on 7,200 and 32,304 examples each. Include every method and diagnostic produced by the previous 34-output benchmark. Compare the larger bank and variants of the two new architectures as ablations, outside the competitor count. Report these including any better alternatives, without changing the primary model.

## Success criterion

A substantial joint gain over the previous +0.1 model requires at least one point of fixed-name accuracy, three points of missing-class detection and positive correct-name recall gain in the pooled primary comparison. Require positive lower limits for all three differences. Check the same targets against the six-seed matched refit with +0.1. Report the false alarm change, flag an increase over two points, and also compare the strongest pooled accuracy among all previous and refitted alternatives. Report domain-level results whether they win or lose. Threshold sweeps and the most favorable reference for each metric in hindsight are descriptive. A larger recall alone is insufficient to claim an improvement. The chosen practical targets are research goals, not user-specified cutoffs.

Recall is measured in two ways. Among examples of missing classes, detection gives credit for any missing name, and correct-name recall gives credit only to the right name. False alarms are choices of missing names on represented examples. Ties use their probability of producing each event. No optimal relabeling using test labels.
