# Follow-up checks for the fixed-ID study

This exploratory plan precedes the follow-up runs. All v1.0.0 results are known. Keep the models, scores and +0.1 decision unchanged.

## Holding the class counts fixed

Use every archived ordinary 20-class pool on the four budget follow-up domains and the five main domains. For each draw use the first 20 and first 30 archived Gaussian MaxHerding choices. Compare these choices with four independent permutations of candidate identities within each true class. Apply each permutation to both prefixes. Keep the entire pool, class count vector, queries and models fixed. Permit the same example to be chosen again by chance. Compute the matched difference between the recorded selected accuracy and mean rerandomized accuracy. Report it for the fixed mixture and six residual heads. Check the original selected accuracy in the same run. Use the same class-group intervals as in the main study and retain all draws.

For the comparison with random labels at the same or a larger budget, the gap left over after rerandomization includes the effects of the class counts, class identities and any difference in budget. This is a label-informed counterfactual. It cannot be used to select examples in deployment.

## Sensitivity to group construction

Repeat the main comparison on three new random partitions of each of the five datasets. Redraw ten queries per class from the query split and eight pools per group from the candidate split. Use 120 candidates and 20 random labels per pool. Record the fixed mixture, six-model residual, three-model residual and graph-only predictions. As in the original classification test, condition on at least one missing label. Report each partition separately. Reuse of examples across partitions rules out treating them as independent new evidence.

The random streams use NumPy SeedSequence with root values 736991 and 936401 for the two checks and deterministic indices within the design. These checks use existing target classes and trained weights. No additional fitting or threshold selection is allowed.
