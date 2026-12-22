# Primary comparison fixed on 21 December 2026

This local record follows CIFAR fitting, inspection of source losses, public file shapes and split counts. The legacy archive simulation has started. Its outcome scores and all fresh outcomes remain uninspected. Code and weights will be hashed before fresh evaluation. No external registry timestamp.

## Problem

The five class IDs are arbitrary. A uniformly shuffled pool of 60 candidate embeddings supplies the first 5, 10 or 15 labels. Each independent target uses the same fitted state, with no access to other target features or labels. The primary condition is five inherited labels with at least one class missing from those labels. Do not retry any draw. Also report all draws and separate one missing, two or more missing and complete. Disallow target-informed class permutations. Equal credit among exact ties.

## Decision rule

Freeze the mean logits of message models 149, 157, 167. Compare to the old neural classifier, the old hybrid, its portable and scalar-threshold alternatives, the directional mixture, the distance-ratio detector and four novelty detectors (OSLO, OSTIM, kNN 1 and 3) with their ordinary known-class experts and the former neural classifier. In addition require comparisons against three matched retrainings, local without context features, previous architecture refit, and refit with the previous hybrid gate. Also report a single seed, the two gate swaps and a single pooled unknown score split uniformly at decision time. These last four are mechanism checks, outside the competitor criterion.

The prior and new learners use the same 60 historical CIFAR classes and 120 images per class. No downstream labels or embeddings are used in fitting or calibration. The matched neural controls see identical source training episodes. OSLO, OSTIM and nearest neighbor cutoffs are selected separately by missing count to maximize fixed-name classification credit on simulated source examples. The previous network has its original weights.

## Test and criteria

New domains are ImageNet-R illustrations, balanced EMNIST, Quick Draw sketches, Stack Exchange titles and arXiv abstracts. Use 48 draws per disjoint five-class group. The 16 old domains get 16 new draws per group and separate reporting. Use equal class weights for target accuracy, equal eligible draws within a domain, and equal domain weights. Estimate the conditional effects as ratios with cluster influence functions for the disjoint class groups and a Welch t interval across fixed domains. Declare a missing aggregate if any domain has no eligible draw.

A pooled primary win requires every listed competitor's paired 95% lower limit to exceed zero simultaneously on the fresh domains. Consistency by mean requires beating each of them in each of five domains. Report the stricter domain-by-domain lower limits and the number of wins. The full conjunction is an intersection-union criterion. The separate intervals are marginal. Show the strongest method with hindsight per domain descriptively. Report 10 and 15 regardless of outcome, excluding them from the primary claim. All diagnostics are secondary, including classifier swaps. Source training, the selected domains and splits are fixed. No claim about every possible published method.
