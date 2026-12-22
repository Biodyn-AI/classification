# Additional fixed-embedding comparisons

[recent.py](recent.py) takes normalized features of the candidate pool and evaluation queries, plus one-hot labels for the paid rows. Each task has a positive support budget, constant within a batch. Unsupported ID columns are placeholders. Ignore those columns for represented-class decisions. Larger novelty scores indicate that a query is less likely to belong to a represented class. The script never reads the true labels of unpaid examples. Only rows of the supplied pool influence adaptation. Including every test query in that pool defines the transductive protocol. Keeping the queries outside the pool defines the independent-query protocol.

## ROLE

[Deng, Li, Gao and Du (ICSPCC 2026)](https://arxiv.org/abs/2607.26607) introduced ROLE for few-shot open-set audio classification. We ported the [authors' implementation](https://github.com/Gostyan/ROLE/blob/d086907eca7e391cd99e245f787fde8238fe5b0c/models/role.py) to batched tensor operations. Its original modality is audio. Here the two phases operate on the same image or text features as the other methods.

1. Estimate each represented class prototype from its labeled examples. Run three iterations assigning unlabeled pool rows to prototypes, downweighting uncertain assignments and re-estimating the prototypes. The cosine multiplier is 15. The inlier temperature is 0.2. The unknown fraction prior is fixed at 0.5. We never estimate it from target answers.
2. Re-center the normalized inputs at the pool mean and optimize the prototypes with three Adam steps at 0.001. The objective combines support cross entropy, inlier-weighted conditional entropy with coefficient 0.1 and negative inlier-weighted marginal entropy with coefficient 1. The released code's inlier weights stay fixed for these three steps. We use explicit gradients and normalize after each step.

The novelty score is the published rejection logit, a constant minus the log-sum-exp of supported logits. The constant is the log of twice the represented class count for this prior. Applying a sigmoid recovers the original rejection probability. This gives the same ranking in exact arithmetic.

## MIV class pooling on a single vector

[Xu, Frank and Holmes (Machine Learning 115, article 269, 2026)](https://doi.org/10.1007/s10994-026-07146-3) use multi-instance verification to classify queries against bags of support features. Our label **CAP** identifies an adaptation of their second-level class pooling. The [full image method](https://github.com/xxweka/MIV-head/blob/b6e977f2fa74778eef298bca3fdb8aee09967f81/mivhead.py) uses intermediate feature blocks, patch aggregation and extra augmented images for support adaptation. Those inputs are unavailable under a single frozen vector per example. This comparison therefore cannot establish a ranking against the complete MIV-head pipeline.

We treat the one global vector as a single block and the original support vectors as the training queries. A single labeled example can then attend to itself, a limitation that is particularly relevant at one shot. We preserve the class-level layer normalization, shared projections, sigmoid co-excitation, residual connections and query-dependent attention over each represented class. As in the [released CAP implementation](https://github.com/xxweka/MIV-head/blob/b6e977f2fa74778eef298bca3fdb8aee09967f81/fsc_modeling.py), each attention head spans 64 coordinates. Softmax weights use negative L1 distances scaled by 0.1 divided by the square root of 0.72676 times 64. Centering the query and class vectors at the mean class vector precedes a cosine comparison at temperature 0.1.

The [optimization defaults](https://github.com/xxweka/MIV-head/blob/b6e977f2fa74778eef298bca3fdb8aee09967f81/config_args.py) give 40 support-only SGD steps at learning rate 0.3 with momentum 0.9 and no weight decay. Every task has separate parameters initialized identically, using seed 461 and the standard PyTorch linear-layer uniform distribution. For open-set use, we add a [negative maximum-logit score](https://arxiv.org/abs/2110.06207). The released MIV-head is a closed-set classifier.

## Checks

Run `python -B -m pytest -q -p no:cacheprovider recent_checks.py` with PyTorch and pytest. The [checks](recent_checks.py) compare ROLE with per-task automatic differentiation and CAP with direct per-class attention, including parameter gradients and independent fits. They test unequal shot counts, missing IDs, permutations and query independence.

A separate CPU spot check compared the ports to the linked implementations on synthetic unit vectors of dimension 768 with 120 rows. The three pairs of support size and represented class count were (10, 10), (50, 10) and (20, 13). For ROLE the largest absolute differences over all 280 unpaid queries were below 0.000003 for class probabilities and 0.000001 for novelty probabilities. For CAP we used the released class-level modules with the same initial weights, the same single-vector constraint and 40 steps. All 60 top-ID predictions agreed, with a largest absolute logit difference below 0.000001. This checks the class-level port alone.
