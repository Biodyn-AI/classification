# Independent-query comparisons with variable class counts

The [two implementations](rivals.py) fit their task-specific parameters or assignments with the labeled and unlabeled candidate pool. The original methods use the test batch for adaptation. Our held-out queries only receive predictions. Consequently the comparison tests these methods under the present deployment protocol. It does not reproduce a published benchmark result.

## EOL

[Ochal et al.](https://arxiv.org/abs/2408.02052) separate the probability of being an inlier from classification among inlier labels. We used the [released implementation](https://github.com/mattochal/enhanced-outlier-logits/blob/717b82fc79dc76b879dbb66ac94ffbd69295e106/src/all_in_one/eol.py) and [default configuration](https://github.com/mattochal/enhanced-outlier-logits/blob/717b82fc79dc76b879dbb66ac94ffbd69295e106/configs/detectors.yaml) as the specification.

Let R count the represented IDs. Initialize their prototypes as support means. Each class gets a learned log-scale and shift initialized to zero. The inlier logits are ten times the shifted and scaled cosines. An additional constant logit log(2R) represents novelty. Appending it before a softmax gives the same inlier probabilities as the released product of a sigmoid and a conditional softmax. This form uses the default balance of 0.5. We retain this fixed setting regardless of class coverage, without estimating it from query labels.

The objective combines support cross entropy, conditional entropy on the unpaid pool and a weighted marginal penalty, each with coefficient one. We preserve the code's weighting by the floor of mean shot count over represented classes. This extends the procedure to unequal support counts. Class centers use all paid examples of each class. We perform 50 coordinate-wise Adam updates at a step size of 0.01, with first and second moment factors 0.9 and 0.999 and epsilon 1e-8. Coordinate-wise Adam requires feature coordinates, which is why the interface includes the original normalized embeddings as well as their dot products.

Novelty is the outlier log odds from the adapted prototypes. This monotone transformation preserves the ranking of the published outlier score. A final refinement recomputes represented prototypes as weighted means of all pool items using their estimated joint inlier probabilities. Queries receive logits from these refined prototypes and the adapted scales and shifts.

## LaplacianShot with a maximum-logit detector

[Ziko et al., ICML 2020](https://arxiv.org/abs/2006.15486) use neighbors to refine local class probabilities. We follow the authors' [assignment update](https://github.com/imtiazziko/LaplacianShot/blob/5de261226f6904379cff4cc5a1d183e309934809/src/lshot_update.py) with a directed graph on the unpaid pool. Each point has up to three other nearest neighbors by cosine similarity, with equal shares for ties at the boundary. The class means are unit-normalized to keep the scores comparable across unequal shot counts. We omit the optional prototype rectification and use a fixed iteration count.

Initialize with the softmax of negative squared distances to the represented prototypes. For 20 iterations, add 0.7 times the sum of neighboring probability vectors to those initial logits and take the softmax again. We use the [one-shot open-set comparison setting](https://github.com/ebennequin/few-shot-open-set/blob/9240a4e630874c50459e069db609db9163a81c03/configs/classifiers.yaml) for all coverage levels. Each independent query applies this rule once using the final unpaid-pool assignments. The original LaplacianShot is a closed-set classifier. We pair it with the [maximum-logit detector of Vaze et al.](https://arxiv.org/abs/2110.06207), using the negative maximum adjusted logit as novelty.

## Interface and verification

Call `rivals(g,c,m,x,z)` in PyTorch with centered, normalized pool embeddings x and query embeddings z, g = x @ x.mT, c = z @ x.mT, and paid one-hot labels m of shape batch × pool size × vocabulary size. Unpaid rows of m are zero. Each result contains represented class logits and a scalar per query where larger values favor novelty. The caller must mask absent columns, choose a threshold using historical tasks and randomize uniformly among indistinguishable absent IDs if the novelty branch wins. The number of represented IDs, pool size and number of queries can vary across calls.

Run `python -B -m pytest -q -p no:cacheprovider rivals_checks.py` from this directory. The [checks](rivals_checks.py) compare EOL with a direct autograd loop and PyTorch Adam in double precision, and compare the graph updates with explicit Euclidean distances. They test independent queries, class and pool permutations, unequal support counts, an empty support and the case where every pool item has the same observed label.
