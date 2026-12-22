# Choosing which examples to label

The [five controls](acquisition_controls.py) use exactly the same randomly ordered candidate pool. They see no labels, category names, query embeddings or query labels. Each method proposes a single batch of **b distinct indices**. It cannot change its choices after seeing a label. Compare them on all matched draws, including any that achieve complete coverage. Conditioning on incomplete coverage separately for each policy would change the comparison population.

Call `select(x,b)` on a PyTorch tensor with shape batch × pool size × feature dimension. The experiment normalizes each frozen embedding, subtracts its pool's mean of normalized embeddings and normalizes again. Pass those prepared vectors as `x`. Set the PyTorch seed before selecting to reproduce the clustering initializations on the same device and software stack. Each returned entry has shape batch × b.

| Key | Selection rule |
|---|---|
| `random` | Take the first b entries in the shuffled pool. |
| `kcenter` | Begin with the first entry. Repeatedly pick the point farthest from its closest selected neighbor. We use the greedy [core-set rule of Sener and Savarese](https://arxiv.org/abs/1708.00489) on frozen unit features. Minimizing the largest cosine is equivalent to maximizing the nearest Euclidean distance here. |
| `facility` | Maximize the [facility location objective](https://submodlib.readthedocs.io/en/latest/functions/facilityLocation.html) greedily. Sum over the entire pool the maximum similarity to a selected entry. Use one plus cosine as the similarity and zero coverage before the first selection. Each choice maximizes the increase in that sum. |
| `kmeans` | Make b clusters. Pick the member closest to each cluster's arithmetic mean. This also minimizes the sum of squared distances to members of that cluster. |
| `typiclust` | Use the same clusters. Within each, pick the member with the lowest average Euclidean distance to its nearest neighbors in that cluster. Use up to 20 other members. A singleton represents itself. |

The two clustering controls share eight independent [k-means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) initializations per pool. Each draws its first seed uniformly and later seeds with probabilities proportional to squared distance to the nearest seed. Each run performs 20 rounds of Euclidean centroid updates and reassignment. Keep the final partition with smallest within-cluster sum of squared errors, recomputing centroids for the comparison. Each budget gets its own partition.

This adapts [TypiClust from Hacohen, Dekel and Weinshall](https://proceedings.mlr.press/v162/hacohen22a.html) to the shared frozen encoder and small pools. We retain small clusters because 120 examples divided among 40 clusters average just three members each. The paper's implementation screens out small clusters and can make multiple purchases in larger ones. The comparison here tests the density criterion given the same cluster allocation as the centroid control.

Ties for a maximum or minimum use the first index. If a cluster is empty after an assignment it stays empty and the corresponding selection slot takes the first unused pool row after all nonempty clusters have representatives. Feature duplicates can trigger this fallback. All selected rows are distinct even if all vectors coincide.

Run `python -B -m pytest -q -p no:cacheprovider acquisition_checks.py` from this directory. The [checks](acquisition_checks.py) compare greedy scores with recomputing the full objective, verify final cluster assignments against explicit centroid distances on a small example and check both representative rules on separated clusters. They include repeated features, seed replay and complete-pool budgets.

The [batch experiment](purchase.py) also evaluates [MaxHerding](https://arxiv.org/abs/2407.12212) with Gaussian widths 0.25, 0.5 and 1. Greedy facility location uses the Gaussian kernel in place of the shifted cosine. The [learned rule](acquisition_net.py) receives the pool and a binary mask of previous choices, without any purchased answers. Its auxiliary edge target is same-class membership. The two action targets are the marginal change in nearest-neighbor accuracy and coverage of an ID not purchased yet. The [budget follow-up](savings_plan.md) uses the strongest Gaussian setting from the 20-class experiment.
