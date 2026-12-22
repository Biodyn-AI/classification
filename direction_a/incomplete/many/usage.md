# Predicting a fixed set of class IDs with incomplete labels

Run Python from the directory containing this guide with NumPy and PyTorch 2.4 or newer. This directory includes six trained networks and runs on CPU. Supply embeddings from a single frozen encoder for both candidates and queries. The encoder is separate.

~~~python
import numpy as np
from predict import fit, decide

# Smoke test. Replace these arrays with embeddings and observed labels.
rng = np.random.default_rng(42)
pool = rng.normal(size=(120, 768))
queries = rng.normal(size=(8, 768))
indices = rng.choice(120, size=20, replace=False)
labels = rng.integers(20, size=20)

forecast = fit(pool, indices, labels, classes=20)
scores = forecast(queries)
predicted = decide(scores, rng)
missing = np.setdiff1d(np.arange(20), labels)
print(predicted, np.isin(predicted, missing))
~~~

Pass the **full** class count, including classes absent from the labels. Map IDs to integers from zero through `classes - 1`. Each index identifies a distinct pool row whose label is available. You need at least one such row. Keep queries outside the pool. You can reuse the same forecast function for independent queries. Fit again if you add labels or change the pool.

The main evaluation uses 120 candidate rows and 20 randomly acquired labels across 20 classes. Training used 5 to 30 classes and pools of 60, 90 or 120 rows. Fifty classes tests extrapolation. Match the encoder and label acquisition strategy to your validation cases before deploying.

Each score row sums to one. These weights serve as decision scores and have no probability calibration guarantee. The default adds 0.1 to each missing ID's logit. Use `forecast(queries, missing_offset=0)` to disable this adjustment. When several IDs are missing, their scores tie exactly. `decide` breaks ties uniformly. Choosing a particular missing ID reliably needs extra information such as a labeled example. If flagging uncertain cases for review, keep the full set of missing IDs whenever a missing ID wins.

## Choosing the examples to label

If you control the labeling budget, run this step before acquiring any labels. This [Gaussian MaxHerding](https://arxiv.org/abs/2407.12212) rule uses only the candidate features. Width 0.5 was selected after the exploratory 20-class experiment. Index order breaks exact ties. It works best to start with a shuffled pool.

~~~python
from predict import choose
indices = choose(pool, budget=25)
# Obtain the real labels for these indices in this order before calling fit.
~~~

If you already have labels, use their actual indices with fit and skip choose. To score novelty separately from the top ID, use the unadjusted missing mass.

~~~python
missing_mass = forecast(queries, missing_offset=0)[:, missing].sum(1)
~~~

This score can rank examples for review. Choose any review threshold on representative validation cases. It is possible for the missing mass to be high while the best individual guess is a familiar ID. The CPU routine materializes a square similarity matrix, so it is designed for small candidate pools.
