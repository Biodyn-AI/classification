"""One-thread CPU timing of the distributed predictor on synthetic features."""
from time import perf_counter_ns

import numpy as np
import torch

from predict import choose, fit

torch.set_num_threads(1)
rng = np.random.default_rng(42)
pool = rng.normal(size=(120, 768)).astype('float32')
queries = rng.normal(size=(200, 768)).astype('float32')
paid = np.arange(20)
labels = rng.integers(20, size=20)
assert len(np.unique(labels)) < 20
predict = fit(pool, paid, labels, classes=20)
batch = predict(queries)
np.testing.assert_allclose(batch.sum(1), 1, atol=1e-6)
np.testing.assert_allclose(batch[:1], predict(queries[:1]), atol=1e-6)
assert len(np.unique(choose(pool, 30))) == 30

print(torch.__version__)
for name, operation in [
        ('choose30', lambda: choose(pool, 30)),
        ('fit', lambda: fit(pool, paid, labels, classes=20)),
        ('one', lambda: predict(queries[:1])),
        ('batch200', lambda: predict(queries))]:
    times = []
    for _ in range(35):
        start = perf_counter_ns()
        operation()
        times.append((perf_counter_ns() - start) / 1e6)
    print(name, np.percentile(times[5:], [25, 50, 75]).round(3))
