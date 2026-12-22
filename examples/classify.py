"""Choose seven labels, predict ten class IDs and rank queries for review."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direction_a/incomplete/many"))
from predict import choose, decide, fit


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    classes = 10
    centers = rng.normal(size=(classes, 128))
    pool_ids = rng.permutation(np.repeat(np.arange(classes), 12))
    pool = centers[pool_ids] + rng.normal(scale=1.5, size=centers[pool_ids].shape)
    # Draw a new query for each class, with row index equal to its true ID.
    queries = centers + rng.normal(scale=1.5, size=centers.shape)

    # In a real task, obtain labels only for the selected rows.
    paid = choose(pool, budget=7)
    labels = pool_ids[paid]
    missing = np.setdiff1d(np.arange(classes), labels)
    forecast = fit(pool, paid, labels, classes=classes)

    # Missing IDs have equal scores. Break ties with a seeded uniform draw.
    predicted = decide(forecast(queries), rng)
    # Sum unadjusted scores for review. These weights are uncalibrated.
    mass = forecast(queries, missing_offset=0)[:, missing].sum(axis=1)

    print("Paid rows", *paid)
    print("Missing IDs", *missing)
    print("True ID   Predicted ID   Missing mass")
    for true_id in np.argsort(-mass):
        print(f"{true_id:7d}   {predicted[true_id]:12d}   {mass[true_id]:12.3f}")


if __name__ == "__main__":
    main()
