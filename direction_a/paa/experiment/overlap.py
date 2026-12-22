"""Post hoc feature-similarity diagnostics, with scores reported as fractions.

Run without arguments for the archive-only CPU analysis. Use --extract CACHE_DIR
to rebuild overlap.npz from the seven uncentered feature caches. A cosine
threshold flags similar features, not necessarily duplicate source items.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence import MANY, PRIMARY, contrast, save


def draw_maxima(x, target, draws):
    """Maximum query-to-candidate cosine for each full 120-row candidate pool."""
    pool = np.unique(draws)
    peak = (x[target] @ x[pool].T).max(0)
    return peak[np.searchsorted(pool, draws)].max(1)


def mutual_counts(a, ay, b, by, thresholds, block=500):
    """Count reciprocal nearest rows and distinct class pairs above each cutoff."""
    forward = np.empty(len(a), int)
    score = np.empty(len(a))
    reverse = np.empty(len(b), int)
    best = np.full(len(b), -np.inf)
    for i in range(0, len(a), block):
        sims = a[i:i+block] @ b.T
        forward[i:i+block] = sims.argmax(1)
        score[i:i+block] = sims.max(1)
        peak = sims.max(0)
        update = peak > best  # Retain the earliest tied index, as with argmax.
        reverse[update] = i + sims[:, update].argmax(0)
        best[update] = peak[update]
    mutual = reverse[forward] == np.arange(len(a))
    counts = []
    for threshold in thresholds:
        hit = mutual & (score >= threshold)
        pairs = set(zip(ay[hit], by[forward[hit]]))
        counts.append((hit.sum(), len(pairs)))
    return np.array(counts)


def extract(cache, main):
    from evaluate import episodes

    def load(name):
        with np.load(cache / (name + '.npz')) as raw:
            x, y, test = raw['x'], raw['y'], raw['test']
        vectors = x.astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors, y, x, test

    arrays = {}
    for d in main['domains']:
        vectors, y, x, test = load(d)
        missing = main[d + '_missing'][:, :, 0]
        peaks = []
        for gid, ix, target, lookup in episodes(x, y, test, d, 20, False, missing.shape[1]):
            draws = ix['random']
            counts = [20 - len(set(row)) for row in lookup[y[draws[:, :20]]]]
            np.testing.assert_array_equal(counts, missing[gid])
            peaks.append(draw_maxima(vectors, target, draws))
        arrays[d] = np.stack(peaks)
    a, ay = load('cifarfs')[:2]
    b, by = load('fc100')[:2]
    thresholds = np.array([.95, .98])
    counts = mutual_counts(a, ay, b, by, thresholds)
    np.savez_compressed(HERE / 'overlap.npz', **arrays, cifar_thresholds=thresholds,
                        cifar_counts=counts)


def omit_cifar(values, names):
    controls = [i for i, name in enumerate(names) if name not in ('mix', 'graph', 'pairs')]
    for omitted in ('cifarfs', 'fc100'):
        mean = np.mean([v for d, v in values.items() if d != omitted], axis=0)
        j = max(controls, key=lambda i: mean[i])
        mix = mean[names.index('mix')]
        yield dict(omitted=omitted, control=names[j], mix=mix, baseline=mean[j], gain=mix-mean[j])


def summarize(main, overlap):
    domains = main['domains']
    scores, eligible = [], []
    ref = 'wide_six+0.1'
    j, k = [list(main['names']).index(name) for name in (PRIMARY, ref)]
    for d in domains:
        acc = main[d][:, :, 0, :, 0].astype(float)
        scores.append(np.stack([acc[..., j], acc[..., k], acc[..., j]-acc[..., k]], axis=-1))
        eligible.append(main[d + '_missing'][:, :, 0] > 0)
        assert overlap[d].shape == eligible[-1].shape and np.isfinite(overlap[d]).all()
    rows = []
    for threshold in (None, .999, .995, .99, .98):
        keep = [ok & (overlap[d] < (threshold or np.inf)) for d, ok in zip(domains, eligible)]
        dropped = {'drop_'+d: (ok & ~mask).sum() for d, ok, mask in zip(domains, eligible, keep)}
        mean, low, high = contrast(scores, keep)
        rows.append(dict(test='primary_accuracy', threshold=threshold, kept=sum(m.sum() for m in keep),
                         **dropped, control=ref, mix=mean[0], baseline=mean[1], gain=mean[2],
                         low=low[2], high=high[2]))
    for threshold, (pairs, classes) in zip(overlap['cifar_thresholds'], overlap['cifar_counts']):
        rows.append(dict(test='cifar_mutual', threshold=threshold, mutual_pairs=pairs, class_pairs=classes))
    for tag in ('standard', 'fold'):
        with np.load(HERE / (tag + '.npz')) as raw:
            m = list(raw['metrics']).index('oscr')
            for i, shots in enumerate(raw['shots']):
                values = {d: raw[d][:, i, :, m].mean(0, dtype=float) for d in raw['domains']}
                for row in omit_cifar(values, list(raw['names'])):
                    rows.append(dict(test=tag+'_oscr', shots=shots, **row))
    fields = dict.fromkeys((key for row in rows for key in row), '')
    save(HERE / 'overlap.csv', [fields | row for row in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path, metavar='CACHE_DIR')
    args = parser.parse_args()
    with np.load(MANY / 'main20.npz') as main:
        if args.extract:
            extract(args.extract, main)
        with np.load(HERE / 'overlap.npz') as overlap:
            summarize(main, overlap)
