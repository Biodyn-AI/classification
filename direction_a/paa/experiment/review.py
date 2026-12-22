"""Hold class counts fixed and repeat the main comparison on fresh partitions.

Run in a flat GPU workspace using the files listed in review_inputs.sha256.
The within-class shuffle needs hidden labels and is a diagnostic only.
"""
import time

import numpy as np
import torch

from evaluate import NEW, PRIOR, episodes, measure, prepare, tie
from fair import load
from purchase import reveal


def permuted_orders(labels, order, rng):
    """Apply a uniform, independent permutation inside each true class per draw."""
    permuted = np.empty_like(order)
    for row, y in enumerate(labels):
        mapping = np.arange(len(y))
        for label in np.unique(y):
            ids = np.flatnonzero(y == label)
            mapping[ids] = rng.permutation(ids)
        permuted[row] = mapping[order[row]]
    return permuted


def repartition(y, test, domain_index, repeat):
    rng = np.random.default_rng([936401, domain_index, repeat])
    classes = rng.permutation(np.unique(y))
    for start in range(0, len(classes)-19, 20):
        group = classes[start:start+20]
        lookup = np.full(y.max()+1, -1)
        lookup[group] = np.arange(20)
        held = np.concatenate([rng.choice(np.flatnonzero(test & (y == label)), 10,
                                          replace=False) for label in group])
        pool = np.flatnonzero(~test & (lookup[y] >= 0))
        ix = np.stack([rng.permutation(pool)[:120] for _ in range(8)])
        yield ix, held, lookup


def predict(nets, g, c, m, truth, full=False):
    outputs = {}
    for key in ('graph', 'pairs', 'ref'):
        scores = [model(g, c, m) for model in nets[key]]
        outputs[key] = sum(scores)/len(scores)
        if key == 'ref':
            outputs['three'] = sum(scores[:3])/3
    mix = (outputs['graph'] + outputs['pairs'])/2
    heads = [mix, outputs['ref']]
    if full:
        heads.extend([outputs['graph'], outputs['three']])
    missing = m.sum(1) == 0
    logits = torch.stack([tie(s, missing) + .1*missing[:, None, :] for s in heads])
    return measure(logits, missing, truth)


@torch.inference_mode()
def run():
    start = time.monotonic()
    device = 'cuda'
    nets = load(device)
    paired = dict(domains=PRIOR+NEW, budgets=[20,30], heads=['mix','six'])
    repeats = dict(domains=NEW, heads=['mix','six','graph','three'])
    with np.load('orders.npz') as orders:
        for index, name in enumerate(PRIOR+NEW):
            with np.load(name+'.npz') as raw:
                x, y, test = raw['x'], raw['y'], raw['test']
            stage = 'prior20' if name in PRIOR else 'main20'
            selected = orders[stage+'_'+name].astype(np.int64)
            if name in NEW:
                partitions = []
                for repeat in range(3):
                    groups = []
                    for ix, held, lookup in repartition(y, test, NEW.index(name), repeat):
                        pool, z, m = prepare(x, y, ix, held, lookup, 20, 20, device)
                        truth = torch.tensor(lookup[y[held]], device=device)
                        values = predict(nets, pool@pool.mT, z@pool.mT, m, truth, True)
                        absent = (m.sum(1) == 0).sum(-1)
                        values = torch.cat([values, absent[:,None,None].expand(-1,4,1)], -1)
                        groups.append(values.cpu().numpy())
                    partitions.append(np.stack(groups))
                repeats[name] = np.stack(partitions)
            records = []
            for cid, batches, held, lookup in episodes(x, y, test, name, 20, False, 32):
                queue = batches['random']
                pool, z, _ = prepare(x, y, queue, held, lookup, 20, 0, device)
                truth = torch.tensor(lookup[y[held]], device=device)
                labels = lookup[y[queue]]
                answers = torch.tensor(labels, device=device)
                g, c = pool@pool.mT, z@pool.mT
                rng = np.random.default_rng([736991, index, cid])
                original = selected[cid]
                variants = [original] + [permuted_orders(labels, original, rng) for _ in range(4)]
                accuracies = []
                for ids in variants:
                    np.testing.assert_array_equal(np.take_along_axis(labels, ids, 1),
                                                  np.take_along_axis(labels, original, 1))
                    purchases = torch.tensor(ids, device=device)
                    by_budget = []
                    for b in paired['budgets']:
                        m = reveal(answers, purchases[:,:b], 20)
                        by_budget.append(predict(nets, g, c, m, truth)[:,:,0])
                    accuracies.append(torch.stack(by_budget, 1))
                records.append(torch.stack(accuracies, 2).cpu().numpy())
            paired[name] = np.stack(records)
            print(name, paired[name].shape, round(time.monotonic()-start,1), flush=True)
    np.savez_compressed('within.npz', **paired)
    np.savez_compressed('repeats.npz', **repeats)


if __name__ == '__main__':
    run()
