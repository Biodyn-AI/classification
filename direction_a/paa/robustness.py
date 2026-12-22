"""Post hoc paired sensitivity checks. All gains and limits are fractions."""
import numpy as np
from evidence import ABLATIONS, MANY, PRIMARY, contrast, save


def select_control(margins, equal_groups=False):
    """Choose one pooled rival using group means of proposed minus rival."""
    means = (np.concatenate(margins).mean(0) if equal_groups else
             np.mean([a.mean(0) for a in margins], 0))
    best = means.argmin()
    return best, means[best]


def bootstrap_best(margins, repeats=20000):
    """Resample groups inside each domain with identical counts for every rival."""
    rng = np.random.default_rng(42)
    pooled = np.zeros((repeats, margins[0].shape[1]))
    for domain in margins:
        n = len(domain)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
        pooled += counts @ domain / n
    return pooled.min(axis=1) / len(margins)


def comparison_rows(stage, budget, terms, arrays, masks=None):
    if masks is None:
        masks = [np.ones(a.shape[:2], dtype=bool) for a in arrays]
    means, low, high = contrast(arrays, masks)
    counts = np.concatenate([mask.sum(1) for mask in masks])
    totals = np.concatenate([(a * mask[..., None]).sum(1) for a, mask in zip(arrays, masks)])
    group = totals[counts > 0] / counts[counts > 0, None]
    for j, term in enumerate(terms):
        yield dict(stage=stage, budget=budget, comparison=term, omitted="", best_control="",
                   groups=len(counts), draws=counts.sum(), eligible_groups=len(group),
                   positive_groups=(group[:, j] > 0).sum(), min_group=group[:, j].min(),
                   max_group=group[:, j].max(), gain=means[j], low=low[j], high=high[j],
                   limits="paired_t")


def primary_rows():
    with np.load(MANY / "main20.npz") as raw:
        names = raw["names"].tolist()
        domains = raw["domains"].tolist()
        rivals = [s for s in names if not s.startswith(ABLATIONS)]
        assert len(rivals) == 42 and all((raw[d + "_missing"][:, :, 0] > 0).all() for d in domains)
        scores = [raw[d][:, :, 0, :, 0].astype(float) for d in domains]
    gaps = [a[:, :, [names.index(PRIMARY)]] - a[:, :, [names.index(s) for s in rivals]]
            for a in scores]
    matched = [a[:, :, [rivals.index("wide_six+0.1")]] for a in gaps]
    yield from comparison_rows("main20", 20, ["mix_minus_six"], matched)

    # All groups have the same number of eligible draws at this endpoint only.
    margins = [a.mean(1) for a in gaps]
    for mode, omit in [("bootstrap_best", ""), ("equal_groups_best", "")] + [
            ("leave_one_out_best", d) for d in domains]:
        keep = [i for i, d in enumerate(domains) if d != omit]
        best, gain = select_control([margins[i] for i in keep], mode == "equal_groups_best")
        selected = [gaps[i][:, :, [best]] for i in keep]
        row, = comparison_rows("main20", 20, [mode], selected)
        row.update(omitted=omit, best_control=rivals[best], gain=gain, low="", high="", limits="")
        if mode == "bootstrap_best":
            lo, hi = np.quantile(bootstrap_best(margins), [.025, .975])
            row.update(low=lo, high=hi, limits="bootstrap_percentiles")
        yield row


def branch_rows(k):
    stage = f"main{k}"
    with np.load(MANY / (stage + ".npz")) as raw:
        methods = raw["names"].tolist()
        graph, ref, mix = [methods.index(s) for s in ("wide_graph+0.1", "wide_ref+0.1", PRIMARY)]
        for j, b in enumerate((k, 2 * k)):
            gaps, masks = [], []
            for d in raw["domains"]:
                a = raw[d][:, :, j].astype(float)
                diff = a[:, :, graph] - a[:, :, mix]
                gaps.append(np.stack([a[:, :, graph, 0] - a[:, :, ref, 0],
                                      diff[..., 0], diff[..., 1], diff[..., 3]], axis=-1))
                masks.append(raw[d + "_missing"][:, :, j] > 0)
            terms = ["graph_minus_ref3", "graph_minus_mix", "graph_minus_mix_detection",
                     "graph_minus_mix_false_alarm"]
            yield from comparison_rows(stage, b, terms, gaps, masks)


def allocation_effects(mix30, mix40, six30, six40):
    mix, six = mix30 - mix40, six30 - six40
    return np.stack([mix, six, mix30 - six30, mix - six], axis=-1)


def savings_rows(stage):
    with np.load(MANY / (stage + ".npz")) as raw, np.load(MANY / ("save_" + stage + ".npz")) as saved:
        mix, six = [raw["names"].tolist().index(s) for s in (PRIMARY, "wide_six+0.1")]
        mix30, six30 = [saved["names"].tolist().index(s) for s in ("mix_30", "six_30")]
        assert raw["configs"][1] == "double"
        gaps = []
        for d in raw["domains"]:
            random = raw[d][:, :, 1, :, 0].astype(float)
            selected = saved[d][..., 0].astype(float)
            gaps.append(allocation_effects(selected[..., mix30], random[..., mix],
                                          selected[..., six30], random[..., six]))
    terms = ["mix_30_minus_40", "six_30_minus_40", "mix_minus_six_30", "mix_gain_minus_six_gain"]
    yield from comparison_rows(stage, 30, terms, gaps)


if __name__ == "__main__":
    rows = list(primary_rows())
    for k in (5, 10, 20, 30, 50):
        rows.extend(branch_rows(k))
    for stage in ("main20", "prior20", "hard20"):
        rows.extend(savings_rows(stage))
    save("robustness.csv", rows)
