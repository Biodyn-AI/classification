"""Paired comparisons for the follow-up controls, using released outcomes only."""
from pathlib import Path

import numpy as np
from evidence import MANY, PRIMARY, columns, contrast, save

EXP = Path(__file__).resolve().parent / "experiment"
HEADS = [PRIMARY, "wide_six+0.1"]


def break_down(variants, random):
    """Split the gain by rerandomizing only the identities within each class."""
    selected = variants[:, :, 0]
    shuffled = variants[:, :, 1:].mean(axis=2)
    return np.stack((selected, shuffled, random, selected - shuffled,
                     shuffled - random, selected - random), axis=-1)


def replay_errors(discrepancies):
    """Report signed drift by domain and absolute drift across individual draws."""
    domain = np.stack([d.mean((0, 1)) for d in discrepancies])
    absolute = np.abs(np.concatenate(discrepancies))
    return np.abs(domain).max(0), absolute.max((0, 1)), absolute.mean((0, 1))


def within():
    rows = []
    terms = ["selected", "shuffled", "random", "within", "remainder", "total"]
    with np.load(EXP / "within.npz") as study:
        assert study["heads"].tolist() == ["mix", "six"]
        assert study["budgets"].tolist() == [20, 30]
        for stage in ("prior20", "main20"):
            with np.load(MANY / f"{stage}.npz") as baseline, np.load(MANY / f"save_{stage}.npz") as old:
                assert baseline["configs"].tolist() == ["random", "double"]
                for i, b in enumerate(study["budgets"]):
                    pairs, discrepancies = [], []
                    ids = [list(baseline["names"]).index(h) for h in HEADS]
                    selected_names = HEADS if b == 20 else ["mix_30", "six_30"]
                    selected_ids = [list(old["names"]).index(h) for h in selected_names]
                    for domain in baseline["domains"]:
                        variants = study[domain][:, :, i].astype(float)
                        assert variants.shape[1:] == (32, 5, 2)
                        random = baseline[domain][:, :, i, :, 0][:, :, ids].astype(float)
                        pairs.append(break_down(variants, random))
                        original = old[domain][:, :, selected_ids, 0].astype(float)
                        discrepancies.append(variants[:, :, 0] - original)
                    domain_gap, worst, mean_abs = replay_errors(discrepancies)
                    for head, name in enumerate(study["heads"]):
                        stats = contrast([v[:, :, head] for v in pairs])
                        rows.append(dict(stage=stage, selected_b=b, random_b=20*(i+1), head=name,
                                         rerun_max_domain_gap=domain_gap[head],
                                         rerun_max_draw_gap=worst[head],
                                         rerun_mean_abs_gap=mean_abs[head],
                                         **columns(terms, stats)))
    save("within.csv", rows)


def partitions():
    rows = []
    with np.load(EXP / "repeats.npz") as study:
        assert study["heads"].tolist() == ["mix", "six", "graph", "three"]
        for i in range(3):
            values, masks = [], []
            for name in study["domains"]:
                scores = study[name][i].astype(float)
                ok = scores[:, :, 0, -1] > 0
                masks.append(ok)
                mix, six, graph, three = scores[..., 0].transpose(2, 0, 1)
                values.append(np.stack((mix, six, graph, three, mix-six, graph-three, graph-mix), -1))
            fields = ["mix","six","graph","three","mix_six","graph_three","graph_mix"]
            rows.append(dict(partition=i+1, eligible=sum(m.sum() for m in masks),
                             **columns(fields, contrast(values, masks))))
    save("repeats.csv", rows)


if __name__ == "__main__":
    within()
    partitions()
