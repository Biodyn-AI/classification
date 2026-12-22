# Data and model guide

The repository includes per-episode scores, class counts, acquisition orders, fitted prediction heads and derived tables. These suffice to recalculate the reported comparisons on CPU. To draw new episodes or retrain the classifiers, obtain the source data and frozen encoders separately. The [project README](../README.md) links to the reproduction instructions. Keep downloaded examples, embeddings and encoder checkpoints outside the repository.

## Read the primary result

Run from the repository root with NumPy. Each domain has a different number of disjoint class groups. The paper averages eligible draws within a domain, then weights the five domains equally.

```python
import numpy as np

with np.load("direction_a/incomplete/many/main20.npz", allow_pickle=False) as scores:
    config = scores["configs"].tolist().index("random")
    model = scores["names"].tolist().index("wide_mix+0.1")
    metric = scores["metrics"].tolist().index("accuracy")
    means = []
    for domain in scores["domains"]:
        eligible = scores[domain + "_missing"][:, :, config] > 0
        values = scores[domain][:, :, config, model, metric]
        means.append(values[eligible].mean(dtype=np.float64))
    print(f"{np.mean(means):.2%}")  # 43.05%
```

Substitute `wide_six+0.1` for the matched six-network comparator (41.87%). The 1,856 draws share 58 groups of classes and their queries. Use [group-level paired estimates](../direction_a/incomplete/many/statistics_many.py) for intervals.

## Array dictionary

Paths below use [many](../direction_a/incomplete/many/) for the original experiments and [paa](../direction_a/paa/) for the additional analyses. Each NPZ contains named NumPy arrays. Use the embedded labels for axis order. Read scores as fractions and multiply differences by 100 for percentage points.

| File | Array for each domain | Interpretation |
|---|---|---|
| `many/main{5,10,20,30,50}.npz`, `hard20.npz`, `prior20.npz`, `dino20.npz` | group × draw × config × method × metric | The keys `domains`, `configs`, `names` and `metrics` identify the labels. The companion `<domain>_missing` array has the first three axes and stores the number of unrepresented IDs. |
| `paa/pool_counts.npz` | group × draw × 20 IDs | Counts in the full 120-row candidate pool before purchase. Each vector sums to 120 and aligns with `main20`. |
| `many/buy_*.npz` | group × draw × budget × method × 2 | The last two values are balanced accuracy and missing ID count. Read budgets from `budgets` and classifier-policy combinations from `names`. |
| `many/save_*.npz` | group × draw × method × 2 | Same two values for Gaussian MaxHerding. Methods use 20 labels unless suffixed `_25` or `_30`. |
| `many/orders.npz`, `many/cpu_ids.npz` | group × draw × 30 positions | Zero-based purchase order within each shuffled pool. GPU keys use `<stage>_<domain>`. CPU keys use the main 20-class domains. `cpu_replay.npz` holds the paired scores and counts at 20, 25 and 30 purchases. |
| `paa/experiment/recent_fixed.npz`, `stability.npz` | group × draw × method × 5 | Additional controls and ablations on the original 20-label draws. The last axis follows `main20`. |
| `paa/experiment/overlap.npz` | group × draw | Maximum query-to-candidate cosine at the main endpoint. The two rows of `cifar_counts` record numbers of mutual nearest pairs and distinct class pairs for the two `cifar_thresholds`. |
| `paa/experiment/within.npz` | group × draw × 2 budgets × 5 orders × 2 heads | Balanced accuracy for the original selected order and four permutations within classes. Each draw uses the same permutation for both budgets. |
| `paa/experiment/repeats.npz` | 3 partitions × group × 8 draws × 4 heads × 6 values | Five metrics in the order used by `main20`, followed by the number of unrepresented IDs. Each partition redraws groups, queries and candidate pools from the original splits. |
| `paa/experiment/standard.npz`, `fold.npz` | episode × shot count × method × metric | Read `shots`, `names` and `metrics`. Each split has 600 full-batch episodes or 640 folded episodes, each at one and five shots. |

**Fixed IDs.** `random` and `double` reveal the first *K* or *2K* labels of the same candidate order for *K* classes. Main classification reports keep draws missing at least one ID. Acquisition and finite-pool analyses keep all draws. The DINOv2 configurations `one` and `five` give balanced support. The `_pool` variants add unpaid examples. Each group uses 32 draws, or 96 for DINOv2.

[Scoring](../direction_a/incomplete/many/evaluate.py) splits credit equally among tied winners. `accuracy` is balanced exact-ID accuracy. For queries from unrepresented classes, `detection` credits any missing ID and `correct_name` credits only the correct ID. On represented queries, `false_alarm` measures predictions of a missing ID and `known_accuracy` measures exact accuracy including those errors. Undefined conditional rates for complete support are omitted in the reports.

**Open set.** Here `known_accuracy` scores the best represented ID before rejection. `auc` measures how often an unknown query ranks as more unfamiliar than a known one. `oscr` additionally requires correct classification of the known query. The [matched protocols](../direction_a/paa/experiment/extension.md) supersede the unequal-access diagnostic in `many/open.npz`.

## Reading the CSV files

| Output | How to interpret it |
|---|---|
| `many/*_report.csv`, `overview.csv` | One row per setting and method, then a summary against the best planned control. `gain_*` subtracts the row method from the fixed mixture. `comparator=1` identifies planned alternatives. |
| `many/purchases.csv`, `savings.csv`, `cpu_replay.csv` | Each gain equals the named `primary` minus the row method. For `missing`, lower is better. The `clean` panel excludes the DBpedia group containing one candidate that matched a training vector. |
| `paa/budgets.csv`, `pool_risk.csv` | Minimum annotation counts at tolerance `epsilon` and the predicted versus observed naming loss. Pool risk residuals equal observed minus expected loss. |
| `paa/components.csv`, `allocation.csv` | `total` splits into `represented` and `missing` contributions. The acquisition gain compares `b` selected labels with `random_b` random labels and splits into naming and remaining loss reductions. |
| `paa/robustness.csv`, `paa/experiment/overlap.csv` | Read the comparison and threshold columns before pooling. The bootstrap resamples whole class groups and chooses the highest scoring planned control afresh. Similarity filters drop entire draws. |
| `paa/within.csv` | The within-class effect is selected accuracy minus the average of four permutations with identical counts. The remainder is the permuted average minus the random reference. The two add to the total gain. The three replay columns report the largest absolute mean difference by domain, largest difference in any draw and average absolute difference across draws. |
| `paa/repeats.csv` | One row per new partition. The two matched controls have six and three heads, respectively. Within each partition use only incomplete draws. Reuse across partitions precludes treating them as separate datasets. |
| `paa/extended.csv`, `standard.csv`, `fold.csv` | Fixed-ID checks and open-set comparisons. `simultaneous_low` covers the 42 planned accuracy contrasts. `mc_se_*` estimates sampling error of paired differences on fixed splits. |

Most `low` and `high` fields are marginal 95% limits. A single class group per split precludes class-group intervals on the DINOv2 panel. See the [analysis code](../direction_a/paa/evidence.py) for exact weighting and exclusions.

## Models and calibration

The [CPU predictor](../direction_a/incomplete/many/predict.py) loads PyTorch state dictionaries with `weights_only=True`. The primary model averages `many_wide_graph_*.pt` and `many_wide_pairs_*.pt` logits for seeds 149, 157 and 167, then raises unsupported logits by 0.1. The six-model residual comparison adds seeds 173, 179 and 181 to the three wide reference heads. The `many_short_*` heads use a smaller training bank. The older five-class heads live under [advance](../direction_a/incomplete/advance/). The `acquire_*.pt` files belong to the learned selector. The Gaussian policy requires no fitted weights. Source-calibrated thresholds are in `many/cuts.json` and `paa/experiment/recent_cuts.json`.

## External evaluation sources

Links identify the input revisions used by the readers. The counts reflect filtering and precede formation of class groups. Candidate and query columns refer to the independent-query partition. The full-batch open-set evaluation resamples from the combined test rows with disjoint support and queries within each episode.

| Panel | Source | Key | Classes | Candidates | Queries |
|---|---|---|---:|---:|---:|
| Main | [ImageNet-A](https://huggingface.co/datasets/Tsomaros/imagenet-a/tree/a7d714c031f4fe9b7bcb546020a9269628990e59/data) | `adversarial` | 106 | 3,694 | 2,456 |
| Main | [Tiny ImageNet](https://huggingface.co/datasets/zh-plus/tiny-imagenet/tree/5a77092c28e51558c5586e9c5eb71a7e17a5e43f/data) | `tiny` | 200 | 15,998 | 8,000 |
| Main | [NABirds](https://huggingface.co/datasets/zguo0525/nabirds-dataset/tree/dd327d26e3c45b7de7bbd2930df425ef7e7b1eac/data) | `nabirds` | 456 | 21,612 | 8,215 |
| Main | [HUPD 2007](https://huggingface.co/datasets/late-interacters/hupd-2007/tree/db0ed8dda38f2db4e1f296076402e9cfdf2ac42a/data) | `patents` | 182 | 9,738 | 5,994 |
| Main | [AmazonCat-13K](https://huggingface.co/datasets/pietrolesci/amazoncat-13k/tree/f2d0bab7f097b87d5df524a839939c3d6055900a/data) | `products` | 250 | 12,943 | 7,073 |
| Earlier | [TU-Berlin](https://huggingface.co/datasets/sdiaeyu6n/tu-berlin/tree/e7c6c0dedcf2aa4ca060878893bca8d77ef699f4/data) | `berlin` | 250 | 12,000 | 8,000 |
| Earlier | [Places365](https://huggingface.co/datasets/dpdl-benchmark/Places365-Validation/tree/f11b9b3c7ddd678ba92fd6862296b0d42c8723bb/data) | `places` | 365 | 21,894 | 14,600 |
| Earlier | [LexGLUE LEDGAR](https://huggingface.co/datasets/coastalcph/lex_glue/tree/c23fdff1a6bf74e0e1a71cb86f1e781d37da888c/ledgar) | `ledgar` | 95 | 9,217 | 4,836 |
| Earlier | [DBpedia Classes](https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes/tree/4d0aa96069f24063697e4df63b95be78d3f7fb7d) | `dbpedia` | 219 | 21,900 | 12,792 |
| DINOv2 | [CIFAR-FS](https://huggingface.co/datasets/GATE-engine/cifarfs/tree/a804c12cc85675b0a21d85a664c578f902b915ef/data) | `cifarfs` | 20 | 7,200 | 4,800 |
| DINOv2 | [FC100](https://huggingface.co/datasets/GATE-engine/fc100/tree/b3c3df08f89a1a0c5e6ed230fb500ad477bc5326/data) | `fc100` | 20 | 7,188 | 4,790 |
| DINOv2 | [miniImageNet](https://huggingface.co/datasets/GATE-engine/mini_imagenet/tree/f4fd85af7140e29002fdf9c121e38cc0bb7b3a1a/data) | `mini` | 20 | 7,200 | 4,800 |

The [main image reader](../direction_a/incomplete/many/vision_data.py) uses frozen ViT-B/16 features. The [text reader](../direction_a/incomplete/many/text_data.py) uses [uncased BERT-base](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) on abstracts or titles. A product class denotes an exact set of category IDs. The [earlier domains](../direction_a/incomplete/advance/new_domains.py) use the same encoders. The [test-split reader](../direction_a/incomplete/many/standard_data.py) uses [DINOv2-base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415).

Each reader specifies filenames and raw file hashes. The generated NPZ contains `x` (rows × 768, float16), `y` (integer class IDs) and `test` (Boolean query membership). The [training bank script](../direction_a/incomplete/advance/bank.py) samples 48 training-side rows per class across ten historical domains. The short and wide banks contain 150 and 673 classes respectively. Compare regenerated files against [cache checksums](../direction_a/incomplete/many/caches.sha256) and [encoder checksums](../direction_a/incomplete/many/encoders.sha256) before scoring.

### Access and attribution

Consult each provider’s original terms before downloading or reusing examples. For [NABirds](https://dl.allaboutbirds.org/nabirds), the [Cornell Lab of Ornithology terms](https://dl.allaboutbirds.org/merlin-computer-vision-terms-of-use) accompany all derived records, including counts and results in mixed files. They cover noncommercial research, attribution, redistribution and supplying a publication copy to the Lab. Obtain original images from the provider. We thank the Cornell Lab of Ornithology, photographers and contributors at AllAboutBirds.org/Labs. National Science Foundation grant 1010818 supported the underlying data resource.
