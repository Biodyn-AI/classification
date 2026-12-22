> **Historical study.** The [data guide](../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Reproduction and data

## Offline scoring

Use Python with NumPy and SciPy in this directory. The two optional exploratory scripts also import PyTorch. The NPZ files contain aggregate scores for each draw, budget and method. The CSVs can be regenerated without recomputing any embeddings or fitting any models.

~~~bash
for stage in archive fresh transfer repeat small
do
    python -B analyze.py "$stage"
done
python -B historical.py
python -B mechanism.py
python -B report.py
shasum -c outcomes.sha256 weights.sha256 correction.sha256 outcomes2.sha256 replay6.sha256 diagnostics.sha256
~~~

The scores have axes draw, budget, method and statistic. Statistics are class-balanced expected correctness, the contribution from correct missing-name predictions and the contribution from sending represented examples to a missing name. The last two use the denominator for total accuracy. The error tables also give the fraction of unrepresented examples detected and the fraction of represented examples redirected. Detection recall counts a choice of any missing name. It equals five times the missing-name accuracy contribution because a correct detection with *r* missing names gets credit *1/r* and classes have equal weight. The identity assumes no tie between a represented and a missing winner. The full accuracy calculation always splits ties.

Use PyTorch for the network checks. The CPU replay (`audit.py`) also needs the embeddings in its argument directory. It compares the first draw of each original and new domain with saved GPU scores. It checks every shared method in the repeat study, including the two separate error statistics.

~~~bash
python -B -m pytest -q -p no:cacheprovider *_checks.py test_*.py
python -B audit.py ~/.cache/devinterp/incomplete
~~~

Run `python -B overlap.py` with the original host caches to repeat the additional cross-dataset check (`overlap.log`). The screen covers all historical training rows in the source domains and all retained queries before grouping. It does not cover pretraining.

The two local plans and hash records are an audit trail, with no external timestamp. An [eligibility fix](eligibility.md) lets the analysis skip seven groups with missing target categories. The second record (`lock2.sha256`) covers the revisions and the first record (`lock.sha256`) covers the original. To check the first study use a disposable directory and apply the reverse patch (`study1.patch`) **in that copy only**. The first SHA-256 list expects the flat layout used by the GPU. From this directory use the following commands.

~~~bash
work=$(mktemp -d)
cp *.py *.sha256 *.patch plan*.md *.pt *.json "$work/"
cp ../frontier/selection/{readout.py,selector.py,train.py} ../practical/active/{embed.py,episode_data.py} "$work/"
(cd "$work" && patch -p0 < eligibility.patch && shasum -c lock2.sha256 && patch -p0 < study1.patch && shasum -c lock.sha256)
~~~

## GPU evaluation

Use a separate empty staging directory. Copy this directory's Python, JSON, PT and SHA-256 files, together with the five referenced Python files in the command above. Keep the current script versions for running both studies. Avoid mixing target caches with archived outcome files. The [earlier instructions](../frontier/selection/reproduce.md) describe all 17 previous caches. On the original host these are under `~/.cache/devinterp/practical` and `~/.cache/devinterp/frontier`. The eleven new evaluation caches live in `~/.cache/devinterp/incomplete`. Copy the NPZs listed in the first cache manifest (`cache.sha256`), the transfer manifest (`cache2.sha256`) and the small tests (`small.sha256`) to the staging directory and verify using `sha256sum -c`.

A40, Python 3.11, PyTorch 2.4.1+cu124, torchvision 0.19.1, transformers 4.46.3, NumPy 1.26.4, SciPy 1.13.1, PyArrow 17.0.0, Numba 0.61.2 and scikit-learn 1.5.2. Install safetensors and pytest. Use one thread for OpenBLAS, MKL and OpenMP. Floating point and exact ties can depend on hardware. Use the archived weights and outcomes for the reported comparisons.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Skip the next four commands to use the supplied models and cutoffs.
python training.py 149 157 167
python competitors.py
python diverse.py
python competitors.py --diverse

for stage in archive fresh transfer repeat small
do
    python -u benchmark.py "$stage"
    python analyze.py "$stage"
done
python historical.py run
python mechanism.py run
python report.py
~~~

The historical rerun (`historical.py`) includes the six archive domains left after excluding all ten training domains. It preserves the original 16 draws per group. The diagnostics (`diagnostics.md`) are exploratory and cover transfer, repeat and historical. Both scripts rebuild their tables from the aggregate records when the run argument is omitted.

The original readout, logistic rule and simple threshold are carried over from [the previous study](../frontier/selection/reproduce.md). The optional distance table (`novelty.md`) was fitted on CPU with `python novelty.py` using the previous CIFAR cache at the host path above. The other competitors use the supplied calibration JSONs or the calibration commands above. There is no neural fitting on the eight larger evaluation datasets.

## Rebuilding new embeddings

Put the following inputs under `data/`. Study one hashes (`sources.sha256`) and study two hashes (`sources2.sha256`) include the raw data files. See the data code (`targets.py`) and the continuation (`transfer_data.py`) for the exact splits. Only aggregate outputs, model weights and source lists are distributed here. Check the original terms before reuse.

* Use torchvision ViT-B/16 IMAGENET1K_V1 without its final classifier on images. For text download config.json, vocab.txt, tokenizer.json, tokenizer_config.json and model.safetensors into `data/bert` from [the BERT revision](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594). Average last-layer embeddings over non-padding tokens with a 64-token limit. The pretrained backbones may have encountered related categories or texts.
* Extract [ImageNet-R](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar) under `data/imagenet-r`. The downloader takes a seeded 150 categories from [Quick Draw](https://github.com/googlecreativelab/quickdraw-dataset), the first 200 drawings of each, using partial reads of 170,000 bytes. It also fetches EMNIST balanced and transposes to upright orientation. EMNIST keeps 140 train and 100 test examples per class. ImageNet-R and Quick Draw hold out 40% within class.
* Save the MTEB test files for [Stack Exchange](https://huggingface.co/datasets/mteb/stackexchange-clustering/tree/9006e0189d5dfd6b10255843bbdac6bd1676a3bf), [arXiv](https://huggingface.co/datasets/mteb/arxiv-clustering-p2p/tree/72c36c26ddffbb4efc6364ebf0c4bdaf0336df41) and [Reddit](https://huggingface.co/datasets/mteb/reddit-clustering/tree/37e428cec35f72bbb205d4f97f28a51852295810) as `forum.jsonl`, `papers.jsonl.gz` and `reddit.jsonl`. Use all parts for forum and Reddit, zero-based parts 10 through 19 for papers. We reuse clustering labels for classification. We normalize spaces and case, drop ambiguous duplicate texts and retain up to 200 examples per category with at least 100. Split 60/40 within category. These are custom tasks, outside the standard MTEB protocol.
* Save [ImageNet-Sketch](https://huggingface.co/datasets/nateraw/imagenet-sketch-data/blob/main/ImageNet-Sketch.zip) as `ink.zip`. Use the 40% within-class split. Put all train and test parquet shards from [Country211](https://huggingface.co/datasets/nateraw/country211/tree/22b3b59656bf17b64ef0294318274afc7b5cf6a2/data) under `data/country`. Use the provided train and test splits. For CIFAR-10, Fashion-MNIST and KMNIST, sample 200 train and 100 test examples per class.
* Run `python targets.py rendition letters sketch forum papers` and `TOKENIZERS_PARALLELISM=false python transfer_data.py reddit ink country CIFAR10 FashionMNIST KMNIST`. Feature caches store float16. [The sampler](cases.py) removes exact cross-split matches. Near duplicates may remain. Each task uses five distinct classes from a seeded permutation and leaves out a final partial group. All 60 pool rows come from the training side, sampled uniformly without replacement, with no guarantee of balance or coverage. The complete held-out set of those five classes is scored on each draw. Repeated draws share targets, hence uncertainty is clustered by disjoint groups of five classes.
