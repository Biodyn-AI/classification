# Two many-class text evaluations

[Data preparation](text_data.py) · [Local checks](text_checks.py) · [Shared download and deduplication routines](../advance/new_domains.py)

The candidate side uses only the training partition of each pinned source. Independent test queries come from its test partition. These are custom fixed-ID evaluations. File selection by shard index and the minimum class frequency both affect which classes appear. The numbers below are raw counts from the selected Parquet files before filtering.

| Cache | Text supplied to BERT | Class ID derived from | Candidate rows | Query rows |
|---|---|---|---:|---:|
| patents | Abstract | Primary IPC subclass | 37,255 | 19,558 |
| products | Product title | Exact set of category IDs | 338,926 | 153,391 |

**Patents.** Use the [2007 HUPD mirror](https://huggingface.co/datasets/late-interacters/hupd-2007/tree/db0ed8dda38f2db4e1f296076402e9cfdf2ac42a/data), training shards 0–4 and all three test shards. The target field is `ipcr_label_subclass`. The classifier receives no metadata, claim text or additional IPC codes. See [Suzgun et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/b4b02a09f2e6ad29fdbeb1386d68f4c4-Paper-Datasets_and_Benchmarks.pdf) for the original patent corpus. There is no patent-family separation guarantee.

**Products.** Use [AmazonCat-13K](https://huggingface.co/datasets/pietrolesci/amazoncat-13k/tree/f2d0bab7f097b87d5df524a839939c3d6055900a/data), training shards 0–1 and test shard 0. The source provides multiple categories per product. Map the sorted set of distinct `target_ind` values to one ID. Two titles share a class only if their full category sets match. A pilot sample of 16,000 training rows contained only 26 distinct singleton classes, so we kept combinations. This measures exact identification of common category combinations. It cannot be compared directly to original multilabel retrieval scores or used to estimate performance on rare categories. Similar titles from related products may occur on both sides.

## Splits and embeddings

Case-fold text, collapse whitespace and drop empty examples or missing labels. Remove texts with conflicting labels or presence on both sides. Keep one copy of each other normalized text. Within each class retain shuffled examples from the corresponding source partition, up to 60 candidates and 40 queries. Select at most 250 eligible classes per benchmark. The shared example sampler uses seed 535711 and the class subsample uses seed 81471. Both operations precede scoring.

Use the frozen BERT-base-uncased model and tokenizer at [revision 86b5e09](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594). Truncate at 64 tokens and average over nonpadding tokens in the last hidden layer. Apply the same duplicate and ambiguity checks to stored float16 embeddings. Require at least 30 candidate-side and 15 query-side rows per class before and after the feature check. Near duplicates and pretraining overlap remain possible.

## Rebuild on GPU

Stage `text_data.py`, `text_checks.py`, [new_domains.py](../advance/new_domains.py) and [embed.py](../../practical/active/embed.py) in a single working directory. Supply the same local `data/bert` files as in the [previous GPU evaluation](../reproduce.md). Use Python 3.11, requests, NumPy, PyArrow, transformers, torch and torchvision. The downloader fetches 2.26 GB and verifies SHA-256 digests for all 11 pinned raw files. The local tests use only NumPy and pytest.

~~~bash
python -B -m pytest -q -p no:cacheprovider text_checks.py
TOKENIZERS_PARALLELISM=false python -u text_data.py patents products
~~~

Each run writes a feature archive and JSON summary per dataset. The archive has an embedding matrix `x`, integer labels `y` and Boolean query membership `test`. The summary records the model revision, final class count, array sizes and content hash. Check the original terms before redistributing source examples.
