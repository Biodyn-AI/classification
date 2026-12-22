> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Four evaluation datasets

The new classifier is tested on two text and two image classification problems. Each archive contains frozen embeddings (`x`), integer classes (`y`) and a Boolean query-side flag (`test`). The class names and metadata never enter the classifier. These custom few-shot tasks do not measure performance under the original benchmarks' scoring protocols.

| Key | Pinned input | What is classified | Source partition |
|---|---|---|---|
| dbpedia | [DBPedia Classes](https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes/tree/4d0aa96069f24063697e4df63b95be78d3f7fb7d) | A description's fine category (`l3`) | Supplied training and test CSVs |
| ledgar | [LexGLUE LEDGAR](https://huggingface.co/datasets/coastalcph/lex_glue/tree/c23fdff1a6bf74e0e1a71cb86f1e781d37da888c/ledgar) | A contract provision's category | Supplied training and test parquet files |
| berlin | [TU-Berlin sketch mirror](https://huggingface.co/datasets/sdiaeyu6n/tu-berlin/tree/e7c6c0dedcf2aa4ca060878893bca8d77ef699f4/data) | The object in a drawing | Combine the three files and repartition by class |
| places | [Places365 validation mirror](https://huggingface.co/datasets/dpdl-benchmark/Places365-Validation/tree/f11b9b3c7ddd678ba92fd6862296b0d42c8723bb/data) | The scene category in a photograph | Use the five `val-` shards only, repartition by class |

## Rebuild

Use the [previous GPU environment and BERT revision](../reproduce.md). Copy [new_domains.py](new_domains.py) and [embed.py](../../practical/active/embed.py) into the same working directory. Use Python 3.11 with requests, PyArrow, Pillow, NumPy, torch, torchvision, transformers and safetensors. Put the BERT files under `data/bert` as before. The program fetches about 3.06 GB of raw evaluation inputs and verifies each against the SHA-256 digest in the source file. The raw images and texts stay outside the code distribution. Use the original dataset terms for any reuse.

~~~bash
TOKENIZERS_PARALLELISM=false python -u new_domains.py dbpedia ledgar berlin places
~~~

The script writes one NPZ and a JSON summary for each key. The summary records the number of retained classes, query rows, encoder and hash of the three arrays. The synthetic checks (`new_domains_checks.py`) cover split integrity, exact duplicates, class remapping and transparency. Run `python -B -m pytest -q -p no:cacheprovider new_domains_checks.py` from this directory.

## How examples enter the test

Text is case-folded and whitespace normalized. Empty texts are excluded. Retain a single copy of each unique normalized text within a class and partition. Discard texts that occur on both sides or with conflicting labels. Sample at most 100 training and 60 query examples per class. BERT-base-uncased uses the same fixed 64-token limit and last-layer mean over non-padding tokens as in the earlier evaluation. No category names or higher-level labels are appended.

For images, composite transparent pixels over white and convert to RGB. Extract embeddings using torchvision's ViT-B/16 with IMAGENET1K_V1 transforms and weights and no final classification layer. For TU-Berlin and Places365 the candidate side receives a seeded 60% within each class after duplicate removal. The remaining 40% are queries. This is an image split, without a guarantee of distinct artists or photographers.

Both modalities use the same duplicate check on the actual stored float16 embeddings. Keep one copy within a class and side and drop any vector shared across classes or sides. Require at least 30 candidate-side and 15 query-side items in each retained class. The sampler uses a fresh NumPy generator with seed 535711 on each selection pass. The comparison script (`comparison.py`) draws a pool of 60 across each group of five classes and exposes only the purchased labels. It checks again that no exact feature is shared between the two sides. There is no guarantee against near duplicates or previous exposure during backbone pretraining.
