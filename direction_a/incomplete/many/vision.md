# Image benchmarks beyond five classes

The [image pipeline](vision_data.py) builds three custom few-shot tasks from previously unused public sources. The class counts in the table are based on the raw label columns of the 18 selected parquet files, **before** removing duplicate embeddings. The cache metadata produced by each run records the final number of categories and examples. These custom scores cannot be read as published benchmark accuracies.

| Key | Source | Candidate examples | Query examples | Eligible categories before duplicate filtering |
|---|---|---|---|---:|
| nabirds | [Cornell NABirds](https://dl.allaboutbirds.org/nabirds) · [pinned shards](https://huggingface.co/datasets/zguo0525/nabirds-dataset/tree/dd327d26e3c45b7de7bbd2930df425ef7e7b1eac/data) | All 10 supplied training shards, 23,929 images before filtering | First four supplied test shards by filename, 8,960 images | 456 of 555 |
| adversarial | [ImageNet-A](https://github.com/hendrycks/natural-adv-examples) · [pinned shards](https://huggingface.co/datasets/Tsomaros/imagenet-a/tree/a7d714c031f4fe9b7bcb546020a9269628990e59/data) | Seeded 60% within category, rounded to the nearest integer | Remaining 40% | 106 of 200 |
| tiny | [Tiny ImageNet](https://cs231n.stanford.edu/reports/2015/pdfs/yle_project.pdf) · [pinned shards](https://huggingface.co/datasets/zh-plus/tiny-imagenet/tree/5a77092c28e51558c5586e9c5eb71a7e17a5e43f/data) | 80 random images from each training category | 40 random images from each validation category | 200 of 200 |

NABirds tests fine-grained recognition. Its visual categories distinguish some age and sex groups within species. We retain the supplied labels. The test subset bounds the download and favors categories with enough test observations in the first four files. The first four files need not be a random subsample. ImageNet-A contains naturally difficult photographs. Its mirror places all 7,500 images in a single split, so it requires a new partition. Tiny ImageNet tests 64-by-64 inputs. Its source photos may overlap directly with ImageNet pretraining, and ImageNet-A also shares ImageNet categories. Treat these as stress tests on a fixed representation. Related bird categories may have appeared during pretraining or in earlier CUB experiments.

## Rebuild on the GPU

Stage vision_data.py and [embed.py](../../practical/active/embed.py) in a single directory with the [existing environment](../reproduce.md). Use Python 3.11 with NumPy, requests, Pillow, PyArrow, PyTorch and torchvision. Run the synthetic CPU checks with pytest.

~~~bash
python -B -m pytest -q -p no:cacheprovider vision_checks.py
python -u vision_data.py adversarial tiny nabirds
~~~

Each source uses a pinned Hugging Face revision with SHA-256 digests in the script. The total raw image download is 7,550,256,244 bytes. Verify permissions and license terms at the original sources before reuse. No raw photos are distributed with this code.

The image encoder is torchvision ViT-B/16 with IMAGENET1K_V1 weights, the corresponding input transforms and an identity output head. It receives RGB conversions of the images, without category names, parts or bounding boxes. Use the same frozen encoder for both sides. Store each embedding as a 768-element float16 vector in the existing x, y, test archive format. Training-side flags designate candidate-pool eligibility for the evaluation. The evaluation datasets do not fit the decision networks.

Tiny ImageNet sampling without replacement uses seed 353977 in each split. Within each dataset, compare exact bytes of stored embeddings, retain a single copy within a class and side, and exclude all copies if their class or supplied side conflicts. This cannot exclude near duplicates. For ImageNet-A the split follows duplicate removal, so duplicate vectors stay together. The ordering and split use a fresh generator with seed 734719 for each dataset. Retain categories with at least 10 query examples and at least 20 pool examples for NABirds or Tiny ImageNet, or 15 for ImageNet-A. Reindex retained classes consecutively in sorted order before sampling class groups.
