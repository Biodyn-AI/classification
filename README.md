# Few-shot classification under incomplete class coverage

[![CPU reproduction](https://github.com/Biodyn-AI/classification/actions/workflows/reproduce.yml/badge.svg)](https://github.com/Biodyn-AI/classification/actions/workflows/reproduce.yml)

**Ihor Kendiukhov** · [Reproduction guide](docs/reproduction.md) · [Data and models](docs/data.md) · [Paper tables and figures](docs/results.md) · [Citation](CITATION.cff)

Twenty labels for twenty classes rarely give one example of every class. This project studies how to classify a new example when some possible class IDs have no labeled representative. It separates the effect of **which examples you label** from the effect of **how you use the labels you already have**.

When the IDs have no semantic meaning, two missing IDs are interchangeable. Even a perfect detector can tell you that a query belongs to an unfamiliar class without knowing its name. If only one ID is missing, elimination resolves the ambiguity. The [budget analysis](direction_a/paa/budgets.py) turns this observation into a prediction of the error that remains at each annotation budget.

## Try it on CPU

The release contains the trained prediction heads, paired scores, counts and analysis code. Reproducing the reported tables and plots requires no external datasets, GPU or model downloads after installing the Python dependencies.

~~~bash
git clone https://github.com/Biodyn-AI/classification.git
cd classification
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/classify.py
~~~

On Linux, installing `torch==2.11.0` first with `--index-url https://download.pytorch.org/whl/cpu` avoids downloading the CUDA runtime. The [example](examples/classify.py) selects seven synthetic examples for labeling and scores ten fresh queries. With the provided seed, IDs 0, 4 and 8 are missing. One query receives a familiar ID despite more than half of the model's total score going to missing IDs. The scores can rank cases for review. They are uncalibrated.

For your own data, supply embeddings from the same frozen encoder for candidates and queries. Use `choose` if you control acquisition, `fit` with the full number of IDs and the labels you have, then `decide` for a single prediction per query. [See the inference guide](direction_a/incomplete/many/usage.md).

## Reproduce the results

~~~bash
python scripts/reproduce.py --verify-only
python scripts/reproduce.py
~~~

The first command checks the SHA-256 manifest with the Python standard library. The second runs the checks again, executes 62 tests, regenerates 25 CSV tables, compares the results with the archived values and draws the three paper figures. It uses a temporary copy and writes outputs to `build/`. To verify the main accuracy estimate with just NumPy, see the [short calculation](docs/data.md#read-the-primary-result).

## What the experiments found

| Comparison | Fixed classifier or acquisition rule | Reference | Difference |
|---|---:|---:|---:|
| Same 20 labels, 20 classes | Graph and pair ensemble 43.05% | Matched residual ensemble 41.87% | +1.18 points |
| Four follow-up datasets | 30 selected labels 65.66% | 40 random labels 61.74% | +3.91 points |
| Five datasets used to choose kernel width | 30 selected labels 60.12% | 40 random labels 56.99% | +3.13 points |
| Same five labels, five classes | Variable-class model 68.07% | Five-class specialist 68.76% | −0.68 points |

![Paired differences in balanced accuracy across five class counts and three acquisition panels. The variable-class model loses at five classes. Thirty selected labels outperform forty random labels on average in each panel.](direction_a/incomplete/many/effects.png)

Differences use unrounded scores. The classifier comparison conditions on incomplete coverage. The acquisition comparison retains all draws, including complete coverage. We fixed the kernel width after comparing three choices on the five main datasets. The four follow-up datasets had known random-label scores and previously unexamined selection outcomes. The residual classifier gained 4.22 points from selection there. Replacing the 30 selected examples with random examples from the same classes, preserving every count, reduced the mixture’s accuracy by 2.97 points. This [diagnostic](direction_a/paa/within.csv) uses hidden pool labels and cannot be deployed. At equal annotation budgets the graph branch alone had the highest average accuracy of the proposed variants in all ten main settings. The fixed mixture detected more unfamiliar queries in eight. See the [full results and limits](docs/results.md).

## Where to start

| Goal | Entry point |
|---|---|
| Inspect label budgets, finite pools and score decompositions | [Article analyses](direction_a/paa/) |
| Run a trained model or inspect its architecture | [Predictor](direction_a/incomplete/many/predict.py) · [Networks](direction_a/incomplete/many/networks.py) |
| Check the original design and paired estimates | [Plan](direction_a/incomplete/many/plan.md) · [Estimation](direction_a/incomplete/many/statistics_many.py) |
| Compare open-set methods with equal access to queries | [Matched protocols](direction_a/paa/experiment/extension.md) · [Additional controls](direction_a/paa/experiment/recent.md) |
| Rebuild frozen features or retrain on GPU | [GPU setup](docs/reproduction.md#reconstruct-the-gpu-inputs) |
| Trace the earlier theoretical and experimental studies | [Research record](direction_a/paa/lineage.md) |

The `direction_a` directory preserves the relative paths of the experiments. The earlier studies are a curated subset. Their contribution to the paper and the scope of the available evidence are documented in the research record.

## Data access and citation

The [data guide](docs/data.md) lists the twelve evaluation sources, encoder revisions, array layouts and access conditions. Original images, texts, encoder weights and individual embeddings remain outside this release. The [Cornell Lab of Ornithology terms](https://dl.allaboutbirds.org/merlin-computer-vision-terms-of-use) apply to all NABirds-derived records, including those in combined results. Please consult the original providers before reusing data.

Use [CITATION.cff](CITATION.cff) for the software citation and record the tag or exact commit you used. This repository accompanies the research manuscript *Few-shot classification under incomplete class coverage*.
