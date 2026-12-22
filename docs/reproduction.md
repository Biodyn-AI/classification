# Reproducing the incomplete-coverage study

The study tree contains trained classification heads and selection models, anonymized counts, episode-level outcomes, comparison code and analysis scripts. It preserves the relative paths used by the experiments. The [study design](../direction_a/incomplete/many/plan.md), [original protocols](../direction_a/incomplete/many/reproduce.md), [journal extension](../direction_a/paa/experiment/extension.md) and [implementation notes](../direction_a/paa/experiment/recent.md) describe the comparisons and their timing. Study plans and checksums were recorded locally. They have no independent registration timestamp.

### Data access and terms

Obtain the original datasets through the providers listed in the [image](../direction_a/incomplete/many/vision.md), [text](../direction_a/incomplete/many/text.md) and [historical](../direction_a/incomplete/advance/data.md) source notes. Any records derived from [NABirds](https://dl.allaboutbirds.org/nabirds) in the tables, group scores or counts are supplied under the same [Cornell Lab of Ornithology terms of use](https://dl.allaboutbirds.org/merlin-computer-vision-terms-of-use), including noncommercial research use, acknowledgement and redistribution conditions. These terms apply to the corresponding derived records in combined files as well. Consult the current terms before reuse. Cornell Lab of Ornithology, photographers and contributors at AllAboutBirds.org/Labs provided the bird data. NSF grant 1010818 supported the underlying data resource.

## Reproduce the paper in one command

Use Python 3.11 in a virtual environment. From the repository root, install the [CPU requirements](../requirements.txt), then run the following command.

~~~bash
python scripts/reproduce.py
~~~

The [runner](../scripts/reproduce.py) checks the study manifest, runs 62 tests, regenerates 14 original comparison tables and 11 additional article tables in a temporary directory, and compares them with the archived values. It requires the same row order, text and missing values and allows absolute numeric differences of at most 0.00000002. It writes the verified CSVs to `build/many/`, `build/paa/` and `build/experiment/` and the three article figures as PDF and EPS to `build/figures/`. The plot files may differ in fonts and creation dates. The runner does not update the archived results. See [the results index](results.md) for what each output measures.

The input `operating.csv` contains an earlier diagnostic computed using test answers. The runner aggregates it. Regenerating this input, drawing new episodes and fitting new models require the separate GPU setup. The timing benchmark depends on local hardware and is optional. Historical notes are included for context. Two original analysis scripts in the selection study illustrate the earlier protocol. In particular, `sparse/incomplete.py` depends on older training code outside this release. Use the self-contained calculation in the historical record to check the seven-domain comparison.

## Verify the copy

Start from the repository root. The manifest covers the study files under `direction_a/`. The command checks the original files before any regeneration. On Linux, `sha256sum -c SHA256SUMS` also works.

~~~bash
shasum -a 256 -c SHA256SUMS
~~~

Several of the manual commands overwrite derived CSV files. Raw text, images, pretrained encoder checkpoints, individual feature vectors and private machine caches are excluded. The manual CPU analyses below use the included scores and installed dependencies. Use a disposable working copy for manual regeneration.

## Recalculate the paper on CPU

Use Python 3.11 with NumPy, SciPy, pandas, matplotlib, Pillow, PyTorch and pytest. For example, in a fresh Python 3.11 environment use the following package versions.

~~~bash
python -m pip install numpy==1.26.4 scipy==1.16.3 pandas==2.3.3 matplotlib==3.10.8 Pillow==12.3.0 torch==2.11.0 pytest==8.0.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd direction_a/paa
python -B -m pytest -q -p no:cacheprovider *_checks.py
PYTHONPATH=../incomplete/many python -B -m pytest -q -p no:cacheprovider experiment/*_checks.py
python -B budgets.py
python -B pool_risk.py
python -B evidence.py
python -B robustness.py
python -B review_analysis.py
python -B experiment/overlap.py
mkdir -p figures
python -B plots.py
PYTHONPATH=../incomplete/many python -B timing.py
~~~

- [Budget calculations](../direction_a/paa/budgets.py) produce the theoretical counts. [Pool risk](../direction_a/paa/pool_risk.py) combines `pool_counts.npz` with the original 20-class missing counts. Omit `--extract` when using the supplied counts. Extraction requires external feature archives.
- [Additional comparisons](../direction_a/paa/evidence.py) read the episode archives directly. They reconstruct the loss decomposition, allocation contrasts, extended comparator panel, matched access to a complete query batch, and identical five-fold access across methods. The open-set protocols answer a different question from exact identification with exchangeable IDs.
- The [historical record](../direction_a/paa/lineage.md) contains a separate, executable NumPy/SciPy check of the interaction between label acquisition and masking. Its [supporting files](../direction_a/paa/history_files.txt) include proof notes, original comparison tables and the two group-score archives. This subset supports checking selected earlier results. Unlinked file paths in the older notes may refer to other artifacts from those projects.

## Regenerate the underlying study tables on CPU

From the repository root, using the same environment and thread limits, run the following. The per-group arrays preserve paired draws. The original classification reports condition on incomplete coverage where specified. Purchase and budget comparisons also examine the full draw distributions. Repeated draws within a group are dependent.

~~~bash
cd direction_a/incomplete/many
python -B -m pytest -q -p no:cacheprovider *_checks.py
python -B statistics_many.py main*.npz hard20.npz prior20.npz dino20.npz
python -B overview.py
python -B operating_summary.py
python -B purchases.py buy_*.npz
python -B savings_results.py save_*.npz
python -B cpu_choices.py report
python -B open_summary.py
shasum -a 256 -c outcomes.sha256 purchases.sha256 purchase.sha256 diagnostics.sha256 open.sha256 savings.sha256 cpu.sha256
~~~

The [CPU inference example](../direction_a/incomplete/many/usage.md) uses [predict.py](../direction_a/incomplete/many/predict.py) and the weights beside it. The repository includes the trained weights beside the prediction code. The score hashes describe the recorded runs. Last-place numerical differences in regenerated tables can arise with other numerical libraries.

## Reconstruct the GPU inputs

This section is optional for the CPU analyses. GPU evaluation uses external datasets and encoder files. Obtain them under their respective terms. Rebuilding features, retraining and running new episodes are separate operations. The exact tables above come from archived outcomes.

The earlier jobs used Python 3.11, PyTorch 2.4.1 with CUDA 12.4, torchvision 0.19.1, NumPy 1.26.4, SciPy 1.13.1, PyArrow 17.0.0, transformers 4.46.3 and an RTX 4090. Other dependencies include Pillow, requests, pytest, scikit-learn, safetensors and pandas. Use a separate environment for GPU work, the same thread limits and a blank working directory. Supply the source files and model checkpoints described in the linked instructions before feature extraction.

| Input family | Source instructions |
| --- | --- |
| Ten historical datasets for short and wide banks | [First encoders](../direction_a/practical/active/README.md), [follow-up sources and splits](../direction_a/frontier/selection/reproduce.md) and [bank construction](../direction_a/incomplete/advance/bank.py) |
| Five independent-query domains | [Adversarial images, tiny images and birds](../direction_a/incomplete/many/vision.md), [patents and products](../direction_a/incomplete/many/text.md) |
| Three test-only image benchmarks | [DINOv2 and pinned dataset revisions](../direction_a/incomplete/many/standard_data.py), [encoder file hashes](../direction_a/incomplete/many/encoders.sha256) |
| Four earlier evaluation domains | [DBpedia, LEDGAR, TU-Berlin and Places365](../direction_a/incomplete/advance/data.md) |

The [historical raw data hashes](../direction_a/frontier/selection/sparse/raw.sha256) refer to `data/last`. Include the Stanford Cars and RESISC45 train and test shards and `fewrel.json` there. The shared historical encoders also process Cars and GTSRB, although their rows do not enter the bank. If only Banking77 is needed, replace the `external_embed.py` command with `python -c "import torch; torch.backends.cuda.matmul.allow_tf32 = True; from external_embed import banking; banking()"`. Use the [recorded encoder revisions](../direction_a/incomplete/many/reproduce.md) under `data/bert` and `data/dino`. The image checkpoint path in `encoders.sha256` refers to the original container. The selected data readers pin revisions and hashes where available. Prior training sources require additional files described in the source notes. Set up a flat directory in Bash from the repository root.

~~~bash
export SOURCE="$PWD/direction_a"
export MANY="$SOURCE/incomplete/many"
export CACHE=$(mktemp -d)
cp "$MANY"/*.py "$MANY"/*.pt "$MANY"/*.sh "$MANY"/*.json "$CACHE/"
cp "$MANY"/{plan,open_plan,savings_plan,purchase_plan}.md "$MANY"/cpu_ids.npz "$CACHE/"
cp "$SOURCE"/incomplete/{analyze,cases,oslo}.py "$CACHE/"
cp "$SOURCE"/incomplete/advance/{bank,new_domains,challenger,pairs}.py "$CACHE/"
cp "$SOURCE"/incomplete/advance/short_{graph,pairs}_*.pt "$CACHE/"
cp "$SOURCE"/practical/active/{embed,external_embed}.py "$CACHE/"
cp "$SOURCE"/frontier/selection/{fresh,replication_data,sparse/encode}.py "$CACHE/"
cd "$CACHE"
sha256sum -c "$MANY/protocol.sha256"
~~~

The first six commands below construct the historical banks. The remaining ones prepare the evaluation inputs. Copy existing authorized features instead when available. Run from the flat staging directory after preparing the input files.

~~~bash
export TOKENIZERS_PARALLELISM=false
python -u embed.py dtd_vit clinc_bert
python -u external_embed.py
python -u fresh.py pets aircraft caltech
python -u replication_data.py news food
python -u encode.py
python -u bank.py
python -u vision_data.py adversarial tiny nabirds
python -u text_data.py patents products
python -u standard_data.py
python -u new_domains.py dbpedia ledgar berlin places
sha256sum -c "$MANY/caches.sha256"
~~~

Later evaluations require matching archive names and the original splits. A checksum mismatch means the data or serialized files differ. Check the per-domain metadata and encoder versions before comparing estimates. The [GPU replay commands](../direction_a/incomplete/many/reproduce.md) starting at `bash run.sh` use the supplied heads and cutoffs for the original experiments. That document also gives the optional training commands. Keep generated logs, archives and checksums separate from this reference tree.

## Reconstruct the journal extension on GPU

The extension uses eight external evaluation files plus `wide.npz`. The four earlier domains and short bank are unnecessary here. In a new Bash session, start at the repository root with `CACHE` set to the external directory containing those nine feature archives. The following code resolves the exact flat list in [locked.sha256](../direction_a/paa/experiment/locked.sha256). The file `run.sh` comes from the extension. These commands use GNU `sha256sum` on the GPU host.

~~~bash
set -eo pipefail
export SOURCE="$PWD/direction_a"
export MANY="$SOURCE/incomplete/many" EXTRA="$SOURCE/paa/experiment"
WORK=$(mktemp -d)
while read -r hash file; do
    if test -f "$EXTRA/$file"; then
        cp "$EXTRA/$file" "$WORK/"
    elif test -f "$MANY/$file"; then
        cp "$MANY/$file" "$WORK/"
    else
        cp "$SOURCE/incomplete/$file" "$WORK/"
    fi
done < "$EXTRA/locked.sha256"
cd "$WORK"
sha256sum -c "$EXTRA/locked.sha256"
while read -r hash file; do
    cp "$CACHE/$file" "$WORK/"
done < inputs.sha256
sha256sum -c inputs.sha256
bash run.sh
sha256sum -c outputs.sha256
cp "$EXTRA"/{stability,stability_checks}.py "$WORK/"
python -u stability.py
~~~

The extension runner computes the standard open-set episodes, source calibration, fixed-label predictions and matched five-fold episodes. Its first step checks all nine input hashes. Copying the stability code after the run preserves the original list of locked Python files. Use the archived `outputs.sha256` and `stability.sha256` beside the original results to compare recorded digests. CUDA kernels, software revisions and tie handling may affect a fresh run. The GPU working directory contains private external inputs and should remain separate from any redistributable archive.

## Repeat the count and partition controls

This optional run uses the five main and four earlier target feature archives with the original acquisition orders and weights. The [plan](../direction_a/paa/experiment/review_plan.md) was written after the original results were known. The [input checksums](../direction_a/paa/experiment/review_inputs.sha256) include the code, plan, heads, orders and nine external archives. Start from the repository root in Bash with `CACHE` set to the external directory holding the nine archives. The run used Python 3.11.11, NumPy 2.1.2 and PyTorch 2.8.0.dev20250319+cu128 on an NVIDIA A40. No retraining is required.

~~~bash
set -eo pipefail
export SOURCE="$PWD/direction_a"
export MANY="$SOURCE/incomplete/many" EXTRA="$SOURCE/paa/experiment"
WORK=$(mktemp -d)
while read -r hash file; do
    for folder in "$EXTRA" "$MANY" "$SOURCE/incomplete" "${CACHE:?Set CACHE to the feature directory}"; do
        if test -f "$folder/$file"; then
            cp "$folder/$file" "$WORK/"
            break
        fi
    done
done < "$EXTRA/review_inputs.sha256"
cd "$WORK"
sha256sum -c "$EXTRA/review_inputs.sha256"
python -u review.py
sha256sum -c "$EXTRA/review_outputs.sha256"
~~~

The two output checksums identify the archived files. Different PyTorch builds and GPUs may give slightly different scores. To compare new results, copy `within.npz` and `repeats.npz` into `direction_a/paa/experiment/` in a disposable checkout, then run `python direction_a/paa/review_analysis.py` from that checkout's root. The `rerun_` columns compare predictions for the original selected rows to the separate savings experiment. Leave the external features in the private working directory.

The feature similarity diagnostic requires the five main archives and the CIFAR-FS and FC100 archives. In a separate disposable checkout, from the repository root with `CACHE` set to their directory, run the following command. This replaces the compact archive and summary in that copy. The ordinary CPU workflow reads the compact archive without extracting features.

~~~bash
PYTHONPATH=direction_a/incomplete/many python -B direction_a/paa/experiment/overlap.py --extract "$CACHE"
~~~
