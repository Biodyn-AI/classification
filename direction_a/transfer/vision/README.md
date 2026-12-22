> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# When does a vision model benefit from unequal labeling?

The vision transformer improved the expected accuracy of the weaker of two tasks from **70.14% to 71.69%** on 128 labels. The difference was +1.55 percentage points across ten task pairs, with a paired 95% interval of +0.15 to +2.95. Eight of ten pairs improved. The two-sided sign-flip p-value was 0.029 under exchangeability of paired differences. Mean accuracy across both tasks changed by −0.05 points (−0.43 to +0.32).

The primary comparison passed its predeclared criterion (`protocol.json`). The additional test for a benefit from using each run's own feedback failed. Giving a run the allocation learned on another disjoint stream of the same tasks scored **71.75%**. This control preserves the distribution of label counts and breaks the match to that particular stream. The comparison suggests that learning persistent differences in task difficulty accounts for most of the benefit.

## How to read the score

Imagine buying fine-grained labels for two collections of images. One collection might already be easy for the model. We care about doing well on both and have 128 labels in total. Every strategy gets the same two randomized queues. It can choose which queue to pay for next. The order and the images within each queue are fixed.

The [CIFAR-100 benchmark](https://www.cs.toronto.edu/~kriz/cifar.html) provides 20 coarse groups containing five classes each. We supply the coarse group before purchase and at prediction time. The fine-class vocabulary is assumed known. The code recovers that mapping from the reserved training split. Each purchase reveals the fine label of the next image. We evaluate two five-way classifiers in each episode. This is a more restricted problem than general 100-class classification with unknown routing.

One fixed random permutation formed ten disjoint task pairs. Each pair had 32 repeated draws. Adjacent draws were disjoint within each group. Other draws can share training records. Each policy in a draw used the same prefixes at a given count and matched initialization. We test on all 500 official test images per group. First take the lower of the **two accuracies for each draw**, then average within pair, then average the ten pairs. The test set is reused, and 320 draws do not give 320 independent tasks. The paired t intervals describe variation over the ten pairs. Secondary contrasts are exploratory and unadjusted.

## What was trained

We ran all 60,000 images through ImageNet-pretrained [ViT-B/16 V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) and [ResNet-50 V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html). We removed the original heads, resized to 224 square with bicubic interpolation, normalized and applied no augmentation. The backbones contain 85,798,656 and 23,508,032 parameters respectively after removing the heads. Checkpoint hashes, versions and cache checks (`extract.json`)

For the primary ViT experiment we trained a **rank-four adapter** shared by both tasks in the first linear map of the final feed-forward sublayer, before GELU. The update on its normalized input x is 2(xA)B. We cached the class token after final attention. All later operations before classification act independently on that token. Recomputing the unmodified model from this cache gave a maximum absolute feature discrepancy of 0.00000948 on the check batch. There are 15,360 trained adapter parameters and 7,690 trained parameters in the two linear heads. The rest of the model stayed frozen. Each fit used 24 full-batch AdamW steps, identical starts per draw and equal loss weight per group. We fit once after choosing labels. Acquisition uses the original frozen representation.

We also trained only the heads on ViT at 128 labels, and fit ridge classifiers on centered, normalized representations of both backbones at all three budgets. Switching off a trained adapter at test time yielded 69.67% under feedback. Training heads from scratch without an adapter yielded 71.65%. The two tests answer different questions because the heads co-adapt to the changed representation.

## Acquisition rules

After 24 labels per group, buy eight more at a time. On normalized frozen features let W be the mean cosine distance for acquired pairs from the same class and B the mean for distinct classes. The score is max(0.01, (B−W)/max(W, 0.000001)). Smaller values indicate less class separation. Allocate in proportion to the reciprocal scores, clip the target shares to 25–75%, and buy from the larger cumulative deficit. The implementation (`label_policy.py`) uses only acquired labels. The derivation and relevant baselines (`../related.md`) explain why this is a proxy for the weakest-direction criterion. The Gaussian posterior theorem makes no claim about these neural training dynamics.

| Allocation at 128 labels | Lower accuracy | Mean accuracy | Feedback advantage in points, 95% interval |
|---|---:|---:|---:|
| Equal, 64 each | 70.14% | 78.54% | +1.55 [+0.15, +2.95] |
| Fix shares after the initial 48 | 71.40% | 78.32% | +0.30 [+0.08, +0.51] |
| Update after each batch | 71.69% | 78.48% | Reference |
| Swap feedback counts across streams | 71.75% | 78.53% | −0.05 [−0.16, +0.05] |
| Fixed using 500 historical labels per group | 72.35% | 77.64% | −0.65 [−1.27, −0.04] |
| Highest leave-one-out prototype log loss | 71.79% | 77.94% | −0.10 [−0.75, +0.55] |
| Highest next-batch prototype entropy | 71.57% | 78.28% | +0.13 [−0.46, +0.72] |
| Reverse the updated allocation | 67.17% | 77.31% | +4.53 [+1.01, +8.05] |

The historical baseline chooses a split using average worst-group ridge accuracy over 16 random 240/260 training/validation partitions of its 500 extra training images per group. All other episodes exclude these images. The swapped allocation needs a second stream and is a diagnostic control. Entropy sees the next eight unlabeled inputs from each group. Loss and entropy use centered cosine prototypes. Neither control requires future labels. All policies pay the entire deployment budget.

The percentage of runs where both groups reached 60% rose from 78.13% to 80.00% under feedback. The interval for that difference spans zero. Summary (`summary.csv`) · [Task scores](tasks.csv) · [All contrasts](contrasts.csv) · Frozen schedules (`schedules.csv`)

## Why did it help?

* **Relative difficulty was often predictable.** Using the weaker group under balanced training on the *other* stream as the evaluation label, the initial score identified it in 247 of 318 non-tied draws. Feedback eventually allocated more to it in 230, allocated equally in 44 and favored the other group in 44. There were two ties in balanced accuracy. The labels for this diagnostic use the same test images. Disjoint-stream audit (`difficulty.csv`)
* **The largest gaps dominated.** In a post hoc decomposition, the three pairs with the largest differences in average balanced accuracy (tasks 1, 4 and 5, zero-based) contributed 79.5% of the net gain. All 96 draws for these pairs favored the harder task. The concentration is descriptive. These pairs were identified using the measured outcomes.
* **Refreshing helps little once difficulty is known.** Feedback changed the allocation from its paired swap in 176 of 320 draws, and from the initial pilot in 175. The proxy score increased by 1.43 against the swap on acquired examples. Rescoring with test-group separation makes the two policies equal by construction, because each group has one fixed test score and the final counts are permuted. Only the accuracy comparison tests whether matching a schedule to its own data matters. Score audit (`audit.csv`)
* **The conclusion survived other models on the same images.** At 128 labels the gains over equal sampling were +1.52 points with only ViT heads trained, +1.11 with ViT ridge, and +1.23 with ResNet ridge. These reuse the same groups and labels. They provide no independent dataset replication.

## Does this save labels?

The additional budget plan (`budgets_protocol.json`) was frozen before seeing the vision classification outcomes. ViT results below use the same 24 steps per fit.

| Budget | Equal | Feedback | Swapped | Feedback vs equal in points, 95% interval |
|---:|---:|---:|---:|---:|
| 64 | 63.87% | 64.41% | 64.55% | +0.54 [−0.62, +1.70] |
| 128 | 70.14% | 71.69% | 71.75% | +1.55 [+0.15, +2.95] |
| 256 | 74.59% | 75.81% | 75.80% | +1.21 [+0.22, +2.20] |

We ran a post hoc grid (`price_protocol.json`) of additional equal splits on the same streams and seeds. Feedback at 128 labels scored between equal sampling with 144 (71.17%) and 160 (71.97%). Both paired intervals include zero. There is no established number of labels saved. Estimating the fixed score from an extra historical sample of 24 or 500 labels per group gave 71.15% and 71.84%, respectively. Measured comparisons (`price_comparison.csv`)

An exploratory 5,000-draw bootstrap resampled task pairs, pairs of training streams and test images within each class, sharing weights across policies. Its 95% intervals were +0.36 to +2.80 points versus equal sampling and −0.36 to +0.23 versus swapped counts. This check also conditions on the observed set of tasks. Bootstrap intervals (`crossed.csv`)

## Reproduction

The offline replay (`../replay.py`) verifies the SHA-256 manifests, recomputes accuracy from packed per-example correctness for the trained models, checks budget compliance, disjoint pairing and identical evaluation for identical fit inputs, and reconstructs the report tables. It needs no model weights. A repeated RunPod training run reproduced the 128-label output table and packed correctness exactly, including all 5,120 policy and learner records. Duplicate fits are shared within a learner. There were 1,533 unique training sets at 128 labels, 920 at 64 and 1,825 at 256.

For a new training run, work in a separate copy of the vision directory. Use Python 3.11, PyTorch 2.4.1 with CUDA 12.4, torchvision 0.19.1, NumPy 1.26.3 and pytest on a GPU. The archived jobs used a RunPod A40. Downloading the binary CIFAR archive may require resuming the transfer. The code checks its published MD5 before use. The archive and pretrained checkpoints are the only required large external inputs.

~~~sh
python -B -m pytest -q -p no:cacheprovider gpu_checks.py test_vision.py
python -B extract.py
python -B experiment.py
python -B finetune.py 128 64 256
python -B vision_evidence.py
python -B price.py
~~~

Compare the newly trained outputs with the originals before analysis. Training logs and elapsed times may differ, and numerical libraries can affect last digits. For fresh results, create new manifests **in the copy** with the corresponding filenames listed in outputs.sha256, budgets.sha256 and price.sha256, preserving the original manifests. Run vision_summary.py and price_analysis.py with NumPy, pandas and SciPy. Protocol files are local records and have no independent timestamp.
