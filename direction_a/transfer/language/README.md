> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Did the vision result carry over to language?

**Inconclusive.** With 256 labels and a shared BERT adapter, the weaker domain improved from 79.28% to 79.51%. The difference was **+0.23 percentage points**, with a paired 95% interval of **−0.35 to +0.81** and a two-sided sign-flip p-value of 0.4375. Three of five pairs improved. Average accuracy across both domains fell by 0.28 points and decreased for all five pairs. The corroboration criterion (`protocol.json`) failed. The plan was fixed after the image result and before acquiring the text examples or measuring their outcomes.

## What was measured

We used the [CLINC150 intent recognition benchmark](https://aclanthology.org/D19-1131/) at this [source revision](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data). We retained in-scope records only. The experiment assumes domain identity is available before paying for the specific intent and at prediction time. We simulated that access by mapping intents to domains using the supplied metadata. This assumption narrows the task to two 15-way classifications per pair. Routing errors and out-of-scope detection are outside the study.

Five pairs cover all ten domains. Each domain supplies 1,500 training utterances, 300 validation utterances reserved for the historical comparison and 450 official test utterances. Each pair has 32 repeated draws. The same acquisition rules (`../vision/label_policy.py`) as in the vision study start with 48 labels per domain, then buy the next 16 at a time in random order until 256 in total. The acquisition rule gets frozen representations and acquired fine labels. All schedules were saved before computing test accuracy. Adjacent draws use disjoint streams and exchange their final counts for the swapped control. Other draws can share records. Policies are compared on common streams, starts and test examples.

[Uncased BERT-base](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) had 109,482,240 original parameters. We froze these, cached the input to the final feed-forward sublayer and trained a rank-four update to its input matrix, applied at every token before GELU. We used masked mean pooling over at most 32 tokens including special tokens. The adapter has 15,360 parameters. The two 15-class heads have 23,070. The 24 AdamW steps, equal domain losses and matched initialization follow the [vision study](../vision/README.md). Identical train sets in a draw share a fit, leaving 700 distinct fits per learner. Ridge uses frozen features, training centering, unit normalization and penalty 0.1. The historical allocation uses 16 separate 208/92 splits of the extra validation sample for each domain to maximize mean weaker-domain ridge accuracy.

## Results

The score is the lower of two test accuracies per draw, averaged first over draws then over domain pairs.

| Label allocation | BERT adapter | BERT features with ridge |
|---|---:|---:|
| Equal | 79.28% | 82.49% |
| Repeated feedback | 79.51% | 82.68% |
| Freeze after the pilot | 79.53% | 82.77% |
| Swap feedback counts across streams | 79.67% | 82.76% |
| Fixed using 300 historical labels per domain | 79.61% | 83.13% |
| Largest leave-one-out prototype log loss | 77.92% | 82.12% |
| Largest prototype entropy on next batch | 78.24% | 81.94% |
| Reverse the updated allocation | 78.03% | 81.62% |

With only five pairs, a two-sided exact sign-flip test has minimum p-value 0.0625. The paired t intervals describe these pairs under stronger assumptions. Feedback was 0.16 points below the swapped allocation (paired t interval −0.30 to −0.02, sign-flip p = 0.125). Secondary comparisons were unadjusted. No independent benefit from responding to each run was established. On these settings, using ridge had a larger effect on accuracy than changing how examples were bought.

Two of 4,500 test utterances matched a training utterance after trimming spaces and ignoring case. Removing them from scoring changed the adapter gain from +0.229 to +0.231 points. This check covers exact text overlap only. All scores (`summary.csv`) · [Task scores](tasks.csv) · [Contrasts](contrasts.csv) · Versions, sources and checksums (`details.json`)

## Reproduction

The offline replay (`../replay.py`) runs the CPU test and analysis (`analyze_text.py`) from archived schedules, bit-packed correctness, label counts and overlap masks. The script checks checksums and recomputes all reported accuracies. The analysis is independent of model downloads. The overlap mask was exported separately in the original job. The current preparation function saves the same mask alongside the duplicate count.

To retrain use a **separate copy** with the sibling vision folder present. From the copied language folder use Python 3.11, PyTorch 2.4.1 with CUDA 12.4, NumPy 1.26.3, transformers 4.46.3, safetensors and pytest. The training code (`run_text.py`) downloads the pinned dataset and weights. Retain the original manifests for comparison. Regenerate outputs.sha256 only in the copy for analysis of newly generated results, since details.json contains run time.

~~~sh
python -B -m pytest -q -p no:cacheprovider gpu_language_checks.py ../vision/test_vision.py test_overlap.py
python -B run_text.py
sha256sum schedules.csv scores.csv correct.npz details.json overlap.npy > outputs.sha256
python -B analyze_text.py
~~~

The last step also requires pandas and SciPy. These experiments used one RunPod A40. All computation on test examples was confined to evaluation, the exact-overlap check and processing through a fixed encoder with no learned preprocessing.
