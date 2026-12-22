> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Which ten examples should a classifier learn from?

We trained a small model to predict which label would most improve classification on **different examples**. It learned from old image tasks and chose new images and text examples one at a time. We gave it ten labels, a pool of sixty candidate examples, and a known vocabulary of five classes. It could see all candidate features, including unlabeled ones. It could not inspect any test inputs during acquisition or choose examples using unavailable labels.

The [primary protocol](protocol.json) passed. Accuracy on three external datasets averaged **87.58%**, against **87.09%** for MaxHerding and **75.08%** for random sampling. The average improvement over MaxHerding was 0.49 percentage points, paired 95% interval 0.15 to 0.83, with wins on 43 of 59 groups. At equal cost all five prespecified conventional comparisons had positive lower endpoints. The learned rule also beat the version trained without access to the answers and a version that stopped updating after five labels. The uncertainty calculation derived from our model did not add a measurable advantage over an otherwise similar learned rule.

Two fresh datasets gave a weaker result. Ten selected labels beat fifteen random labels on average, but twenty random labels won. Those data do not establish superiority over strong active selection. The largest gains are against teams currently sampling uniformly at random.

## Use the trained selector

request_labels.py (`request_labels.py`) takes an array of embeddings and a callback. It returns the ten requested indices and a function that classifies new embeddings. The fitted file (`fit_active.json`) contains numerical decision trees and requires no further training. Work from this directory. Use NumPy, SciPy, scikit-learn and Numba. No cloud account is required to select examples.

~~~python
from request_labels import label_pool

# ask(i) obtains just the requested candidate's integer class, from 0 to 4.
ids, predict = label_pool(candidate_embeddings, budget=10, ask=ask)
test_predictions = predict(new_embeddings)
~~~

Use a fixed encoder throughout the task. The default predictor uses nearest normalized class means. Pass head='ridge' for the other tested classifier. This selector assumes five classes and nondegenerate embeddings. The training range was 60 candidate examples and up to 15 sequential purchases. Each purchase may require a separate reply. A method that sends all ten requests at once could be faster in practice. A missing class cannot be learned from the available pool. Source labels and encoder pretraining are prior investments. There is no need to have labels for the new task before the first purchase.

## How we moved from the theory to a working rule

Our earlier controller improved the evidence score it used for selection but sometimes hurt actual prediction. Here we pay attention to the change in accuracy on independent data. We use the idea that an observation is valuable if it can resolve a decision that matters elsewhere.

1. Normalize the frozen embeddings, subtract the mean of the unlabeled pool and normalize again. The first request maximizes smooth similarity coverage. For all later requests compute density, coverage, distances to labeled points, label counts, uncertainty and neighborhood agreement. These features are unchanged by renaming classes.
2. A ridge model estimates how much a new example could reduce uncertainty across the pool. Given the centered feature kernel K plus 0.05, purchased set S, and ridge penalty 0.25, the residual covariance C is K minus K[:,S] times the inverse of (K[S,S] + 0.25 I) times K[S,:]. An additional observation j reduces total modeled variance by the sum of C[i,j] squared over i, divided by (C[j,j] + 0.25). We include variants weighted by current ambiguity and class evidence. This nominal reduction alone performed poorly. It describes a Gaussian surrogate.
3. On old labeled tasks, compute the actual accuracy change after each possible purchase by exact rank-one ridge refits and updates to normalized class means. Score the changes on other source examples, subtract the average change for the same state and train 100 small gradient-boosted trees. The model learns which candidates are better than other available choices given the current state. At deployment recompute after each answer.
4. The selector only decides which labels to request. The final classifier learns solely from the purchased labels and features. We also trained a transformer adapter (`adapter_protocol.json`) to check whether the ranking depended on which classifier we fitted.

The connection to the [earlier theory](../../multirank/README.md) is a design hypothesis. The low-rank posterior theorem does not prove a guarantee for this empirical rule. Learning expected error reduction on source tasks has a direct precedent in [Konyushkova et al.](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8ca8da41fe1ebc8d3ca31dc14f5fc56c-Abstract.html). See the baseline review (`../related.md`) for links and differences.

## Development and held-out comparisons

A fixed permutation of [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) gave 60 training classes, 20 validation classes and 20 reserved classes. The selector fit uses 7,200 old labeled images, and development uses a further 2,400. No official test example supplied a fitting reward. Previous work in this project evaluated different tasks using CIFAR-100 and CLINC150, so we distinguish these new selection evaluations from wholly new datasets.

* The initial fit (`learn.py`) used 4,800 source states, each with a 100-point balanced pool and 500 other source examples to estimate ridge accuracy. Ordinary geometric and uncertainty rules supplied the histories. First validation (`first_validation.csv`) showed that prototype classification was strong and that the source tasks were often easy.
* The refit (`refit.py`) used 6,000 source states on the same training classes, this time mixing balanced and unbalanced 60-example pools, including trajectories generated by the first learner and scoring against 200 other examples. The target averaged ridge and prototype gains. The second validation (`validation.csv`) determined the primary classifier and the strongest conventional comparator. We chose the full model for the study before scoring any held-out tasks. The reduced model was close on validation and remained competitive on test.
* The locked protocol and implementation hashes (`protocol.sha256`) precede scoring the held-out tasks. Separate protocols cover the adapter and the subsequent replication. These are local records, without independent time stamps.

The primary evaluation used [Flowers102](https://github.com/pytorch/vision/blob/main/torchvision/datasets/flowers102.py), [Describable Textures](https://www.robots.ox.ac.uk/~vgg/data/dtd/), and [CLINC150](https://aclanthology.org/D19-1131/). We formed disjoint groups of five classes by a fixed random permutation, omitting only the incomplete groups. There are 20, 9 and 30 groups respectively. Each group has 24 paired draws in each of two regimes. Balanced pools have 12 candidates per class. Skewed pools have randomly permuted counts of 4, 8, 12, 16 and 20. These are experimental sampling choices. There are no class quotas in the acquisition algorithm.

The final score gives equal weight to all five classes on the official test split, then to draws and regimes within a task, to tasks within a dataset and to the three datasets. Intervals use a Welch calculation over paired task effects with equal dataset weights. They are descriptive and conditional on the source training, fixed group partition, pretrained encoders and test archive. Repeated draws reuse images. Tasks in different datasets sometimes reuse the same randomization seed. Thousands of draws are not thousands of independent tasks. Secondary comparisons have no multiplicity correction.

| Ten-label policy | Accuracy | Full method advantage, points and 95% interval |
|---|---:|---:|
| Full learned rule | 87.58% | Reference |
| Learned without covariance features | 87.59% | −0.01 [−0.13, +0.12] |
| Uncertainty-weighted herding variant | 87.27% | +0.31 [+0.06, +0.56] |
| Freeze after five labels, impute remaining answers | 87.26% | +0.32 [+0.17, +0.48] |
| MaxHerding | 87.09% | +0.49 [+0.15, +0.83] |
| Learned geometry only | 86.93% | +0.65 [+0.43, +0.87] |
| K-means representatives | 86.71% | +0.87 [+0.46, +1.29] |
| Shared-diagonal Gaussian mixture | 86.65% | +0.93 [+0.46, +1.41] |
| Within-cluster typicality | 86.58% | +1.00 [+0.58, +1.42] |
| Ridge margin after five coverage purchases | 86.41% | +1.18 [+0.85, +1.50] |
| Integrated variance reduction | 85.69% | +1.89 [+1.32, +2.46] |
| Random | 75.08% | +12.50 [+11.93, +13.06] |

K-means uses five starts. The mixture uses this partition and at most 12 EM steps. The typicality variant ranks by distance to up to five nearest within-cluster neighbors. MaxHerding greedily increases the sum of maximum Gaussian similarities with unit bandwidth. Its uncertainty-weighted variant re-estimates bandwidth from the closest selected pair and uses one minus the top probability gap, computed from ridge scores with inverse temperature 10. These are implementations on identical embeddings, not reproductions of each publication's full training pipeline.

All metrics (`summary.csv`) · [Paired contrasts](contrasts.csv) · [Per-task results](tasks.csv) · All requests and scores (`final.csv.gz`)

### Where the advantage comes from

The learner bought at least one example of every class in 94.99% of episodes, compared with 92.95% under MaxHerding and 49.88% under random acquisition. With uneven pools its accuracy gain over MaxHerding was **+1.04 points** [+0.58, +1.50]. On equal pools it was **−0.07** [−0.39, +0.26]. On CLINC150, the uncertainty-weighted variant slightly beat the learned method. The method has no universal advantage.

The 10-label result beat 15 random labels by 4.82 points and 20 random labels by 1.21 points [+0.66, +1.75]. The latter difference was inconclusive on balanced pools alone. At 5 and 15 labels the uncertainty-weighted herding comparator was numerically ahead. The same 10-label selections used for ridge gave 87.04% versus 86.30% under MaxHerding. ViT features on the reserved CIFAR groups and ResNet-50 features on the same Flowers and DTD tasks are secondary checks. The overlap audit (`duplicates.csv`) found three exactly matching train and test feature vectors among 12,307 scored external test items. Dropping those items shifted the 0.489-point advantage by less than 0.001 points. This check is limited to exact float16 feature matches.

An exploratory comparison (`price_check.csv`) of early stopping is stricter. Nine active labels scored 86.75%, versus 87.09% with ten MaxHerding labels (difference −0.34 points [−0.71, +0.03]) and 87.27% with ten uncertainty-weighted labels. We cannot claim a one-label saving against those methods. The live callback interface reproduced all 118 original selections checked, one draw per task and regime, with the same accuracies to floating-point tolerance. Online parity check (`online_check.csv`)

### Actual vision transformer tuning

An additional check was specified after launching the original jobs and before inspecting their outcome scores. We used the stored query lists for ViT-B/16 on Flowers and DTD. The rank-four update in the first linear map of the final feed-forward sublayer and the five-class linear head were trained for 24 full-batch AdamW steps. Earlier layers stayed frozen. Each episode shared initialization across rules. All 13,920 fits used the same training procedure.

At ten labels, accuracy reached **80.79% versus 79.69%** under MaxHerding (+1.10 points [+0.53, +1.68]), 79.85% under uncertainty-weighted herding, and 68.44% for random. It also beat the frozen pilot by 1.08 points. The reduced method remained statistically tied. Absolute results favored a frozen encoder with prototype classification on those image tasks. [Adapter fits](adapter.csv) · Training implementation (`adapt.py`)

## Natural class frequencies on two additional datasets

After the first results we locked a follow-up (`external_protocol.json`) on [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) and [GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks). All model weights stayed the same. Each of 15 text and 8 image groups used 64 unstratified draws from the five-class training pool with no rejection if a class was missing. The traffic training archive supplied through torchvision is the online-competition subset. We retained one seeded frame for each of its 888 training tracks, then scored all test frames in the selected classes. We removed exact normalized train/test text overlap before embedding and three additional exact Banking77 vector matches from evaluation.

| At ten selected labels | Learned | MaxHerding | Weighted herding | 10 random | 15 random | 20 random |
|---|---:|---:|---:|---:|---:|---:|
| Banking77 | 76.42% | 75.73% | 76.60% | 65.52% | 73.42% | 77.49% |
| Traffic signs | 54.27% | 53.55% | 54.42% | 48.91% | 53.77% | 56.76% |
| Equal dataset average | 65.34% | 64.64% | 65.51% | 57.21% | 63.59% | 67.12% |

**The two primary replication criteria failed.** The paired difference versus ten MaxHerding labels was +0.70 points [−0.47, +1.88]. Twenty random labels won by 1.78 points [0.72, 2.85]. A secondary comparison against 15 random labels favored the ten selected labels by 1.75 points [+0.57, +2.92]. The direct benefit of feedback over the frozen pilot was inconclusive. The [full table](natural_contrasts.csv) includes occurrence-weighted accuracy and comparisons with 8 and 9 purchases. Group inference uses whole tasks, not correlated frames. Raw episode summaries (`natural.csv.gz`)

## Reproduction

The parent offline replay (`../replay.py`) runs the tests and reproduces the summary tables from archived requests and scores without access to labels or GPUs. For a full run, use a separate working copy. Our RunPod environment used an NVIDIA A40, Python 3.11.10, torch 2.4.1+cu124, torchvision 0.19.1, transformers 4.46.3, NumPy 2.2.6, scikit-learn 1.5.2, SciPy 1.17.1 and Numba 0.61.2. Use pandas, safetensors and pytest as well. Different numerical libraries may produce small changes in the serialized arrays. The feature cache hashes, model revisions and split counts are recorded in the corresponding JSONs. Imaging uses torchvision weight transforms with no augmentation. BERT pools the last hidden state over non-padding tokens with maximum length 32. Archives are checked by torchvision. Download interruptions may require resuming the public transfers.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider
python -B -m pytest -q -p no:cacheprovider gpu_adapter_checks.py
python embed.py cifar_vit flowers_vit dtd_vit flowers_resnet dtd_resnet clinc_bert
python external_embed.py
python compare.py first_validation
python compare.py validation
python compare.py final
python cache_last.py
python adapt.py
python natural.py
~~~

These commands use the archived learned selectors and overwrite results in the working copy. To re-learn models, run learn.py 4800 followed by refit.py in a separate training copy. They use two OpenMP threads in the original fitting run. Refit files can differ across libraries, so compare those weights to the locked ones before claiming identical reproduction. Preserve the original digests. To analyze fresh results in the working copy, hash final.csv and adapter.csv separately into scores.sha256 and adapter.sha256, hash natural.csv banking.npz signs.npz into natural.sha256, gzip copies of final.csv and natural.csv, and run active_summary.py and natural_summary.py. The optional duplicate_check.py and price_check.py accept FEATURES pointing to the directory of NPZ caches. In this workspace it defaults to ~/.cache/devinterp/practical.
