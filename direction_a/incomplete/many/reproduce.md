# Design, checks and reproduction

[Report](README.md) · [Evaluation plan](plan.md) · [Batch acquisition plan](purchase_plan.md) · [Budget plan](savings_plan.md) · [Open-set plan](open_plan.md)

## Why the class count matters

Let K be the number of possible IDs and r the number absent from the labeled prefix. Treat the class prior for balanced accuracy as uniform. Assume the missing IDs are exchangeable given the observations. They are arbitrary indices without descriptions or other identifying information. If the total posterior probability of the missing event for a particular input is u, each missing ID has probability u/r. Write v for the highest posterior probability of a represented ID. For r positive, expected accuracy favors a missing ID exactly when u/r exceeds v, allowing either decision at equality. A separate binary decision about novelty under equal costs instead compares u to one half.

If a is represented-class accuracy and p is the fraction of true missing examples assigned to any missing class, exact missing-ID recall is p/r under uniform tie breaking. Balanced accuracy is ((K−r)a+p)/K. Thus, for r positive, the sharp upper bound is (K−r+1)/K. It is attained if observations separate the represented classes perfectly from each other and from all missing classes. With r zero, the ceiling is one. The evaluation code checks both identities on every draw. At 20 random labels, the five-domain mean ceiling was 68.48%. At 50 labels across 50 classes it was 64.44%. The measured gaps below these bounds also reflect imperfect features and class evidence.

For a fixed pool of N rows containing nᵢ members of class i, b labels drawn without replacement leave class i unseen with probability C(N−nᵢ,b)/C(N,b). Sum these probabilities to obtain E[r]. The average ceiling over **all** draws is 1−E[(r−1)₊]/K. For a uniform random prefix this loss equals (E[r]−Pr(r>0))/K. A single additional label that first covers an unrepresented class raises the ceiling by 1/K if at least two classes were still missing. A label that repeats a class can still improve recognition. This distinction motivates testing both coverage and predictive gain as purchase objectives. The counting result alone cannot predict the benefit of a particular feature-based rule.

## Estimation and comparisons

* [Evaluation](evaluate.py) uses one random permutation of the class IDs per dataset and discards a final partial group. For the similar-class variant, start at the first randomly permuted ID and fill each group by decreasing cosine similarity to its candidate-side class mean. Use the nearest remaining ID as the next anchor. Reshuffle each such group. This construction uses the dataset labels to define episodes before sampling. The classifier sees only purchased labels. Ten distinct held-out queries per class are drawn once per group. Candidate rows never include a test query. Pool resampling and label allocation are paired across methods.
* Each ordinary group gets 32 draws. Each DINOv2 test split gets 96 draws on a single group. For balanced one- or five-shot conditions, sample that many labels without replacement within every class. Keep the same support with and without additional unpaid observations. All feature inputs are unit-normalized, centered by the mean of the normalized pool, then normalized again. Only the pool can send messages to an independent query. For each tie the score is the expected credit from choosing uniformly over all winners.
* [The classifier](networks.py) uses shared class and edge operations. The two sets of three logits are averaged and an offset of 0.1 is added to each unrepresented ID. In exact arithmetic these IDs are symmetric. The evaluator explicitly ties them before applying offsets. Training uses cross entropy on fixed ID predictions and an auxiliary pair loss for the pair networks. All new classifiers use the same source sampler within a bank. Each training seed runs 2,600 updates with AdamW. The short bank contains 7,200 rows from 150 classes. The wide bank contains 32,304 rows from 673 classes across the same ten training domains. No target labels enter these training jobs.
* The 42 settings are five offsets each for the untrained extension of the previous winner, short and wide three-network residual readouts and the wide six-network residual readout. The other 22 settings are 11 methods with their own represented ranking and 11 swaps using the six-network residual ranking. The methods are EOL, OSLO, OSTIM, LaplacianShot, centered nearest prototype, one- and three-neighbor novelty with prototype classification, linear and Gaussian ridge, logistic regression and soft k-means. The 14 graph, pair and mixture variants count as the model family, including the fixed primary. [Detector details](rivals.md) and [OSLO and OSTIM adaptations](../literature.md) identify changes to the published algorithms. The extension preserves the old five-way predictions, tested on identical inputs. The networks with an explicit size input require new weights.
* [Calibration](controls.py) draws 720 source tasks per K and label budget, including 50-class source tasks for the detectors. It maximizes fixed-ID accuracy by comparing each possible cutoff's expected novel-ID benefit against the represented credit lost, pooling sparse missing counts. This calibrates the competing detector decisions on random prefixes. The same cutoffs are applied unchanged after active selection. When all IDs are represented the detector branch is disabled. Novelty cutoffs are unnecessary for the threshold-free open-set comparison.
* [Statistics](statistics_many.py) averages eligible draws per domain, then domain estimates equally. The denominator for random and double budgets counts draws with r positive. For other tasks all draws are eligible. An influence value per disjoint class group accounts for a random denominator. Within each domain, use the sample variance of paired influence differences divided by the group count. Combine variances of the means with squared equal-domain weights and form 95% t intervals using Welch–Satterthwaite degrees of freedom. See the [earlier estimator](../analyze.py). These are marginal comparisons conditional on datasets, training and embeddings. The highest rival mean is selected with hindsight. Positive lower bounds against every setting do not give a simultaneous confidence band. Reused groups across protocols do not count as independent evidence.
* [Operating points](operating.py) group the scores by dataset and r, merge ties and search all thresholds on the test answers. To match false alarms, interpolate adjacent thresholds. Within each draw AUROC compares every missing example to every represented example with half credit for ties. For learned methods the AUROC uses total missing log odds. The matched decision uses the best missing logit minus the strongest represented logit. In [the summary](operating_summary.csv), fixed accuracy, recall and false alarms refer to the proposed model. The flag columns also refer to the proposed model, using unadjusted total missing mass above 0.5. Oracle accuracy, matched recall and AUROC refer to the named method.
* [The learned selector](acquisition_net.py) predicts the change in one-nearest-neighbor accuracy on source queries, scaled by K, and the chance of finding an unrepresented class. It estimates both from geometry and the selection mask. The greedy score adds 0.25 times that chance to predicted gain. Training mixes random prefixes and prefixes from the current rule. Its three seeds each receive 3,000 updates. The [classical controls](acquisition.md) include [Gaussian MaxHerding](https://arxiv.org/abs/2407.12212) in [the batch experiment](purchase.py). For every possible purchase, sum over pool points the positive improvement of Gaussian similarity over their current best match. Choose the largest sum. On normalized features the kernel is exp((cosine−1)/σ²). The classifier always uses the same fixed offset. The [savings test](savings.py) uses σ=0.5.
* [The separate open-set experiment](open_test.py) samples a permutation of all 20 test classes and five queries per class on every draw. Its one-shot supports are nested in the five-shot supports. The known classes are the first ten randomly assigned IDs. Full-batch controls center features using support and all queries. The networks re-center separately on support and 80 unpaid rows, scoring the remaining 20 in each of five folds. Known accuracy ranks only supported classes. AUROC and joint area use each method's novelty score. The latter is the average over known/unknown pairs of a correct known prediction times correct ordering, with half credit for tied novelty. The released [EOL implementation](https://github.com/mattochal/enhanced-outlier-logits/blob/717b82fc79dc76b879dbb66ac94ffbd69295e106/src/all_in_one/eol.py) was also checked independently on synthetic full-batch tasks. There were no represented-argmax or novelty-order differences on 1,600 queries per precision.

## Recalculate on CPU

Use this directory with the parent project available. Python 3.11, NumPy, pandas, SciPy, matplotlib, pytest, Pillow and PyTorch are sufficient for analysis and tests. The released classifier needs only NumPy and PyTorch. The two acquisition archives and open-set archives report all draws. The main archives also preserve rows dropped by conditioning. The axes for independent classification are group, draw, configuration, method and metric. Gain columns subtract the named method from the primary column's reference. In savings.csv the random_40 reference consequently has a negative gain when a selected method does better.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider *_checks.py
python -B statistics_many.py main*.npz hard20.npz prior20.npz dino20.npz
python -B overview.py
python -B operating_summary.py
python -B purchases.py buy_*.npz
python -B savings_results.py save_*.npz
python -B cpu_choices.py report
python -B open_summary.py
python -B figure.py
shasum -c outcomes.sha256 purchases.sha256 purchase.sha256 diagnostics.sha256 open.sha256 savings.sha256 cpu.sha256
~~~

[The audit](audit.py) additionally requires the original embeddings. Run `python -B audit.py` from this directory. The host caches are under `~/.cache/devinterp/many` and `~/.cache/devinterp/advance`. The script checks the protocol, scores and input hashes. It repeats 1,000 independent-query predictions from five first draws on CPU, and repeats all three selected budgets with the archived GPU orderings. All matched. Later greedy choices can change with floating-point rounding across devices. A [full replay](cpu_replay.csv) scored the packaged CPU selector's choices for all 1,856 draws using GPU inference. At 20, 25 and 30 selected labels each mean differed by less than 0.01 percentage points.

The eight new datasets have no exact float16 feature match with either historical training bank. The smaller bank contains two duplicated rows and the wider bank eight. The earlier DBpedia candidate row 9411 matches one training embedding and occurs in one pool in group 3. No test query matches. Removing that whole group gives 63.09% with 25 selected labels versus 61.69% with 40 random labels on the earlier four. See the clean rows in savings.csv. Pretraining overlap, similar text and near-duplicate images remain possible.

## Rebuild on RunPod

The completed job used one RTX 4090, Python 3.11.10, PyTorch 2.4.1+cu124, torchvision 0.19.1, NumPy 1.26.4, SciPy 1.13.1, PyArrow 17.0.0 and transformers 4.46.3. Also install Pillow, requests, pytest and safetensors. Use the thread limits above. Stage the project files in an empty scratch directory so the commands cannot replace the original archives. From this directory use the following copy list, with STAGE set to that scratch directory.

~~~bash
cp *.py *.pt *.sh *.json plan.md open_plan.md savings_plan.md purchase_plan.md "$STAGE/"
cp ../{analyze,cases,oslo}.py ../advance/{bank,new_domains,challenger,pairs}.py "$STAGE/"
cp ../advance/short_{graph,pairs}_*.pt ../../practical/active/embed.py "$STAGE/"
~~~

Use the [previous bank and four dataset instructions](../advance/reproduce.md) or stage the six existing archives short, wide, berlin, places, ledgar and dbpedia from the host. For the five new datasets follow the [vision](vision.md) and [text](text.md) instructions. For DINOv2 stage config.json, model.safetensors and preprocessor_config.json from the [pinned model](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) under data/dino. [Encoder hashes](encoders.sha256) include the container path to the ViT checkpoint. [Standard data](standard_data.py) pins the test-only mirrors of [CIFAR-FS](https://huggingface.co/datasets/GATE-engine/cifarfs), [FC100](https://huggingface.co/datasets/GATE-engine/fc100) and [miniImageNet](https://huggingface.co/datasets/GATE-engine/mini_imagenet). Deduplicate per dataset and reserve 40% for queries within class. This leaves 12,000, 11,978 and 12,000 examples respectively. All inputs are frozen 768-dimensional features. The image model for these three splits uses the final DINOv2 class token. The other five datasets use ViT-B/16 or mean-pooled BERT.

~~~bash
cd "$STAGE"
python -u vision_data.py adversarial tiny nabirds
TOKENIZERS_PARALLELISM=false python -u text_data.py patents products
python -u standard_data.py
# Skip the next five commands when replaying supplied weights and thresholds.
python -u train_many.py short
python -u train_many.py wide
python -u more_ref.py
python -u controls.py
python -u acquisition_net.py
bash run.sh
python -u operating.py
python -u open_test.py
bash run_purchase.sh
python -u savings.py
python -u selection_audit.py
# Copy the supplied cpu_ids.npz into the staging directory for this check.
python -u cpu_choices.py score
~~~

To regenerate cpu_ids.npz on the original host, run `python -B cpu_choices.py select` with that host's feature caches. Data, device and library changes may affect floating-point ties, serialized weights and archive checksums. Use the supplied archives to reproduce the exact tables. The plan and hashes were kept locally and on the pod. They have no external registration or timestamp.
