> **Historical study.** The [data guide](../../../docs/data.md) describes this release. Plain file paths may refer to artifacts retained only in the original project.

# Reproduction and interpretation

## Recalculate all statistical comparisons on CPU

From this directory use Python 3.11 with NumPy, SciPy, PyTorch, Pillow and pytest. Keep the parent research directory available. The input checksums (`inputs.sha256`) concern raw feature caches, which stay outside the code distribution. The result archives, trained heads, previous comparator scores and analysis scripts are in the workspace.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -c short_protocol.sha256 wide_protocol.sha256 short_results.sha256 wide_results.sha256
for panel in confirm prior dev stress
do
    python -B results.py "$panel"
done
python -B consistency.py
python -B -m pytest -q -p no:cacheprovider *_checks.py
~~~

Each short or wide archive stores per-group arrays indexed by draw, label budget, method and metric, plus the number of unrepresented names. The keys for methods are explicit in each archive. The short and wide archives use identical draws. The analysis (`results.py`) verifies this pairing, all score ranges for finiteness, the balanced-accuracy identity and the expected 1/r relationship between the two recalls. Complete or mixed-coverage rows leave missing-only recall cells blank. In all CSVs, gain is the primary model minus the comparison, so a negative false alarm gain favors the primary.

For each panel, the report CSV covers all budgets and coverage subsets. The five CSV selects the five-label incomplete condition. In confirm there are 63 comparisons, including 34 previous methods and diagnostics, five additional threshold rules for the old residual network, and 24 comparisons crossing two historical training sizes, two ensemble sizes and six decision rules. Separately, 36 entries cover the two new architectures and their average at both training sizes under six decision rules. The primary is short_mix+0.1. In prior, dev and stress the GPU reran the old residual model and the new retrainings. Consistency (`consistency.py`) reads the other 33 baselines from the previous paired archives, verifies matching coverage and checks numerical agreement on the common control. The previous GPU used an A40 and this study used an RTX 4090.

## Exact scoring rules

In each draw let r be the number of missing names, p the fraction of true missing-class inputs sent to any missing ID and a the accuracy among represented classes. Equal true-class weights give fixed-name recall p/r when r is positive and balanced accuracy ((5−r)a+p)/5. The graph and pair models give identical scores to unrepresented IDs. The evaluator computes both metrics independently and checks the identity. Tie credit is fractional, including ties crossing the seen and unseen boundary.

There is a direct cost interpretation for the two nonconstant offsets. With a uniform class prior, let u denote the conditional probability of novelty and v the largest probability of a represented class. The unrepresented name worth u/r wins if it exceeds v. Adding λ times detection recall to balanced accuracy changes the value to (1+5λ)u/r. Adding λ times correct-name recall instead gives (1+5λ/r)u/r. With calibrated score differences these rules imply logit shifts log(1+5λ) and log(1+5λ/r), respectively. We evaluated the second formula at λ=0.08 as utility. Conditional uses 0.3 for one missing name and 0.1 otherwise. The remaining four rules have offsets 0, 0.1, 0.2 and 0.3. The models are approximations without verified posterior calibration.

We divide each dataset's mean eligible score sum by its mean eligibility count over class groups. The [earlier ratio estimator](../analyze.py) forms one influence value per group. Paired differences use the same groups for both methods. We average the four means equally and add the four estimated variances of the means divided by sixteen. The t critical value uses Welch–Satterthwaite degrees of freedom. The 63 pooled pairwise intervals are marginal. Taking the conjunction of positive lower bounds tests a joint superiority claim, without giving simultaneous confidence bands or a generalization interval for future datasets.

The operating-point diagnostic (`operating.py`) sorts each draw's missing-versus-best-known margin together within dataset and missing count. It credits the correct represented alternative or 1/r for a correct missing detection. It merges tied margins, searches all thresholds and interpolates adjacent thresholds to match false alarm rates. The AUROC compares the posterior log odds of any missing name on a missing versus represented example within each draw and gives half credit to ties. These are exploratory tests. In [the summary](operating_summary.csv), accuracy and recall columns repeat the fixed primary model's results, while oracle_accuracy and matched_recall describe the named model. Aggregation weights strata by eligible draws within domain, then weights domains equally.

## GPU replay

Use the [previous flat staging layout and dependency versions](../reproduce.md#gpu-evaluation) with the parent directory's Python, model, JSON and checksum files, including mechanism.py. Include the five upstream scripts listed there. Copy this directory's Python, PT, plan.md, inputs.sha256 and launch.sh into the staging directory. Keep all 28 earlier feature archives alongside the code, including the 17 listed in the previous source and historical studies. The custom new tasks follow [these data instructions](data.md). Running bank.py in the staging directory reads the training NPZs there. Alternatively run it in the external cache directory with the original host caches available. No source test row enters either bank.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bank.py
TOKENIZERS_PARALLELISM=false python -u new_domains.py dbpedia ledgar berlin places
sha256sum -c cache.sha256 cache2.sha256 small.sha256
# Skip model fitting to replay the supplied heads.
for size in short wide
do
    python -u train_graph.py "$size" ref graph
    python -u train_graph.py "$size" pairs
done
python -u extra_seeds.py
bash launch.sh short
bash launch.sh wide
python operating.py
~~~

The two launch scripts wait for training files and old caches, allowing overlap with training. Stage those files first for a standalone run. The two training invocations reset the episode seed after model initialization. All architectures use the same episodes within a bank and seed. Each fit uses 2,800 updates of 96 tasks. The short bank reproduces the previous 15 classes per historical domain and 48 training examples per class. Wide includes all 673 eligible training classes in those ten domains, at 48 rows each. The two banks contain 7,200 and 32,304 rows, respectively, including 7,198 and 32,296 distinct stored embeddings. The acquisition-free comparison uses the same five inherited labels on every draw.

The plan and implementation hashes on the pod were written before each evaluation, with the second bank still training when the first evaluation began. They are local provenance records without external registration. The pilot (`pilot.log`) uses one seed from each small training run and the first eight eligible groups from each of six previously examined domains. No outcomes on the four new domains entered the choice of model or decision rule. Hardware and library variations can affect ties and serialized weight hashes. Use archived outputs for the exact results.

## Verification using the original caches

The host stores new embeddings and both source banks under `~/.cache/devinterp/advance`. The two prior historical feature directories are `~/.cache/devinterp/practical` and `~/.cache/devinterp/frontier`. From this directory use the following commands.

~~~bash
python -B audit_run.py
python -B sensitivity.py
~~~

The audit log (`audit_run.log`) covers checksums, source bank reconstruction, cross-domain overlap and independent CPU scoring. For each of the two training sizes the audit selects a draw with one and two missing IDs where available from each new domain's first group at all three budgets. All five metrics agreed with GPU output in 44 replays. The only overlap was candidate row 9,411 of DBpedia against the larger bank. The sensitivity analysis (`sensitivity.log`) excludes all draws from its group. The raw images, sentences and pretrained encoders stay outside the classifier bundle.
