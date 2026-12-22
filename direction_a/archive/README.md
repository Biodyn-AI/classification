# Archived acquisition failed the prespecified transfer test

On 42 unseen two-gene combinations in K562 cells, the target-aware policy gave a lower point estimate of prediction error than predictive variance after 16 acquisitions. The paired difference was −0.00210 in squared log-normalized expression units, with a 95% condition-bootstrap interval of −0.00579 to +0.00103. The interval against random acquisition also crossed zero. On these data, the simpler additive predictor given only the single-gene observations outperformed every acquired interaction model.

## What was held out

The source was the original filtered count matrix and guide assignments for GEO GSE133344. Of 111,668 matrix barcodes, 104,507 had a matched good-coverage assignment. The original matrix contained 33,694 transcripts and 362,199,631 nonzero entries. We summed counts before normalization within the declared groups. The 256 transcripts were selected solely by abundance in training controls. Source files have SHA-256 digests in `source.sha256`. [Norman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6746554/) · [GEO source files](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/)

Libraries 1–4 provided 105 single-gene reference conditions and 84 available double conditions. We withheld 42 other complete combinations by hashing their identifiers. Only the four readouts from libraries 5–8 were scored for each test combination, totaling 5,973 cells. The acquisition rule could use the identity of each target combination and the single-condition features. Its input contained no held-out pair response. The full split, predictors, score and stopping rule are in `protocol.md`. Its SHA-256 was recorded locally and reported to the coordinating researcher before accessing the expression counts.

## Results

The predictive target was the full panel of 256 log-expression changes relative to the matching library control. Each complete pair and each of its four technical libraries received equal weight in the primary MSE. The interaction model corrected the additive prediction using a ridge prior on bilinear features of the two single-gene profiles.

| Acquisition for the same interaction predictor | 0 queries | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Target-aware expected variance reduction | 0.013708 | 0.014891 | 0.016111 | 0.018911 |
| Maximum predictive variance / Fisher log-determinant | 0.013708 | 0.014989 | 0.016838 | 0.021011 |
| Infinitesimal target susceptibility | 0.013708 | 0.015069 | 0.016218 | 0.021936 |
| Euclidean diversity | 0.013708 | 0.014744 | 0.021342 | 0.022961 |
| Random, average of 32 paths | 0.013708 | 0.016079 | 0.018304 | 0.021613 |

At budget 16, the target-aware minus random difference was −0.00270, with a paired 95% interval of [−0.00579, +0.000030]. Removing each held-out library in turn preserved the sign of both comparisons. Variation across held-out pairs still allowed a reversal under the prespecified bootstrap. The standard deviation of the random paths' final average MSE was 0.00265.

| Predictor given the target-aware policy’s data | MSE | Centered cosine |
|---|---:|---:|
| Linear main effects with ridge correction | 0.012530 | 0.7946 |
| Additive prediction from singles only | 0.013708 | 0.7821 |
| Bilinear feature ridge correction | 0.018911 | 0.7271 |
| Mean of training singles | 0.031849 | 0.0000 |

The mean is the reference for the centered cosine, so its centered prediction has zero norm and receives zero by convention. The complete numerical results for every policy and predictor are in `scores.csv`; `decision.json` contains the paired differences, intervals and leave-one-library-out sensitivity. The `scores` array in `group_scores.npz` has axes policy, budget, predictor, metric, test pair and test library.

**Decision.** The prespecified transfer gate failed. The Gaussian feature model's goal-oriented acquisition is a working proxy for target-aware design in an archived setting; it does not implement the restricted singular-model theorem. This pilot supports neither an archive-level acquisition advantage nor escalation to a large adaptation run. Its interval conditions on the source libraries, fitted models and target-pair split. Shared constituent genes, technical library replication and a single cell line limit generalization to new genes, experiments or cellular contexts.

## Reproduction

From this directory, the compact panel reproduces all reported policies without a network request. It stores integer constituent indices and normalized group outcomes in a numeric NPZ archive. Four synthetic controls check grouping, split isolation, the target acquisition against brute-force variance reduction, and the exact-additive limit.

```sh
shasum -a 256 -c protocol.sha256
python3 -m unittest test_archive.py
python3 evaluate.py
```

To rebuild the panel from the original public files, run the following from the same directory. Processing uses one CPU, about 1 GB RAM on the measured run, and no GPU. The reference environment used Python 3.9, NumPy 1.26.4 and pandas 2.3.3.

```sh
archive_cache="$(mktemp -d)"
geo_base="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/GSE133344_filtered"
for item in barcodes.tsv.gz cell_identities.csv.gz genes.tsv.gz matrix.mtx.gz; do
  curl -fL --retry 2 "${geo_base}_${item}" -o "${archive_cache}/${item}"
done
source_manifest="$PWD/source.sha256"
(cd "$archive_cache" && shasum -a 256 -c "$source_manifest")
python3 prepare.py "$archive_cache"
python3 evaluate.py
```
