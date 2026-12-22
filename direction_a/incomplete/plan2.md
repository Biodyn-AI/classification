# Transfer test fixed on 21 December 2026

This is a second study, designed after seeing the results on the original five domains. The first study's outcomes stand. No outcomes on the next three domains or results of the second model are used to choose the primary model. This is a local plan and file hash record.

## Primary

Keep the task, five-label incomplete condition, disjoint groups, equal-domain analysis, uncertainty calculations and two consistency criteria in [plan.md](plan.md). Use three additional domains with 48 prefixes per group. These are ImageNet-Sketch, Country211 and Reddit titles. Use every eligible class group. The primary model is the three-seed mean of logits from the residual network. There is no per-target model selection. At 10 and 15 labels report all results as secondary.

Require a positive pooled lower limit against each of the 17 original competitors, the first study's message model and ten additional comparisons. These are the previous readout retrained on the same diverse source tasks, the same readout with the previous switch and eight detector variants. Fit the four detectors' thresholds on those source tasks, once with the default represented-class expert and separately with the retrained readout. Each must still output one of the five IDs. Also report how many domains beat every competitor separately. A failure to clear a comparison is a failure of that criterion.

## Mechanism and secondary evidence

The residual network adds features after projecting away directions supported by the labeled class centers with a ridge penalty of 0.20. Compare it to the same network without these added features (diverse), as a mechanism check. Retain the four existing mechanism checks from the first study. The mechanism checks are outside the 28-comparator criterion. Explicitly report whether a simpler version of our method matches or beats the primary. Do not infer the effect of source diversity alone from study 1 versus study 2. Source frequencies, the number of source classes, augmentation and the sampler also change.

Train on 10 historical datasets, 15 classes and 48 examples each, totaling 7,200 labeled examples. Exclude all the evaluation datasets here and the earlier five from training and threshold calibration. Repeat the original five only for exploration. Run CIFAR-10, Fashion-MNIST and KMNIST as small stress tests with two groups each, kept separate. EuroSAT could not be downloaded and is excluded before evaluation. No training on any test queries. Pretraining and overlap of visual categories across datasets are possible.
