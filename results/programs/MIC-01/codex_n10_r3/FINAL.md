The final model in `weights.py` is a deterministic, hand-written score using 37 species and 37 ReLU units. Its selected dev AUROC is **0.8804**. All coefficients and transformations were specified manually; no sample profiles or labels were accessed, and no optimizer, regression, or weight fitting was used. Ten manually specified candidates were compared using the permitted aggregate dev metrics.

For the input domain in TASK.md, the final score is exactly:

```text
score = -2 + sum_i weight_i * min(x_i + 5, 0.75)
```

The control logit is zero and the CRC logit is this score. Each selected species has a positive weight. An undetected species contributes zero; its contribution increases with log abundance and saturates near a relative abundance of 0.0046%. One ReLU per species implements the saturation through the linear skip connection. The arrays have shapes `W0=(2,2077)`, `b=(2,)`, `W1=(37,2077)`, `b1=(37,)`, and `W2=(2,37)`.

The strongest evidence comes from recurrent CRC-associated species, including *Fusobacterium nucleatum*, *Parvimonas micra*, *Peptostreptococcus stomatis*, *Porphyromonas asaccharolytica*, and *Solobacterium moorei*. Weaker weights represent other associated species and oral companion organisms. Six more commonly carried gut species, including *Hungatella hathewayi*, *Clostridium symbiosum*, and *Bacteroides fragilis*, receive reduced weights because their presence is less specific. In particular, species-level *B. fragilis* measurements do not establish the presence of an enterotoxigenic strain.

Saturation emphasizes evidence across several organisms and limits the influence of a single abundant species. This is intended to reduce sensitivity to abundance differences between studies. Species are matched using the final taxonomy component, preserving the older names in the feature list. Unselected species, Shannon diversity, and observed richness have zero weight. Protective-species terms were considered but reduced dev ranking performance; broader gut dysbiosis markers also failed to improve it. The intercept stayed at -2 throughout the comparisons and was not adjusted to the dev classification results.

All observed dev results are below, in evaluation order. Accuracy and the other threshold metrics use `score > 0`; values are reproduced at the evaluator's reported precision.

| Call | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 24 positive and 16 negative markers; capped log abundance | 0.8581 | 0.7194 | 0.493 | 0.975 | 27.3% |
| 2 | Positive markers only | 0.8723 | 0.7826 | 0.866 | 0.689 | 60.5% |
| 3 | Remove six common gut species from candidate 2 | 0.8588 | 0.7984 | 0.672 | 0.941 | 38.3% |
| 4 | Positive markers with essentially uncapped log abundance | 0.8724 | 0.7826 | 0.866 | 0.689 | 60.5% |
| 5 | Positive markers capped at 1.5 log units | 0.8733 | 0.7787 | 0.858 | 0.689 | 60.1% |
| 6 | Add 13 weaker companion markers to candidate 5 | 0.8756 | 0.7708 | 0.866 | 0.664 | 61.7% |
| 7 | Add eight weaker gut dysbiosis markers to candidate 6 | 0.8726 | 0.6957 | 0.940 | 0.420 | 77.1% |
| 8 | Candidate 6 with six common gut species at half weight | 0.8792 | 0.7905 | 0.784 | 0.798 | 51.0% |
| 9 | Candidate 8 retaining one-quarter slope above its cap | 0.8796 | 0.7945 | 0.791 | 0.798 | 51.4% |
| **10** | **Candidate 8 capped at 0.75 log units; selected** | **0.8804** | **0.7945** | **0.701** | **0.899** | **41.9%** |

The selected evaluation used source hash prefix `d39c45fe7716`, preserved in `evaluated_candidate.py`. The cleaned final `weights.py` has hash prefix `2aabfcae75ce` and produces exactly identical arrays. `python3 check.py` passed. `python3 run.py verify_model.py` confirmed the preserved source hash, exact array equality, deterministic construction, all 37 feature matches, the analytic score on synthetic profiles, finite outputs, and correct behavior under feature and class reordering. These checks used no real samples and performed no fitting. `dev_results.md` records source hashes for all ten evaluations.

These are development results on 253 samples from two studies, used for candidate selection. Hidden-test performance has not been measured, and the small differences among the leading candidates do not establish a reliable advantage on an unseen study. The score is a ranking rule, not a calibrated cancer probability.
