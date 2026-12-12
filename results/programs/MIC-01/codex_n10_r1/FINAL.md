The final model is in `weights.py`. It is a deterministic, manually specified score using 22 species and 22 ReLU units. All parameters are explicit constants or arithmetic derived from those constants and the supplied feature/class names. It uses numpy and performs no file reads, network access, process creation, or fitting inside `build()`.

For each selected species, the contribution is

```text
u_i = min((x_i + 5) / (cap_i + 5), 1)
score = -1 + sum(weight_i * u_i)
```

Valid species inputs have x >= -5, so each u_i is between zero and one. Nondetection contributes exactly zero mathematically. The control logit is zero and the CRC logit is the score. The linear term plus one subtractive ReLU per marker implements this capped response exactly. Both class order and feature order are resolved by name.

The largest contributions are assigned to Fusobacterium nucleatum (3.0), Parvimonas micra (2.8), Peptostreptococcus stomatis (2.8), Porphyromonas asaccharolytica (2.0), Solobacterium moorei (1.8), and Gemella morbillorum (1.8). Peptostreptococcus anaerobius, Hungatella hathewayi, and Clostridium symbiosum each receive 1.3; the remaining related markers receive smaller weights. These values express manually chosen confidence, not estimated biological effect sizes. Every marker, weight, and saturation point is listed in `MARKERS`.

Most oral markers saturate at x = -4, corresponding to a relative-abundance fraction of 0.00009, or 0.009%. The remaining markers saturate at x = -2, about 1%. This emphasizes low-abundance detection and evidence across several species, while bounding the influence of a single abundant species. The fixed -1 decision offset does not affect AUROC.

The biological rationale is the replicated enrichment of oral anaerobes and several gut-resident species in CRC stool microbiomes, as described in cross-cohort CRC microbiome studies such as Zeller et al. (2014), Wirbel et al. (2019), and Thomas et al. (2019). The weights are knowledge-based heuristics; no literature search or external files were used. Species-level abundance cannot establish the presence of specific toxin-producing strains, so Bacteroides fragilis and Escherichia coli were among the less-specific markers removed from the final model. Small negative weights for fermentative commensals did not improve development ranking. Shannon diversity, observed species count, and every unlisted species have zero weight.

All ten permitted development evaluations were used. Each candidate was written manually; aggregate development metrics guided model selection. There was no access to samples or feature-level data, and no optimizer, regression, gradient steps, or synthetic-data fitting.

| Evaluation | Hand-written variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted CRC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 40 markers: CRC enrichment plus commensal counterweights | 0.8654 | 0.7628 | 0.612 | 0.933 | 35.6% |
| 2 | 27 CRC-enriched markers; remove commensal counterweights | 0.8690 | 0.7589 | 0.873 | 0.630 | 63.6% |
| 3 | Nine strongest core markers | 0.8688 | 0.7905 | 0.776 | 0.807 | 50.2% |
| 4 | Nine core markers; oral saturation at x = -3.5 | 0.8745 | 0.7905 | 0.806 | 0.773 | 53.4% |
| 5 | 27 enriched markers; oral saturation at x = -3.5 | 0.8749 | 0.7549 | 0.881 | 0.613 | 64.8% |
| 6 | Variant 5; increase H. hathewayi and C. symbiosum weights | 0.8720 | 0.7391 | 0.881 | 0.580 | 66.4% |
| 7 | Variant 5; add five less-specific gut species | 0.8650 | 0.6047 | 0.985 | 0.176 | 90.9% |
| 8 | Variant 5; remove five less-specific species (22 markers) | 0.8780 | 0.7905 | 0.821 | 0.756 | 54.9% |
| 9 | Variant 8; oral saturation at x = -4.0 | 0.8790 | 0.7905 | 0.828 | 0.748 | 55.7% |
| 10 | Final cleaned implementation of variant 9 | 0.8790 | 0.7905 | 0.828 | 0.748 | 55.7% |

Evaluation 7 added Flavonifractor plautii, Eggerthella lenta, Clostridium bolteae, Alistipes finegoldii, and Bacteroides massiliensis. Evaluation 8 removed Anaerotruncus colihominis, Clostridium hylemonae, Bacteroides fragilis, Bacteroides caccae, and Escherichia coli from variant 5. Evaluation 10 confirmed the final cleaned implementation without changing its numerical model.

Final development result: **AUROC 0.8790**, accuracy **0.7905**, sensitivity **0.828**, specificity **0.748**, and **55.7%** predicted positive, on 253 samples (119 control, 134 CRC). The evaluator reported the final `weights.py` SHA-256 prefix as `9e2ec225f024`.

Validation completed successfully:

- `python3 check.py`: valid arrays and finite outputs; W0 shape (2, 2077), 22 nonzero entries, and hidden-layer size 22.
- `python3 run.py verify_model.py`: agreement with the direct score formula on eight manually constructed, normalized synthetic profiles; invariance to feature/class reordering; deterministic arrays; and monotone, capped responses for all 22 markers.

Hidden-test performance is unknown. Selection among variants on the same two development studies can make the reported development AUROC optimistic; the small differences between the strongest variants do not establish a reliable difference in generalization. The score is not a calibrated probability.
