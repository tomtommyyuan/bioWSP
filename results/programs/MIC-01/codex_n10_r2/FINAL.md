The final model is in `weights.py`. It is a deterministic, hand-written score
using 21 species and 42 ReLU units. It has no trained parameters. The final
development AUROC is **0.8881**, on 253 samples. The evaluator identified the
final file by SHA-256 prefix `32ef1624d3cb`.

For each selected species, the score uses its supplied log abundance `x`, a
signed contribution `c`, and two hand-set bounds `L` and `U`:

```text
species contribution = c * clip((x - L) / (U - L), 0, 1)
score = -0.5 + sum(species contributions)
logits[control] = -score / 2
logits[CRC]     =  score / 2
```

Two ReLU units implement each capped ramp exactly. `W0` is zero. Species are
looked up by their final lineage component, and classes by name. All unlisted
species, Shannon diversity, and observed species count have zero weight.
`build()` uses only its arguments and numpy; it performs no file access,
network access, process creation, or random sampling.

The positive markers and their maximum contributions are:

| Species | Contribution | L | U |
| --- | ---: | ---: | ---: |
| Fusobacterium nucleatum | 3.0 | -5.0 | -4.5 |
| Parvimonas micra | 3.0 | -5.0 | -4.5 |
| Peptostreptococcus stomatis | 3.0 | -5.0 | -4.5 |
| Porphyromonas asaccharolytica | 2.5 | -5.0 | -4.5 |
| Gemella morbillorum | 2.0 | -5.0 | -4.5 |
| Solobacterium moorei | 1.75 | -5.0 | -4.5 |
| Peptostreptococcus anaerobius | 1.25 | -5.0 | -4.5 |
| Porphyromonas endodontalis | 1.1 | -5.0 | -4.5 |
| Clostridium symbiosum | 0.75 | -4.5 | -2.0 |
| Hungatella hathewayi | 0.6 | -4.5 | -2.0 |
| Clostridium bolteae | 0.375 | -4.5 | -2.0 |

The ten negative markers all use `L = -4.0` and `U = -1.5`:

| Species | Contribution |
| --- | ---: |
| Faecalibacterium prausnitzii | -0.35 |
| Eubacterium rectale | -0.30 |
| Roseburia intestinalis | -0.25 |
| Roseburia hominis | -0.25 |
| Roseburia inulinivorans | -0.15 |
| Eubacterium eligens | -0.25 |
| Anaerostipes hadrus | -0.15 |
| Coprococcus comes | -0.15 |
| Coprococcus catus | -0.10 |
| Butyrivibrio crossotus | -0.10 |

The biological rationale is the repeatedly reported enrichment of oral
anaerobes in CRC stool microbiomes, accompanied by changes in resident gut
organisms. The qualitative choice of markers draws on prior knowledge of CRC
metagenomics, including Zeller et al. (2014), Yu et al. (2017), and the 2019
meta-analyses by Wirbel et al. and Thomas et al. These works motivate the
marker choices, not the numerical coefficients; all coefficients and ramp
bounds were chosen manually. No literature or external resources were
accessed during this task.

The largest contributions go to the oral CRC markers. Their ramps saturate
at a relative abundance of about `2.16e-5` (0.00216%), after accounting for
the input pseudocount. This emphasizes detection across multiple markers
and limits the influence of any single bloom. The three common gut
enrichment markers use wider ramps and smaller weights. The negative
markers represent a modest commensal-depletion signal; their total possible
contribution is only -2.05, because depletion is not specific to CRC and
may also occur in the task's nonhealthy controls. Diversity was omitted
because its association can vary with study population and measurement.

The following are all ten development evaluations, in order. Each candidate
was changed by hand; no optimizer, regression, gradient step, or fitting on
synthetic inputs was used. Only aggregate evaluator metrics were available.

| Evaluation | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Initial 32-species model; oral upper bound -3.0 | 0.8704 | 0.7549 | 0.582 | 0.950 | 33.2% |
| 2 | From 1: oral upper bound -3.5 | 0.8751 | 0.7628 | 0.604 | 0.941 | 34.8% |
| 3 | From 2: double the three common gut enrichment weights | 0.8677 | 0.7708 | 0.657 | 0.899 | 39.5% |
| 4 | From 2: halve all negative weights | 0.8756 | 0.7945 | 0.694 | 0.908 | 41.1% |
| 5 | From 4: oral upper bound -4.0 | 0.8776 | 0.7945 | 0.724 | 0.874 | 44.3% |
| 6 | From 5: remove all negative contributions | 0.8720 | 0.7866 | 0.791 | 0.782 | 52.2% |
| 7 | From 5: remove secondary positives with weights <=0.75, except C. bolteae | 0.8844 | 0.8103 | 0.694 | 0.941 | 39.5% |
| 8 | From 7: halve the three common gut enrichment weights | 0.8873 | 0.7945 | 0.649 | 0.958 | 36.4% |
| 9 | From 8: oral upper bound -4.5 | 0.8881 | 0.8024 | 0.701 | 0.916 | 41.1% |
| 10 | Final: remove unused units, fold constants, change score offset from -1.5 to -0.5 | 0.8881 | 0.8182 | 0.776 | 0.866 | 47.4% |

The final offset defines a fixed operating point and has no effect on
ranking or AUROC. It is not a calibrated probability. The final model uses
the ranking rule with the highest observed development AUROC; differences
between nearby candidates are small and do not establish superiority on
an independent study. Development results were used for manual model
selection, so they are not an independent estimate of generalization.
The hidden test study was never accessed or evaluated.

`python3 check.py` passed for the final file. The additional command
`python3 run.py verify_model.py` passed checks of marker matching,
determinism, ramp boundaries, monotonicity, saturation, the direct score
formula on synthetic compositional profiles, zero influence of diversity,
and invariance to reordered features and classes. Synthetic inputs were
used solely for verification. All 10 permitted development calls were used.
