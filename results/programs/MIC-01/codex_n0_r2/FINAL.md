This is a deterministic, manually specified additive model using 43 species and
59 ReLU units. Every coefficient and abundance threshold is a constant in
`weights.py`; no training, fitting, data access, or performance feedback is used.
`build(features, classes)` matches species by their final lineage component and
returns NumPy arrays in the requested architecture.

The CRC score is

    -0.75 + sum(w_s * clip((x_s - low_s) / (high_s - low_s), 0, 1)).

The control logit is zero. A positive coefficient raises the CRC score as that
species becomes more abundant; a negative coefficient lowers it. The lower and
upper knots operate directly on the supplied log10 abundance coordinates, with
the specified pseudocount already included. All unselected features have zero
weight, including Shannon diversity and observed species count.

The strongest positive contributions come from Fusobacterium nucleatum,
Parvimonas micra, Peptostreptococcus stomatis, Porphyromonas asaccharolytica,
Solobacterium moorei, and Gemella morbillorum. These reflect the repeatedly
reported CRC-associated community of oral anaerobes. Clostridium symbiosum and
Hungatella hathewayi provide additional gut-resident signals. Less established
or less specific associations receive smaller weights. Bacteroides fragilis
receives only a small weight because species abundance does not identify
enterotoxigenic strains. Escherichia coli receives no weight for similar reasons
and its inconsistent species-level association.

Several commensals, including Eubacterium rectale, Eubacterium eligens,
Faecalibacterium prausnitzii, and Roseburia species, provide a smaller negative
contribution. Their combined maximum magnitude is 2.17 score units, below the
maximum contribution of F. nucleatum alone. This limits dependence on general
dysbiosis, diet, and unrelated conditions in the control group. Diversity and
richness are omitted because their association with CRC varies across cohorts.

Rare markers contribute zero when absent and increase gradually with detection
strength. More widespread residents and commensals have higher lower knots, so
trace detections contribute nothing. Contributions saturate to limit the
influence of any one species bloom. Multiple concordant markers can accumulate
evidence. This balance is intended to transfer across studies better than broad
taxonomic or diversity rules.

The biological motivation draws on established CRC microbiome findings,
including the cross-cohort studies by Wirbel et al. and Thomas et al. and the
stage-specific study by Yachida et al. (Nature Medicine, 2019). The numerical
weights and knots are my own qualitative choices, not published effect estimates.

The score is a ranking heuristic, not a disease probability. The -0.75 offset is
an uncalibrated reporting threshold and has no effect on AUROC. Hidden-study
performance cannot be estimated from the supplied feature names. Synthetic
checks establish implementation behavior only.

Validation completed successfully with `python3 check.py` and
`python3 run.py verify_weights.py`. All 43 selected species are present. The
synthetic checks verified deterministic finite arrays, the 59-unit budget,
agreement with the explicit formula on 50 normalized profiles and coordinate
probes, monotonicity, saturation, correct feature/class ordering, and zero
influence from unused features. No weights were changed based on these checks.
