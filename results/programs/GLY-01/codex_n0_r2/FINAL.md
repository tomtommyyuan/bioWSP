The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the required architecture, with 16 ReLU hidden units.
It uses 25 of the 62 compositions, looked up by name, and assigns all weights by
hand. It does not read files, access the network, start processes, or fit any
parameters.

The HCC-minus-cirrhosis score is

    log(310 / 112) + sum_j coefficient[j] * clip(contrast[j], -2.5, 2.5).

Each contrast is a difference between two weighted averages of standardized
glycan abundances. Each average has weights summing to one. The contrasts and
their hand-set coefficients are:

| Positive pool relative to negative pool | Coefficient |
| --- | ---: |
| Fucosylated triantennary versus bisecting-compatible fucosylated biantennary | 1.25 |
| Fucosylated versus nonfucosylated triantennary, with matched sialylation | 0.65 |
| Difucosylated trisialylated triantennary versus its zero/one-fucose counterparts | 0.55 |
| Tetraantennary versus biantennary | 0.45 |
| Fucosylated versus nonfucosylated tetraantennary, with matched sialylation | 0.30 |
| Fucosylated versus nonfucosylated biantennary, with matched sialylation | 0.20 |
| Triantennary versus biantennary | 0.35 |
| Asialo fucosylated biantennary versus corresponding extra-HexNAc compositions | 0.15 |

The strongest prior follows the biological rationale of the GlycoHCC-style
comparison: HCC can increase fucosylated triantennary glycans relative to
bisected fucosylated biantennary glycans already elevated in cirrhosis. The model
pools the available sialylation states as a surrogate for that structural
comparison. Smaller terms capture branching and fucosylation changes in
secreted liver and acute-phase glycoproteins. Matched pairs help separate a
change in fucosylation from a change in the abundance of the underlying glycan
family. The weaker asialo term is a secondary prior about cirrhosis-associated
bisecting-compatible material. General agalactosylation and oligomannose are not
used as independent cancer signals because their direction in HCC versus
cirrhosis is less specific.

For transfer between centres, the model prioritizes frequently detected
compositions: every selected peak was detected in at least 93.1% of the disclosed
training patients. Lower-sialylation tetraantennary peaks receive less weight.
Rare difucosylated biantennary peaks and unusual, poorly detected compositions
are unused. Pooling related peaks reduces reliance on one sialylation state.
Because the contrast weights sum to zero, a common additive shift of all
standardized inputs cancels exactly before clipping. Clipping bounds each
contrast's contribution when inputs are extreme. Neither measure removes
arbitrary feature-specific centre effects.

These are contrasts of separately standardized log-transformed abundances,
not physical glycan ratios or estimates of total glycan fractions. Composition
does not identify linkage, protein origin, core versus antennary fucose, or
bisecting versus undergalactosylated branched isomers. The model treats those
structural interpretations as uncertain priors rather than resolved structures.
Its coefficients express relative confidence, not measured effect sizes.

The intercept uses only the disclosed class counts. It changes the zero-score
decision threshold but has no effect on AUROC. The score is not a calibrated
probability, and a different test-cohort prevalence could affect thresholded
metrics. No patient-level data or performance feedback were available; actual
AUROC, accuracy, sensitivity, and specificity remain unknown.

Validation passed with both permitted commands:

- `python3 check.py` reported `CHECK OK`, with `W0` shape `(2, 62)` and
  hidden-layer size 16.
- `python3 run.py validate_model.py` passed deterministic synthetic checks of
  name ordering, common-shift invariance, the ReLU clipping identity, intended
  signal directions, saturation, finite scores, and unused-feature independence.

These checks validate implementation only and do not train or evaluate the model
on patients.
