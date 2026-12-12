# Hand-written bone-marrow classifier

`weights.py` defines `build(features, classes)` and returns the five requested
NumPy arrays. The model has 23 outputs and 42 ReLU hidden units. Every parameter
comes from explicit marker thresholds and immunophenotype rules. There is no
training, fitting, data loading, randomness, network access, or process execution
in `build()`. Marker and class positions are resolved by name.

## Model

The hidden layer implements 21 bounded marker signals:

```
gate(x; lower, upper) = [relu(x - lower) - relu(x - upper)] / (upper - lower)
```

A gate rises linearly from zero to one across its threshold band and stays
constant outside it. All thresholds use the supplied `asinh(signal / 5)` scale.
For each population, a required positive marker contributes a penalty
`-weight * (1 - gate)`, and a required negative marker contributes
`-weight * gate`. The class with the least total disagreement wins.
Unconstrained markers contribute nothing. The direct linear matrix `W0` is zero;
the hidden layer and output bias implement all scores exactly.

Major lineage markers receive stronger penalties than secondary maturation
features. Bounded signals prevent exceptionally bright staining from overwhelming
other evidence and treat sufficiently negative measurements as absent expression.
There are no frequency-based class priors, so rare populations can compete on
their marker patterns despite their small sample counts.

## Biological rules

| Populations | Main distinctions |
| --- | --- |
| HSC, MPP | CD34 positive, CD38 low, CD45RA low; CD90 separates HSC from MPP. |
| CMP, GMP, MEP | CD34 and CD38 positive; CD45RA identifies GMP, while CD123 helps separate CMP from MEP. |
| Pre-B I, Pre-B II | CD19 positive, CD20 low, CD38 high; CD34 distinguishes the earlier stage. |
| Immature and mature B cells | CD19/CD20 positive; successive CD38 bands distinguish immature, mature intermediate-CD38, and mature low-CD38 cells. |
| Plasma cells | Very high CD38, low CD20 and CD45RA; CD19 may be present or absent. |
| CD4 and CD8 T cells | CD3 plus the corresponding coreceptor; CD45RA separates the naive and mature gates. |
| NK | Strong CD45/CD45RA without CD3, CD19, or a myeloid phenotype; CD8 and CD11b may vary. |
| Plasmacytoid DC | High CD123 with CD4/CD45RA and low CD11b. |
| Myelocyte and monocytes | CD33 identifies the myeloid family; CD4 and stronger CD45 favor monocytes. CD11b bands separate the three monocyte gates. |
| Erythroblast, megakaryocyte | Low lineage-marker expression; minimal CD45 favors erythroblasts, while weak retained CD45/CD38 favors megakaryocytes. |

Representative equal-penalty boundaries are CD90 at 0.9 for HSC/MPP,
CD45RA at 2.1 for naive/mature T cells, CD38 at 1.9 and 3.3 for the
CD20-positive B-cell stages, and CD11b at 1.2 and 3.4 for monocyte stages.
Other lineage evidence also affects the final winning class.

These rules should recover recognizable immunophenotypes because the labels
represent manually gated marker patterns. The absolute thresholds are biological
heuristics, not estimates from this donor. Antibody-specific intensity scales,
overlapping developmental stages, and unknown manual boundaries limit expected
agreement. Erythroblast versus megakaryocyte is especially uncertain without
dedicated erythroid or megakaryocytic markers; NK identification also lacks
CD56/CD16. The output scores are compatibility scores, not calibrated
probabilities.

## Validation

- `python3 check.py` passed shape, value, and synthetic-execution checks.
- `python3 run.py verify_model.py` passed checks on 23 fixed illustrative
  phenotypes, five ordered marker sweeps, feature/class reordering, deterministic
  construction, and saturation outside the anticipated input range.
- No weights were adjusted using these checks. No optimizer or fitting procedure
  was used, including on synthetic inputs.

No real cells were accessed. Hidden-test macro-F1, accuracy, and per-class
performance remain unknown; the synthetic checks only validate implementation
and consistency with the intended rules.
