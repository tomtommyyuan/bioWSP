# Manually specified CRC microbiome classifier

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays. It uses 48 named species and 64 ReLU units. Every weight and threshold is
written explicitly. No real samples or labels were accessed, and no fitting,
optimization, or external lookup was performed. Species are matched by their final
`s__` lineage component, so older
MetaPhlAn genus placements do not affect lookup. Class names determine output order.

The CRC-minus-control score is

```
-0.50 + sum(weight * clip((x_species - lower) / (upper - lower), 0, 1))
```

The strongest positive contributions come from *Fusobacterium nucleatum*,
*Parvimonas micra*, *Peptostreptococcus stomatis*, *Porphyromonas asaccharolytica*,
*Solobacterium moorei*, *Peptostreptococcus anaerobius*, and *Gemella morbillorum*.
Their recurrent CRC associations motivate using them as the main ranking signals.
Other oral species receive smaller weights. *Hungatella hathewayi* and
*Clostridium symbiosum* provide complementary gut-resident signals. Weaker or more
context-dependent associations receive modest contributions.

For most positive markers, the response begins at the absence floor of -5 and
saturates at -2.5, approximately 0.315% relative abundance. Trace detections have
small effects, while a very abundant single organism cannot dominate the score.
Common gut-resident markers have higher starting thresholds. Twelve commensals,
including *Eubacterium eligens*, *Eubacterium rectale*, *Roseburia intestinalis*,
and *Faecalibacterium prausnitzii*, contribute modest negative evidence when
abundant. These associations support ranking; the signs do not establish causation.

Shannon diversity, richness, and all unlisted species have zero weight. Broad
diversity changes are not CRC-specific, particularly with other conditions in the
control group. Total *E. coli* and *B. fragilis* abundance is also left unweighted
because species-level inputs do not distinguish their relevant strain properties.

Each clipped ramp is represented exactly by two ReLU hinges. When its lower
threshold is -5, the first hinge is replaced by a linear term and a bias because
valid species inputs are at least -5. This gives the required architecture with
64 hidden units. Symmetric logits preserve the specified CRC-minus-control score.

The constants are subjective biological priors, not measured effect sizes or
calibrated probabilities. The -0.50 intercept is a heuristic classification
threshold and has no effect on AUROC. Combining several recurrent species signals
with bounded contributions is intended to improve transfer across studies, but
actual AUROC, accuracy, sensitivity, and specificity remain unknown without real
evaluation data. Synthetic checks can establish implementation correctness only.

Validation passed:

- `python3 check.py`: required interface, shapes, finite values, and synthetic
  execution passed in the sandbox.
- `python3 run.py validate_model.py`: determinism, all 48 species matches, exact
  ramp behavior, signal directions, saturation, normalized synthetic profiles,
  and invariance to feature/class ordering passed.

The validated arrays have shapes `W0 (2, 2077)`, `b (2,)`, `W1 (64, 2077)`,
`b1 (64,)`, and `W2 (2, 64)`. No validation result was used to fit or select weights.
