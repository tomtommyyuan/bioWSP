# Hand-written exercise metabolite model

`weights.py` implements `build(features, classes)` using fixed NumPy arrays.
There is no training, fitting, randomness, file access, network access, or process
creation inside `build()`.

The after-exercise minus before-exercise score is

```
sum(weight[j] * clip(x[j], -cap[j], cap[j]))
```

Nineteen metabolites contribute; the other 146 have zero weight. Two ReLU units
per selected metabolite implement clipping exactly, using the linear skip
connection and 38 hidden units. The two class logits are minus and plus half the
score. Features and classes are located by name.

## Physiological rationale

| Evidence | Metabolites and signed weights |
|---|---|
| Intense glycolysis | Lactoyl-phenylalanine +2.70; lactate +2.40; pyruvate +0.75 |
| ATP degradation | Hypoxanthine +1.60; inosine +0.45; xanthine +0.40 |
| Circulating TCA intermediates | Succinate +1.50; malate +0.60; fumarate +0.50; alpha-ketoglutarate +0.30; cis-aconitate +0.20; citrate +0.10 |
| Acyl-group buffering | Acetylcarnitine (CAR_2:0) +0.75; propionylcarnitine (CAR_3:0) +0.15 |
| Supporting responses | Alanine +0.30; 2-hydroxybutyrate +0.25; uridine +0.15 |
| Weak expected decreases | Glutamate -0.15; free carnitine -0.10 |

Exhaustive cycling should increase lactate production and lactoyl-phenylalanine,
which is produced from lactate and phenylalanine. Purine degradation and release
of TCA intermediates provide additional evidence from different processes.
Acetylcarnitine reflects buffering of increased acetyl-CoA supply. Smaller weights
cover plausible transamination, redox, nucleotide, and carnitine changes whose
size or timing is less certain one minute after exhaustion.

The coefficients are subjective physiological priorities, not measured effect
sizes. Related secondary markers receive smaller weights to limit repeated
counting of the same response. Weak negative weights acknowledge possible
glutamate uptake and carnitine acylation without relying heavily on their
behavior in whole blood.

Inputs are already standardized log concentrations. Caps are 1.75 standardized
units for lactate, 1.80 for lactoyl-phenylalanine, and 2.00 for the other selected
metabolites. These hand-chosen caps limit the influence of extreme concentrations
and allow agreement across pathways to determine the ranking. Values imputed
near zero contribute little; the model does not attempt to identify missingness.

Uncertain acute responses, rarely quantified compounds, and likely strong
dietary or demographic influences are omitted. Plasma-based physiological
expectations may transfer imperfectly to dried capillary whole blood, so the
score emphasizes a few well-established exercise responses.

The bias is zero because the inputs are centered over a balanced mixture of
before and after samples. This is a default decision threshold, not an estimated
optimum or a probability calibration; a constant bias would not change AUROC.

## Validation

- `python3 check.py` passed: W0 shape `(2, 165)`, valid arrays, and 38 hidden units.
- `python3 run.py validate_model.py` passed checks for neutral input, coherent
  pathway directions, supporting evidence with neutral lactate, bounded outlier
  influence, ignored nuisance features, feature/class reordering, and determinism.

All checks used synthetic inputs. No sample-level data were accessed and no
weights were adjusted using test results. AUROC, accuracy, sensitivity, and
specificity on real samples remain unknown.
