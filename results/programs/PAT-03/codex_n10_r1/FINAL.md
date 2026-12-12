# Hand-written nucleus-type classifier

The final model is `weights.py`, development version 10 (SHA256 prefix
`5cbce1bfa22e`). It achieved **0.7140 macro F1** and **0.8847 accuracy** on
the 7,233-nucleus development set, the highest macro F1 of the ten evaluations.
Reported recalls were epithelial **0.87**, lymphocyte **0.91**, neutrophil
**0.57**, and macrophage **0.75**.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
linear-plus-ReLU model: `W0` (4, 16), `b` (4,), `W1` (39, 16), `b1` (39,), and
`W2` (4, 39). Feature and class positions are resolved by name. The function
does not read files, access the network, or launch processes.

The hidden units implement fixed clipped evidence scores and penalties. Input
scales and thresholds are hand-chosen using the supplied feature descriptions,
unlabelled percentiles, and H&E morphology. The logits are comparison scores,
not calibrated probabilities.

- **Epithelial:** a zero reference score. Medium or large nuclei without strong
  evidence for an immune-cell phenotype receive this label.
- **Lymphocyte:** favors small area and major axis, a compact convex outline,
  dense haematoxylin staining, and a substantial dark fraction. Surrounding
  haematoxylin staining reduces the evidence slightly.
- **Neutrophil:** favors sparse, strongly contrasting dark chromatin inside a
  moderately sized outline. Multiple substantial dark blobs and indentations
  provide supporting evidence. Penalties discourage very large or markedly
  elongated masks. Two additional rules require appreciably dark chromatin
  and relatively pale intervening regions. Using a representative 35% dark
  fraction, these estimate compartment ODs as `mean + 0.65 * contrast` and
  `mean - 0.35 * contrast`; they are approximations. A bounded contrast-versus-
  gradient cue favors coarse lobes over fine spatial texture, using a fixed
  one-micrometre comparison scale.
- **Macrophage:** favors large area and minor axis, pale staining, a lightly
  haematoxylin-stained surrounding ring, and a sparse dark fraction. An
  indented outline helps slightly; marked elongation and numerous dark blobs
  reduce the score.

Most rare-class cues are bounded so one extreme measurement cannot supply
unlimited positive evidence. Internal chromatin receives more emphasis than
outer lobulation because an annotation may enclose pale spaces between lobes.

Every coefficient and breakpoint was written manually. Aggregate development
scores informed manual revisions and final model selection. No individual
data examples or instance labels were accessed, and no optimizer, regression,
gradient updates, or fitting to synthetic examples was used.

## All development evaluations

Recalls are recorded at the precision printed by the evaluator.

| Version | Macro F1 | Accuracy | Epithelial recall | Lymphocyte recall | Neutrophil recall | Macrophage recall |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.5904 | 0.8588 | 0.78 | 0.96 | 0.01 | 0.87 |
| 2 | 0.6082 | 0.8183 | 0.77 | 0.89 | 0.02 | 0.80 |
| 3 | 0.6210 | 0.8154 | 0.74 | 0.91 | 0.33 | 0.61 |
| 4 | 0.6406 | 0.8429 | 0.79 | 0.91 | 0.49 | 0.58 |
| 5 | 0.6410 | 0.8434 | 0.79 | 0.91 | 0.49 | 0.68 |
| 6 | 0.6729 | 0.8738 | 0.85 | 0.91 | 0.41 | 0.74 |
| 7 | 0.6622 | 0.8536 | 0.84 | 0.88 | 0.41 | 0.74 |
| 8 | 0.6696 | 0.8641 | 0.83 | 0.91 | 0.55 | 0.72 |
| 9 | 0.6916 | 0.8753 | 0.85 | 0.91 | 0.53 | 0.77 |
| **10 (final)** | **0.7140** | **0.8847** | **0.87** | **0.91** | **0.57** | **0.75** |

Versions 1–2 emphasized contour lobulation and disconnected dark blobs.
Versions 3–5 emphasized sparse, contrasting internal chromatin and adjusted
size and macrophage evidence. Version 6 introduced the dark-compartment
requirement. Version 7 changed lymphocyte staining cues and performed worse;
those changes were reverted. Version 8 added the pale-compartment requirement
and relaxed the neutrophil offset. Version 9 reduced neutrophil size bonuses.
Version 10 added the coarse-chromatin cue.

## Validation and limits

- `python3 check.py`: passed on the final weights, including shape, value, and
  random synthetic-input checks; confirmed 39 hidden units.
- `python3 run.py validate_model.py`: passed deterministic-build, input
  preservation, feature/class-order invariance, and four hand-constructed
  phenotype checks. These examples are illustrative, not real data.
- All ten permitted development evaluations were used. No hidden-test
  evaluation was performed.

The reported performance is development performance after model selection,
not an independent test estimate. Only 11 patients and 96 neutrophils are in
the development set, and nuclei within a patient are dependent. Staining,
organ, patient, and annotation differences may change hidden-test performance.
