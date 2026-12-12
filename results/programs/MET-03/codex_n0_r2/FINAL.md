The final model is in `weights.py`, which exposes `build(features, classes)`.
It returns deterministic NumPy arrays for the specified two-logit network,
using 17 metabolites and 32 ReLU units. Every coefficient is hand-set; all
other metabolites have zero weight. There is no training, fitting, file access,
network access, or process creation inside `build()`.

The score combines standardized log concentrations with these positive weights:

| Signal | Weight |
|---|---:|
| Lactate | 3.20 |
| Lactoyl-phenylalanine | 2.15 |
| Hypoxanthine | 1.50 |
| Succinate | 1.15 |
| Acetylcarnitine / free carnitine contrast | 0.85 |
| Pyruvate | 0.65 |
| Fumarate | 0.55 |
| Malate | 0.45 |
| Xanthine | 0.40 |
| Inosine | 0.35 |
| Alpha-ketoglutarate | 0.30 |
| Uridine, alanine | 0.20 each |
| Cis-aconitate, 2-hydroxybutyrate | 0.15 each |
| Citrate | 0.10 |

Exhaustive cycling strongly stimulates glycolysis, raising lactate and often
pyruvate and lactoyl-phenylalanine. ATP breakdown supplies hypoxanthine and
related purine metabolites. Muscle succinate release and other circulating
TCA-cycle intermediates provide supporting evidence. Increased acetyl-group
buffering can raise acetylcarnitine relative to free carnitine. The contrast is
`x[CAR_2:0] - (0.37 / 0.66) * x[Carnitine]`, using the supplied log-scale standard
deviations to express a centered log concentration ratio. Supporting markers
receive smaller weights because their immediate responses are less certain or
overlap with stronger signals.

Each signal passes through a continuous piecewise-linear function: unit slope
between its hand-chosen lower and upper bends, and slope 0.10 outside them.
This reduces outlier influence while retaining monotonic ranking information.
Two ReLU units implement each function exactly. The bends are given explicitly
in `weights.py`; they are conservative choices on the standardized input scale,
not fitted thresholds. A zero input contributes zero, so values imputed near
zero contribute little. Multiple pathways provide evidence when a main marker
is unavailable.

The score is split symmetrically between the class logits, with zero intercept.
The supplied centering and balanced classes motivate this reference point, but
it is not a calibrated clinical threshold or probability. Uncertain acute
signals, poorly quantified markers, and diet-, sex-, or exposure-related
metabolites are omitted.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The latter
checked the exact piecewise-linear calculation, determinism, name alignment,
marker directions, and constructed profiles without fitting any parameters.
No real samples or labels are available, so AUROC, accuracy, sensitivity, and
specificity cannot be estimated here.
