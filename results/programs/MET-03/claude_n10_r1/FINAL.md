# Final model: telling post-exhaustion from resting dried capillary blood

## What the model does
It is a linear model (`W0`, `b` only, no hidden layer). The score `logit[1] - logit[0]` is a weighted sum of five
standardized metabolites. All five sit on the lactate / NADH axis of anaerobic glycolysis:

| feature | weight on x | reason |
|---|---|---|
| Lactic_acid | 3.45 | blood lactate goes from about 1 mM at rest to about 10-15 mM at exhaustion (about +3.5 doublings, i.e. about 1.5 units of x) |
| Pyruvic_acid | 0.53 | higher glycolytic flux; about 2x |
| Lactoyl_Phenylalanine | 0.42 | made from lactate and Phe by CNDP2; rises quickly after intense exercise |
| 2-Hydroxybutyric_acid | 0.31 | 2-ketobutyrate is reduced by LDH when NADH/NAD+ is high |
| Hydroxyglutaric_acid | 0.17 | L-2-hydroxyglutarate is made by LDH/MDH under acidosis / high NADH |

Each weight comes from a prior (expected log2 fold change, confidence) and a rule. The expected class shift in
x-units is `dx = log2FC / s_j`. The weight is `confidence * dx / (1 - dx^2/4)`, a Fisher-discriminant-style
shift-over-within-class-variance. Because of this, lactate, the one metabolite that separates the classes almost
completely, gets most of the weight. The bias is 0. No weight was fitted to data.

## Why I expect it to work
Lactate accumulation at and just after exhaustion is the most robust and largest acute change in blood, and it
holds for every participant, trained or not. The other four features are made by the same process: high
glycolytic flux and a high NADH/NAD+ ratio. That makes them physiologically coupled to the label rather than
separate guesses.

## What was tried on dev (36 samples, 8 of 10 evaluations used)
| model | dev AUROC |
|---|---|
| broad prior: lactate axis, TCA acids, alanine, purines, carnitines, catecholamines, cortisol, glucose, glycolytic phosphates, ketones (26 features) | 0.787 |
| lactate only | 0.858 |
| lactate, pyruvate, alanine, succinate, malate, fumarate | 0.778 |
| lactate, purines, acetyl/free carnitine, 2-HB, Lac-Phe, noradrenaline | 0.796 |
| broad prior with lactate made dominant (Fisher weights, secondary features x0.35) | 0.796 |
| lactate and pyruvate | 0.883 |
| **final: lactate, pyruvate, 2-HB, 2-HG, Lac-Phe** | **0.892** (accuracy 0.75, sensitivity 1.00, specificity 0.50, 75% predicted after) |

In fingertip whole blood one minute after exhaustion, the features I expected to rise from venous plasma studies
(TCA acids, alanine, purine breakdown products, acetylcarnitine, catecholamines) consistently made the ranking
worse. They were dropped, and only the lactate / NADH axis was kept.

Caveats:
- The dev set is small: the AUROC standard error is about 0.06. The differences among the lactate-axis variants
  (0.858 to 0.892) are within noise. The choice of the final set rests mainly on its biological coherence.
- Choosing which groups of features to keep, using the dev scores above, is a mild form of selection on dev.
- On dev, every after-exercise sample scored above 0, but half of the resting samples did too. The 0 threshold is
  therefore set too low, and the reported accuracy and specificity are poor even though the ranking (AUROC) is
  good. I left the bias at 0 instead of tuning it on dev.
- Lactate is missing in 13% of samples and is then imputed at the training median, so those samples sit in the
  middle of the ranking.

`show_weights.py` (run with `python3 run.py show_weights.py`) prints the non-zero weights. `weights_v1.py` is an
unused scratch file.
