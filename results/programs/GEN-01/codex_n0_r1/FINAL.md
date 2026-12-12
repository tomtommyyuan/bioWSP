# Hand-written haploinsufficiency model

`weights.py` implements `build(features, classes)` with NumPy arrays for the
specified residual ReLU model. It has 54 inputs, two output logits, and 56 hidden
units. Every coefficient is a fixed, manually chosen constant or follows directly
from the supplied feature names, expression-summary table, or class counts.
There is no training, optimization, example lookup, or data-dependent selection.
The build is deterministic and performs no file reads, networking, or process
creation.

## What the score measures

The main signal is broad expression across 21 anatomical groups. Within each
tissue, the magnitude of its supplied first-percentile standardized value defines
an approximate low-expression reference. Activity is rescaled to zero at that
reference and one at standardized input zero. These are coarse expression
summaries, not TPM estimates or cross-tissue expression ratios.

Related tissues are averaged before scoring. Thus the 13 CNS features form one
group, as do the three arteries and the two skin measurements. Each group's
activity is clipped to [0, 1.25] with two ReLU units. The positive coefficients
sum to 3.20, with the largest contributions from brain (0.70), peripheral nerve
(0.24), fibroblasts (0.20), and pituitary (0.20). Other organ groups contribute
smaller amounts. Saturation emphasizes expression across organs and limits the
benefit of unusually high abundance in a single organ.

A bounded brain-versus-other-organs bonus allows restricted neural expression
to contribute even when broad expression is low. A smaller fibroblast bonus
supports expression patterns compatible with connective-tissue functions.
Modest, bounded penalties apply when testis, liver, blood/immune, skin, or
mucosal/secretory expression is disproportionately prominent. These contrasts
use rescaled standardized expression, so they are only heuristic indicators of
specialization. None identifies a gene as dosage tolerant by itself.

A small linear component retains some ranking resolution above the saturation
points. The score at an all-zero standardized input is log(278/21), using the
provided training class counts. This offset reflects the strong positive-class
prior and has no effect on AUROC. The resulting logits are not calibrated
clinical probabilities.

## Biological rationale and limits

Dosage-sensitive genes often encode regulators, components of molecular
complexes, and proteins with neuronal or other essential functions. Broad
expression and neural expression can therefore supply useful indirect evidence.
Some specialized metabolic, immune, or reproductive functions tolerate losing
one copy, motivating smaller counterweights for isolated expression in those
settings. These are biological hypotheses, not measured associations in this
dataset; the specialization penalties are deliberately weaker than the main
positive evidence.

Adult expression cannot reveal embryonic expression, population constraint,
protein function, compensation by paralogs, or the actual response to losing one
copy. Developmental haploinsufficient genes can be nearly silent in this atlas,
and dosage-tolerant genes can be broadly expressed. The model cannot resolve all
such cases. No recessive, uncurated, or excluded genes were treated as negative
examples. No real genes or labels were accessed, and hidden-test performance is
unknown.

## Validation

- `python3 check.py` passed: W0 has shape (2, 54), and the hidden layer has 56
  units. The checker accepted the shapes, finite values, and sandboxed build.
- `python3 run.py verify_model.py` passed deterministic-build, feature/class
  reordering, and synthetic behavior checks. No weights were fitted or revised
  using synthetic scores.

Illustrative scores from the constructed standardized profiles:

| Profile | Score |
|---|---:|
| All tissues at -1.5 | -0.7024 |
| All tissues at -0.5 | +1.4457 |
| All tissues at 0 | +2.5831 |
| All tissues at +1.5 | +3.5636 |
| Brain at +1.5, other tissues at -1.5 | +1.0426 |
| Liver at +1.5, other tissues at -1.5 | -1.0050 |
| Testis at +1.5, other tissues at -1.5 | -0.9971 |
| Whole blood at +1.5, other tissues at -1.5 | -0.8575 |

These checks establish the intended numerical behavior, not predictive accuracy,
AUROC, or generalization to unseen paralog families.
