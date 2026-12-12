# Hand-written haploinsufficiency model

`weights.py` defines `build(features, classes)` using only NumPy and fixed,
manually chosen rules. It returns the required arrays with 64 ReLU units.
No weights were trained or fitted, and no real gene-level data were accessed.

The score combines expression across biological compartments, with weights
shared among related tissues so repeated measurements of a compartment do not
automatically multiply its influence. Positive expression weights sum to 2.0:
brain regions receive 0.60 collectively, fibroblasts 0.18, peripheral nerve
0.14, pituitary 0.10, and the remaining tissues collectively 0.98. Above +1
standardized unit, each tissue retains only 15% of its original positive slope.
This favors expression across several tissues over a single extreme value.

A bounded bonus supports brain-enriched genes. Small bounded penalties apply
to testis-, liver-, pancreas-, and immune-enriched profiles relative to a
weighted somatic reference. Each contrast activates above 0.5 standardized
units and stops growing at 2.0. The maximum brain bonus is 0.525; the maximum
individual penalties are 0.45, 0.30, 0.225, and 0.18, respectively. These
contrasts compare standardized expression, not raw TPM ratios.

The rationale is that many haploinsufficient genes participate in broadly
required regulatory or cellular functions, while many cause neurological and
developmental disease. Broad expression and nervous-system expression may
therefore provide useful, imperfect ranking signals. Restricted reproductive,
metabolic, or immune expression is only a weak counter-signal: these tissues
also contain genuine haploinsufficient genes, so the penalties are modest.
Expression alone cannot establish a gene's function, redundancy, or dosage
sensitivity. No genes are classified as recessive or assigned to families.

The offset is `log(278/21)`, using the class counts disclosed in TASK.md. It
favors the prevalent positive class at the zero threshold and has no effect
on AUROC. Scores are not calibrated probabilities.

Adult tissues can miss embryonic expression, and ubiquitous expression does
not guarantee haploinsufficiency. The hidden test contains unseen paralog
families and few negatives; actual performance remains unknown. No empirical
AUROC or other real-data metric can be reported in this setting.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The latter checks determinism, shapes,
finite outputs, and invariance to
feature/class reordering, and prints illustrative synthetic scores. Synthetic
profiles are only implementation checks and were not used to fit weights.
