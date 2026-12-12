The final model is in `weights.py`. `build(features, classes)` returns deterministic
NumPy arrays for the specified architecture, using 54 hidden ReLU units. Every
coefficient and breakpoint is hand specified. It reads no files, starts no
processes, and uses neither data nor randomness.

The score combines bounded, piecewise-linear effects of BMI and waist
circumference with approximately logarithmic effects of triglycerides, GGT,
ALT, and AST. BMI and waist carry the strongest signal because excess and
central adiposity are major determinants of hepatic fat. The laboratory
structure is motivated by established fatty-liver indices, but its coefficients
are hand-chosen heuristics, not a reproduction or fitted update of an index.
The positive ALT and negative AST effects also represent an approximate ALT/AST
ratio effect. These terms can distinguish metabolic liver-enzyme patterns from
isolated AST elevations.

Smaller effects account for age, sex, diabetes history, HbA1c, serum glucose,
uric acid, and height relative to waist size. Age includes an adolescent segment
and flattens in later adulthood. Glycemic effects saturate to limit double
counting diabetes. Most other measurements receive zero weight. The optional
fasting glucose and its missingness indicator are unused; they add uncertain
information beyond HbA1c and the routinely measured glucose. Used optional
measurements have neutral contributions at their documented missing-value fills.

Fixed interpolation knots approximate diminishing returns without logarithms
at inference. Effects are constant beyond the outer knots, limiting leverage
from outliers. The class logits are symmetric, so their difference is the
intended score. The intercept is a heuristic reference-point choice; it does
not affect AUROC and is not calibrated to disease probabilities or prevalence.

Validation: `python3 check.py` passed the sandbox, array-shape, and synthetic
execution checks. `verify_model.py` checks deterministic construction, feature
and class reordering, expected risk directions, missing-value neutrality,
outlier saturation, and the ordering of constructed clinical profiles. Run it
with `python3 run.py verify_model.py`. These are mechanical and plausibility
checks, not estimates of accuracy. No participant records or labels were used,
and no fitting or optimization was performed.

The model should rank participants usefully because it combines complementary
adiposity, metabolic, and liver-enzyme signals. Its hidden-test AUROC and
threshold metrics remain unknown. In particular, pediatric effects and the
relationship between these predictors and the specific CAP cutoff are heuristic;
the score is not a validated diagnostic probability.
