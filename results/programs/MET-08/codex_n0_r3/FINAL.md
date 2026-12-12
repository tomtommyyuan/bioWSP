The final model is in `weights.py`. It uses a fixed additive score over the
standardized log abundances:

`score = -0.2231435513142097 + sum(weight[j] * clip(x[j], -2.5, 2.5))`.

All coefficients were chosen by hand. The 38-unit ReLU layer implements
clipping; there are no fitted parameters or learned interactions. Feature and
class positions are resolved by name. The intercept is the supplied training
class log odds, `log(136/170)`; it does not affect AUROC and does not establish
probability calibration.

The strongest positive priors are pyruvate, lactate, hypoxanthine, xanthine, and
kynurenine. They reflect hypotheses of increased glycolytic activity, purine
turnover, and immune-associated tryptophan catabolism. Alanine and
2-ketobutyrate receive smaller positive weights. The five acylcarnitines share
a modest negative contribution, reflecting a hypothesis of increased fatty-acid
utilization and altered circulating carnitine metabolism. Their individual
weights are limited because metabolites in one pathway can be correlated.

Smaller weights encode tentative decreases in sulfated steroids, serotonin,
homoarginine, and DHA, and increases in dihydrothymine and
1-methylnicotinamide. Eight compounds receive zero weight where their identity,
exposure dependence, or biological direction offers insufficient guidance:
arabinosylhypoxanthine, 3-chlorotyrosine, cyclohexaneacetic acid, choline sulfate,
TMAO, ecgonine, ethyl 3-oxohexanoate, and eleostearic acid. In particular, benign
inflammation can also affect 3-chlorotyrosine, and TMAO is strongly influenced by
diet, microbial metabolism, and renal clearance.

Clipping limits the influence of extreme measurements in the later hospital
and analytical batch while preserving a linear response through most of the
specified training ranges. Median-imputed values near zero contribute little.
The pooled healthy-serum reference is not treated as a class-specific mean.

The rationale is that several partially independent metabolic changes may
jointly rank malignant nodules above benign nodules. These serum directions
are uncertain, especially in stage I disease; tumor metabolism need not produce
the same direction in blood, and benign nodules can share inflammatory changes.
No class-specific effects, clinical performance, or calibration have been
measured. Validation uses only the supplied structural checker and constructed
inputs, with no training, fitting, or patient-data access.

Both `python3 check.py` and `python3 run.py validate_model.py` passed. The
constructed-input checks cover determinism, independent output arrays, the
baseline score, saturation, directional priors, ignored features, and invariance
to feature and class reordering. Hidden-test AUROC remains unknown.
