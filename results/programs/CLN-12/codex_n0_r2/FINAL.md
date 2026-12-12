The final model is in `weights.py`. It uses 32 ReLU units to implement a fixed,
additive, piecewise-linear risk score using only the 13 permitted antepartum
inputs. Feature and class positions are resolved by name. Every coefficient
and breakpoint is hand specified; no training, fitting, or outcome feedback is
used. `build()` uses only numpy and its arguments.

Pre-pregnancy hypertension and diabetes contribute the strongest effects:
1.25 and 1.10 score units, respectively, between the supplied absent and
present standardized values. Both conditions increase the risk of prematurity
and neonatal respiratory morbidity. Smaller terms describe higher risk at
young and advanced maternal ages, underweight and obesity, first birth and
high parity, and adverse obstetric history. Prior deaths receive more weight
than prior terminations. Age, BMI, and history effects are bounded so extreme
values cannot dominate the score. Missingness contributes only 0.10 per
missing field, capped at 0.20 in total; this is a weak reporting-risk assumption.

The model should rank births with established antepartum risk factors higher,
but the coefficients are clinical heuristics rather than estimated effects.
The additive intercept is irrelevant to AUROC, and the score is not a
calibrated clinical probability. Gestational age, plurality, birthweight, and
delivery information are unavailable, which limits discrimination for an
endpoint strongly driven by prematurity. No real-data AUROC can be claimed.

Validation passed with `python3 check.py` and `python3 run.py verify_model.py`.
The synthetic checks cover risk directions, binary-condition score increments,
tail saturation, capped missingness, feature/class reordering, finite weights,
and deterministic construction. They do not estimate predictive performance.
