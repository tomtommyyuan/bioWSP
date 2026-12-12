# Handwritten antepartum NICU ranking model

`weights.py` implements the requested NumPy model with 36 ReLU units. All
weights are hand-set constants or arithmetic conversions of the standardized
anchors in TASK.md. There is no training, optimization, data access, randomness,
network access, or process creation in `build()`.

The `no_nicu` logit is zero; the `nicu` logit is an additive risk score with
intercept -2.65. Each pair of hidden units implements a capped linear ramp,
allowing curved effects without giving extreme counts unlimited influence.
Features and classes are resolved by name, so their ordering is respected.

## Risk assumptions

- Pre-pregnancy diabetes and hypertension receive the strongest contributions:
  +1.25 and +1.20, respectively. Both can lead to preterm delivery and neonatal
  morbidity through pathways that begin before labour.
- Age has a shallow low-risk middle, a modest younger-age penalty, and increasing
  older-age risk. BMI has separate underweight and obesity effects. The knots
  use standardized units because exact raw means and scales were not supplied.
- No prior live birth adds approximately 0.20. Risk rises modestly again beyond
  approximately three prior live births. Older age with no prior live birth
  adds a small interaction, capped at 0.20.
- Prior deaths contribute approximately 0.55, 0.25 and 0.10 for the first three;
  further deaths add nothing. Prior other terminations receive smaller effects,
  capped at 0.36. These conversions use approximate count spacing from the
  supplied standardized percentiles and are assumptions, not measured scales.
- A missingness indicator suppresses its field's measured contribution at the
  supplied imputation median. Small fixed unknown-state contributions replace
  that effect. The model does not assume missing values are observed normal
  measurements, or impose an additional reporting-quality penalty.

The expected ranking benefit comes from combining established maternal disease
risks with weaker nonlinear demographic and obstetric-history risks. Modest
effects, bounded tails and no year-dependent inputs should reduce dependence
on individual unusual records or a particular reporting year.

## Validation and limits

Run `python3 check.py` for the provided sandbox, shape and synthetic-input check.
Run `python3 run.py test_model.py` for deterministic synthetic behavior checks,
including disease increments, curved age/BMI effects, history effects, capped
tails, missing-value handling, and feature/class reordering. These tests check
the intended implementation; they do not establish predictive accuracy.

Both commands passed. The provided checker confirmed `W0` shape (2, 13),
36 hidden units, and successful evaluation on its synthetic inputs. All
assertions in the behavior checks passed.

No real records or scoring feedback were available. AUROC is unknown. The
intercept and effect sizes are heuristic; the resulting logits are not
validated probabilities. Major NICU determinants such as gestational age,
plurality and delivery complications are unavailable and are not used.
