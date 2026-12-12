The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, with 40 ReLU units. Every
coefficient and threshold is hand-specified; there is no training, fitting, file
access, network access, or process execution inside `build`.

The death-minus-survival score combines clinical burden and tumour biology:

- Increasing age raises risk, more steeply in the older standardized-age range.
  The benefit of younger age levels off at the low end.
- Tumour size and positive nodes increase risk with diminishing increments.
  The nodal curve gives additional weight to the transition from no involved
  nodes to a small positive burden. Higher grade also increases risk.
- ER/PR positivity and hormone-associated expression lower risk; HER2 status
  and ERBB2/GRB7 expression raise it. A five-gene proliferation panel raises
  risk. BCL2, SCUBE2, and BAG1 supply modest favorable contributions; MMP11
  supplies a modest adverse contribution. CD68 and GSTM1 receive very small
  weights because their independent prognostic value is less certain.
- Correlated gene measurements receive small individual weights, and each
  expression contribution saturates outside standardized values [-2.5, 2.5].
- Missing size and grade are corrected from their stated median imputations
  to neutral standardized-zero contributions. Missing nodes receive an
  intermediate risk adjustment instead of the full node-negative benefit.

These choices reflect established directions of breast-cancer prognosis and
the importance of age for all-cause mortality. The gene panel supplements
clinical predictors without treating correlated markers as separate large
effects. All nonlinear thresholds use the supplied standardized scale; no
unreported raw-unit conversion is assumed. The nodal lower endpoint uses the
rounded value supplied in TASK.md.

The intercept uses the supplied training class ratio as a reference offset.
Scores are intended for ranking and are not validated absolute probabilities.
Treatment effects and cohort-specific associations are unknown. Hidden-test
AUROC cannot be established without outcome data.

Validation passed: `python3 check.py` accepted all shapes and values and ran
the model on synthetic inputs. `python3 run.py verify_model.py` confirmed the
intended directions for all 22 measured predictors, the missing-value
adjustments, invariance to feature/class ordering, and deterministic arrays.
These are implementation checks, not evidence of predictive accuracy. No
weights were fitted or selected using these checks.
