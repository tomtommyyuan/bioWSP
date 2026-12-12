The final model is in `weights.py`. It is a deterministic, hand-written risk
score implemented by the specified linear-plus-ReLU architecture, with 32 hidden
units. All coefficients and thresholds are fixed judgments from breast-cancer
prognosis and the standardized input descriptions. No model fitting, patient
data, external resources, or performance feedback were used.

The strongest contributions come from nodal involvement, tumour size, and age.
Size and node effects increase with diminishing slopes, so the first involved
nodes matter more than additional nodes in already extensive disease. Age has a
broad middle-age plateau, a small very-young penalty, and a progressively steeper
older-age effect to reflect the all-cause mortality endpoint. Higher grade also
increases risk.

The five proliferation genes share a modest positive contribution. ESR1, PGR,
BCL2, and SCUBE2 share a protective endocrine-differentiation contribution;
clinical ER/PR positivity is also favorable. HER2 status and ERBB2/GRB7 expression
increase risk modestly. MMP11 and CD68 have small adverse contributions, while
BAG1 and GSTM1 have small favorable ones. Related measurements share coefficient
budgets to limit double-counting, and expression contributions are bounded to
limit extreme values.

Missing grade is assigned the contribution of the standardized training mean
instead of the imputed grade-3 median. Missing nodal status receives a modest
offset above the imputed node-negative state. Missing tumour size retains its
median-based contribution. These are fixed uncertainty assumptions, not learned
effects of missingness.

These directions follow established prognostic associations, while nonlinear
tumour-burden effects and older-age risk should improve ordering compared with a
purely linear score. Exact weights, standardized thresholds, and missingness
adjustments remain judgment calls. Treatment is unavailable and can modify
associations, particularly for HER2. The score is intended for ranking only;
neither its logits nor their softmax are validated mortality probabilities.
Hidden-test AUROC is unknown.

Validation completed successfully with `python3 check.py`: all parameter shapes
and values were accepted, with 32 hidden units. `python3 run.py validate_model.py`
also passed checks on constructed inputs for increasing anatomical risk,
diminishing node effects, increasing older-age risk, qualitative low/high risk
ordering, deterministic finite parameters, and feature/class reordering. These
are structural and qualitative checks only, with no estimate of predictive
performance and no coefficient fitting.
