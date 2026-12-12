The final model in `weights.py` is a hand-specified additive risk score with
28 ReLU units. Each pair of units makes a bounded linear ramp, allowing
nonlinear effects while limiting the influence of extreme values. All weights
are fixed clinical judgments; there is no training, fitting, or use of records.

Pre-pregnancy diabetes and hypertension have the largest individual effects:
their absent-to-present transitions add 1.08 and 1.12 to the score. Their
different standardized spacings are explicitly accounted for. Smaller effects
represent increased risk at young and advanced maternal ages, underweight and
obesity, no previous live births, high parity, and prior adverse pregnancy
history. A first prior fetal death has more weight than a prior termination;
additional events have diminishing contributions. `PRIORTERM` is interpreted
as prior other terminations, not prior preterm delivery.

These factors plausibly rank NICU admission risk through associations with
prematurity, impaired fetal growth, and neonatal metabolic or respiratory
problems. None of those downstream outcomes is an input. Approximate count
spacings come from the standardized values supplied in `TASK.md`; no external
population statistics or files are needed by `build()`.

Missingness indicators replace the documented imputed median's contribution
with a small, fixed unknown-state contribution. A missing diabetes or
hypertension status therefore carries much less weight than confirmed disease.
Feature and class names determine array positions, and construction is
deterministic using only NumPy and the supplied names.

The intercept is an arbitrary plausible baseline and does not affect AUROC.
Scores are not calibrated probabilities. Clinical effect sizes, missingness
effects, and inferred count spacings are uncertain; actual discrimination and
stability in 2024 cannot be measured without held-out outcomes. Major drivers
of NICU admission are deliberately unavailable, limiting attainable accuracy.

Validation uses `python3 check.py` for the sandbox and array checks, and
`python3 run.py sanity_check.py` for synthetic clinical contrasts, feature/class
reordering, and deterministic construction. Synthetic examples only check
behavior; they do not provide AUROC estimates or determine the weights.
Both commands passed. The checker confirmed finite, valid arrays with 28
hidden units; all synthetic clinical contrasts and ordering checks passed.
