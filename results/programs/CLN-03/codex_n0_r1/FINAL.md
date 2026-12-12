# Hand-written ICU mortality score

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-selected constants. It returns the required arrays with 64 hidden units.
The survivor logit is zero; the death logit is the severity score. No data,
training, fitting, network access, file access, or process execution is used by
`build()`.

The hidden layer implements 32 bounded, piecewise-linear contributions. Each is
a clinical threshold ramp made from two ReLUs. Contributions cover age, Glasgow
Coma Score, renal and hepatic dysfunction, platelets and white cells, lactate,
acid-base and electrolyte disturbances, hypoglycemia, hypotension, heart rate,
temperature, respiratory rate, oxygen support, and oxygenation. Thresholds and
relative weights reflect general critical-care severity reasoning; this is not
an implementation of a validated clinical score.

Most contributions emphasize the last measurement while retaining a smaller
contribution from the worst value. Best GCS and minimum lactate also distinguish
persistent dysfunction from a transient abnormality. Every continuous severity
contribution saturates, limiting the effect of an extreme charting value.
Moderate BUN elevations receive a steeper response than very high elevations.

Small linear terms account for ICU type, mechanical ventilation, and the
presence of a few selectively ordered tests. Cardiac surgery recovery receives
a lower baseline score. Normal imputed measurements are neutral for physiologic
severity. Missing urine and missing constituents of the oxygenation proxy are
explicitly handled. Per-entry urine volumes receive only a weak low-maximum
penalty; they are never interpreted as daily urine output. The oxygenation term
uses a bounded linear proxy, `300 * FiO2_last - PaO2_last`, with a modest weight
because the measurements need not be contemporaneous.

The expected ranking advantage comes from combining multiple organ-system
abnormalities, giving persistent dysfunction more weight, and reducing the
influence of isolated artifacts. Uninformative or difficult-to-interpret
features, including body size and nonspecific enzyme elevations, are unused.

The intercept is a hand-selected offset and does not affect AUROC. Neither
probabilities nor the zero-score classification threshold are empirically
calibrated. Synthetic checks can establish implementation behavior, but cannot
establish AUROC, clinical validity, or performance on the hidden test set.

Validation commands: `python3 check.py` and `python3 run.py verify_model.py`.
Both passed. The supplied checker confirmed valid shapes and values with
`H = 64`; all synthetic behavior checks passed.
The latter uses constructed examples to check severity ordering, recovery,
bounded outlier influence, missing-value handling, feature/class indexing, and
deterministic construction. These examples are not used to fit parameters.
