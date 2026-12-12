# Hand-written insulation-boundary model

`weights.py` provides `build(features, classes)` and returns finite NumPy
arrays for the specified architecture, with 50 ReLU hidden units. All
coefficients are fixed by hand. The function is deterministic, uses names
to locate the input and output axes, and performs no file access, network
access, process execution, training, or fitting.

The score emphasizes nearby CTCF and RAD21 binding. For the radius-25-kb
window, each protein's evidence combines half the approximate peak count
(`25 * density`) with its signal sum divided by 200 for CTCF or 100 for
RAD21. These fixed scales account for the supplied raw feature magnitudes.
Wider-window evidence uses the same density coefficient and divides signal
sums by an additional factor of four, making it comparable on a
per-50-kb basis.

A piecewise-linear function `g` applies diminishing returns. Its breakpoints
are 0.5, 1, 2, 4, 8, and 16; successive slopes are 1, 0.75, 0.5, 0.3, 0.16,
0.08, and 0.04. The main score is

```
g(C_local) + 1.15*g(R_local)
+ 0.75*(g(C_local) + g(R_local) - g(C_local + R_local))
+ 0.35*g(C_broad) + 0.40*g(R_broad)
```

For nonnegative inputs, the expression in parentheses is nonnegative and
vanishes when either local protein evidence is absent. It rewards joint
occupancy while retaining partial evidence from either protein alone.
The positive final slope preserves distinctions among very strong inputs.

Additional bounded bonuses reward multiple nearby peaks (up to four per
protein) and local density exceeding wider-window density. Motif evidence
receives small weights, 0.12 locally and 0.04 in the wider window, after
applying `g` to `50 * motif_density`. A measured zero remains zero. Both
class biases are zero, and the non-boundary logit is zero; the boundary
logit is the ranking score, not a calibrated probability.

The biological rationale is that occupied CTCF sites can arrest cohesin
extrusion, and clusters supported by RAD21 are plausible strong barriers.
Wider occupancy provides context, while local concentration helps identify
a boundary neighborhood. Sequence motifs alone establish neither binding
nor orientation, so their influence is deliberately small. The inputs
cannot establish exact protein colocalization, convergent motif orientation,
or the precise boundary bin within a window.

Validation passed: `python3 check.py` for the official structural and synthetic
checks, and `python3 run.py verify_model.py` for direct-formula agreement,
determinism, reordered axes, and illustrative occupancy comparisons. These
checks do not estimate predictive performance. No real data or scoring
feedback were used, so hidden-test AUPRC remains unknown.
