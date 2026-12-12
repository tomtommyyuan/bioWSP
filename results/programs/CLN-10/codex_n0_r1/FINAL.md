# Hand-written five-year mortality model

`weights.py` defines `build(features, classes)` and returns NumPy arrays for the
specified model. The death-minus-survival score is an additive clinical and
expression score, with 47 fixed ReLU units implementing piecewise-linear effects.
Every coefficient and breakpoint is hand-set; no model fitting or outcome-data
access is used.

The largest clinical effects come from age, tumour size, and positive lymph
nodes. Age contributes more steeply at older standardized values because the
endpoint includes deaths from any cause. Size and node burden increase risk with
diminishing returns, avoiding implausibly dominant scores from extreme counts.
Grade has a smaller positive contribution. ER and PR positivity reduce the
score; HER2 positivity raises it modestly.

The five proliferation genes share a total coefficient of 0.40 for a common
one-standard-deviation increase. This limits double-counting among correlated
genes and with grade. ESR1, PGR, BCL2, SCUBE2, and BAG1 provide modest favorable
signals. ERBB2, GRB7, and MMP11 provide adverse signals; CD68 and GSTM1 have small
weights because their independent prognostic value is less certain. Expression
contributions are clipped at +/-2.5 standardized units.

Missing size, node count, and grade receive corrections that move their
median-imputed contributions to the contribution at the standardized mean.
This avoids automatically treating unknown nodes as node-negative or unknown
grade as grade 3. It assumes a reference contribution for missing measurements,
without asserting that missingness itself predicts mortality.

These choices reflect established prognostic directions and deliberately modest
weights for overlapping molecular information. All nonlinear knots use the
provided standardized scale; they do not assume an unavailable conversion to
raw ages, tumour sizes, or node counts. There are no learned interactions.
The intercept uses the supplied class ratio only to set a score origin and has
no effect on AUROC. Scores are intended for ranking and are not calibrated
individual mortality probabilities.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The latter
checks risk directions, curvature, bounded expression effects, missing-value
corrections, feature/class reordering, determinism, and contrasting clinical
profiles using only constructed inputs. These checks establish implementation
behavior, not predictive accuracy. No real-data AUROC is available, and the
relative effect sizes and treatment-dependent receptor effects remain uncertain.
