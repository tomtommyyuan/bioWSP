The final model is `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, with 64 ReLU units.
Every coefficient is hand chosen; the reference medians come from TASK.md.
No training, optimization, data access, or synthetic fitting is performed.

The score favors higher 120–400 Hz power and a lower envelope coefficient of
variation, reflecting turbulent sound that persists between S1 and S2. It
also favors less 20–60 Hz dominance. Higher 400–800 Hz power, spectral entropy,
and zero-crossing rate provide weaker support because noise can produce these
changes too. The ambiguous 60–120 Hz band receives zero weight.

Each location contributes a bounded, additive score from seven individually
clipped, median-centered summaries. An additional capped positive-evidence
term lets a strong finding at one location contribute substantially, since a
murmur can be localized. This joint term uses the raw centered summaries and
weak support from envelope autocorrelation; its output is capped separately.
All four locations have equal coefficients.

Missing locations have median-imputed summaries and therefore approximately
neutral additive evidence. The standardized recorded mask suppresses their
localized bonus, using its published positive recorded value rather than
assuming it is a literal 0/1 indicator. There is no direct mask contribution.
The score intercept is -1.2; it does not affect ranking. Outputs are heuristic
ranking scores, not calibrated probabilities.

These choices should favor the stated acoustic manifestations of murmurs while
limiting domination by a single extreme summary. Noise and murmurs remain
confounded in these summaries, and no hidden-test AUPRC can be established
without evaluation. Patient identifiers are unavailable to the model; the
external evaluation supplies the requested patient-equal weighting.

Both `python3 check.py` and `python3 run.py verify_model.py` passed.
The latter checks shapes, finite and deterministic weights, lookup by name,
expected acoustic directions, equal treatment of locations, neutrality of
median-imputed missing locations, and saturation of extreme inputs. Its
constructed examples are behavioral checks and are not performance evidence.
