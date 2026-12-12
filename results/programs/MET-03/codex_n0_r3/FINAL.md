The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the prescribed architecture, with 30 ReLU units.
Every coefficient and clipping threshold was specified by hand; no data,
training, fitting, optimization, or external information retrieval was used.

The after-exercise score is a weighted sum of 15 clipped standardized
log-concentrations. Lactate (weight 3.40) and lactoyl phenylalanine (2.50)
provide the strongest evidence: exhaustive cycling sharply increases
glycolytic lactate production, which also supports lactoyl phenylalanine
formation. Hypoxanthine (1.25), xanthine (0.45), and inosine (0.30) reflect
ATP degradation. Pyruvate (0.90), succinate (0.85), and acetylcarnitine (0.70)
provide additional evidence of intense energy metabolism.

Smaller positive weights cover malate, alpha-ketoglutarate, fumarate, citrate,
propionylcarnitine, and alanine. Glutamate has a small negative weight, reflecting
possible muscle uptake and amino-nitrogen transfer. These weaker or correlated
responses receive substantially less influence than the primary markers.
The remaining 150 metabolites have zero weight, including ketones, whose
response depends on fasting and exercise duration, and hormones whose timing
or measurement makes them less dependable one minute after exhaustion.

The hidden layer implements clipping, not learned interactions. Each marker's
contribution saturates at its stated bounds so that extreme values cannot
dominate the entire score. A value at the pooled center contributes zero;
median-imputed missing values near that center contribute little. Combining
several biological pathways helps when a primary marker is unquantified.
Opposite half-scores form the two logits. The intercept is zero, consistent
with pooled centering and balanced classes; it is not a calibrated clinical
decision threshold or probability.

Validation passed: `python3 check.py` reported `CHECK OK`, and
`python3 run.py verify_model.py` passed all fixed synthetic sanity checks.
Synthetic checks examine direction, neutral input,
missing lactate, outlier resistance, ignored features, name-based indexing,
and determinism. They cannot establish AUROC or any real-data performance.
The main uncertainties are individual baseline variation, immediate response
timing, and how circulating exercise signals appear in dried whole blood.
