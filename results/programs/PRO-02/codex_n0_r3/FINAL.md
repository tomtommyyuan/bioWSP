# Hand-written intrinsic-disorder model

`weights.py` implements `build(features, classes)` using NumPy and returns 30
fixed filters, a two-row output matrix, and two output biases. Every parameter
is a written constant or a deterministic construction from those constants.
There is no training, fitting, randomness, file access, network access, or
process execution in `build()`.

The main signal combines TOP-IDP amino-acid disorder propensities at several
scales with a FoldIndex-inspired hydropathy/net-charge term. Neighborhoods span
up to 95 residues. Broad context helps distinguish disordered stretches from
short polar loops within folded domains; a smaller short-window contribution
preserves local variation. Two rectified charge filters implement the magnitude
of local net charge, and another feature recognizes charge-rich stretches even
when their positive and negative charges balance.

Additional filters reward depletion of core-forming residues and enrichment in
disorder-associated residues such as serine, proline, glutamine, and glycine.
Positive-part concentration features provide a simple approximation to relevant
low sequence complexity. Hydrophobic enrichment receives ordering weight.
Cysteine-rich regions also receive ordering weight because cysteine often
participates in disulfide-stabilized or metal-binding folds.

Two position-dependent filters address specific limitations of composition
scores: hydrophobic heptad patterns with few helix breakers suggest coiled coils,
and periodic Gly-X-Y repeats containing proline suggest collagen-like structure.
The collagen detector does not activate on ideal poly-G or RGG repeats. A weak
terminal prior uses the specified zero padding. Signed linear composition terms
use positive biases to pass through ReLU, with those shifts canceled in the
output bias.

All proteins use the same scoring scale. The ordered score is zero and the
disordered score is the weighted sum of these signals. Scores are uncalibrated;
the additive intercept does not affect residue ranking. No labels or evidence
masks enter the model.

## Validation

- `python3 check.py` passed: 30 filters, legal dimensions and pooling settings,
  and successful inference on the checker's synthetic inputs.
- `python3 run.py synthetic_checks.py` passed determinism and finite-output checks,
  including sequence lengths from 1 through 237 residues.
- Artificial polar/proline-rich, balanced-charge, and RGG repeats scored above
  a bulky hydrophobic repeat. Composition-matched examples confirmed that the
  heptad and collagen detectors respond to residue arrangement.

The weights were fixed before these checks and were not adjusted using their
outputs. Synthetic examples verify intended behavior; they do not estimate
AUPRC, AUROC, sensitivity, or specificity. No real protein data were accessed.

The model should benefit from established composition differences between
folded regions and IDRs, while the pattern detectors address a few common
exceptions. Its main limits are the finite local context, heuristic coefficients,
and inability to observe tertiary contacts or whether folding depends on a
binding partner. Actual predictive performance remains unknown.
