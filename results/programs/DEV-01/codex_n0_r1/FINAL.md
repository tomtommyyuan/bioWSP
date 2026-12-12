# Hand-written early-lethality model

`weights.py` implements a fixed model with 14 ReLU units. Its score is the
`before_e9_5` logit minus the `later_window` logit. Every coefficient and threshold
was selected by hand; no training, optimization, real gene examples, or evaluation
feedback were used.

The main signal is **negative Avana CRISPR proliferation score**. Strong
cell-autonomous essentiality suggests a requirement for basic cellular functions
during the rapid growth of the early embryo. Its coefficient is -1.65 across the
central standardized range, with gentler slopes below -2 and above +0.8. Stronger
essentiality always increases the predicted early-lethality score.

The secondary contributions are deliberately modest:

| Feature | Score coefficient | Treatment |
| --- | ---: | --- |
| Adult cortex expression | -0.12 | Clip to [-2, 2]; apply only when measured |
| Transformed fibroblast expression | +0.30 | Clip to [-2, 2]; apply only when measured |
| Adult ovary expression | +0.15 | Clip to [-2, 2]; apply only when measured |
| Adult testis expression | +0.08 | Clip to [-2, 2]; apply only when measured |
| Paralog count | -0.25 | Clip to [-0.66, 2] |
| Longest transcript length | -0.22 | Clip to [-2.5, 2.5]; apply only when measured |

All bounds refer to the standardized input channels. Adult expression provides
weak evidence for general cellular activity; it is not embryo expression. A
cortex-biased profile weakly favors a later specialized requirement, while a
uniform increase across all four tissues raises the score. More paralogs weakly
favor compensation and delayed lethality. Longer transcripts weakly favor later
specialized functions. These are biological tendencies, not universal rules.

The expression and length masks exactly remove their respective contributions
when missing; missingness has no independent effect. Clipping prevents extreme
secondary measurements from exerting unlimited influence. The explicit score
intercept is -0.10 and does not affect AUROC. Scores are ranking heuristics, not
calibrated probabilities.

The rationale concerns **timing among already lethal knockouts**, rather than
lethality versus viability. Neither gene identities nor family membership enter
the model, allowing the same priors to apply to unseen paralog families. Maternal
rescue, extraembryonic defects, and embryo-specific developmental requirements
cannot be resolved from these inputs, so they remain sources of uncertainty.

Both `python3 check.py` and `python3 run.py verify_weights.py` passed. The
latter checks the exact score formula, deterministic finite weights, complete
masking of missing measurements, monotonicity in essentiality, and invariance
to feature/class ordering on synthetic inputs. No predictive performance can be
estimated without the hidden evaluation.
