The final model is in `weights.py`. It uses five bounded, additive biological
signals, encoded exactly with ten ReLU units. Every coefficient and cutoff is
hand specified. It does not train, inspect gene identities, or access data.

Let `clip(v, L, U)` restrict a value to the interval `[L, U]`, `A` be the mean
of the four standardized adult expression channels, and `D` be standardized
fibroblast expression minus standardized cortex expression. The score for
death before E9.5 is:

```
-0.10
-1.50 * clip(avana_crispr_mean,             -2.50, 0.80)
-0.25 * clip(log1p_paralogues_30aa,         -0.70, 2.50)
-0.30 * measured_transcript_length
      * clip(log1p_transcript_length_max,  -2.00, 2.00)
+0.30 * measured_adult_tpm_panel * clip(A, -1.50, 1.50)
+0.30 * measured_adult_tpm_panel * clip(D, -2.00, 2.00)
```

The early logit is half this score and the later logit is its negative half.
The small negative intercept approximates the supplied early-versus-later
class odds; it affects the zero threshold, not AUROC. This is a ranking score,
not a calibrated probability.

Strong CRISPR growth dependency receives the largest weight because basic
cellular functions such as replication, translation, and RNA processing are
needed during rapid early embryonic proliferation. Disrupting them is more
likely to cause early death than disrupting a specialized organ function.
Cell-line dependency is an imperfect proxy: developmental signaling genes
can be early lethal without a strong proliferation phenotype in cultured cells.

More paralogues weakly favor later death because overlapping functions may
buffer early development. This count does not establish functional redundancy,
and its weight is small. Longer transcripts also weakly favor later death:
long genes are common among specialized developmental and neuronal functions,
whereas many basic cellular genes are relatively compact. There are substantial
exceptions, including long genes required for early chromatin regulation.

The adult panel contributes weaker clues. Broad expression modestly favors
widely required cellular functions. Relative fibroblast expression modestly
favors general cellular activity, while relative cortex expression can mark
specialized functions whose loss manifests later. The contrast compares
standardized channels, not raw TPM ratios. Neither ovary nor testis expression
is interpreted as maternal provisioning or embryonic expression. Averaging
the four tissues limits the combined influence of correlated measurements.

Clipping limits extrapolation from extreme values. The masks exactly remove
their associated contributions when a measurement is absent; missingness has
no independent predictive weight. All coefficients describe general biological
priors, which can transfer across held-out paralog families. The task is timing
among already lethal knockouts, not lethality versus viability.

Validation passed: `python3 check.py` checked the required interface and synthetic
execution, and `python3 run.py verify_model.py` checked biological ordering,
signal dominance, missingness handling, bounded extremes, deterministic
construction, and feature/class order invariance. No real-data performance
estimate is available, and no weights were fitted to synthetic inputs.
