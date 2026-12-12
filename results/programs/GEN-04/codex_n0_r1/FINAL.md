# Hand-written cross-ancestry replication model

`weights.py` supplies a deterministic NumPy `build(features, classes)` function.
It returns the specified linear-plus-ReLU model. All weights follow fixed
formulas and hand-chosen constants; no observations, training, optimization,
external resources, or evaluation feedback are used.
The hidden layer contains 38 units, below the limit of 64.

The main ranking quantity approximates the logarithm of the expected South
Asian association Z magnitude. For a shared effect on a comparable phenotype
scale, the usual approximation is

    |Z_target| ≈ |Z_discovery| × sqrt((N_target / N_discovery)
                                    × H_target / H_discovery),
    H = 2 × MAF × (1 − MAF).

The model uses fixed piecewise-linear functions, encoded exactly by ReLUs:

- Discovery strength is a logarithmic transform of `abs_z_discovery`, using
  an approximate raw Z of `7.7 + 3.2*x` and subtracting 0.5 as a modest
  winner's-curse allowance. Its upper tail remains increasing.
- Each ancestry's MAF is approximately reconstructed by mapping its supplied
  standardized 1st and 99th percentiles to 0.005 and 0.495. A bounded spline
  approximates log heterozygosity. The target-minus-discovery correction has
  coefficient 0.40, slightly below the theoretical 0.50 because normalization
  and portability are uncertain. Rare-frequency tails are capped.
- A small positive weight on `log_effective_n_ratio` accounts for study size.
  Its weight of 0.06 assumes a raw natural-log-ratio standard deviation near
  0.12. Absolute target sample size is omitted to avoid double counting.
- Bounded, weak penalties for allele-frequency divergence and dense European
  LD allow for imperfect tagging across ancestries. Nearby significant rows
  receive a small corroboration bonus.

Signed beta and Z, absolute beta, the redundant discovery P value, effect-allele
frequency, nearest-lead distance, and transition status have zero direct weight.
This preserves sign invariance and avoids confounding effect magnitude with
trait units. The intercept uses the stated rare replication rate; it does not
affect ranking and should not be interpreted as probability calibration.

Strong discovery evidence and adequate target heterozygosity should concentrate
the rare replicating leads near the top. This remains a scientific heuristic:
the actual normalization constants, trait-specific testing thresholds, causal
effects, and South Asian LD are unavailable. The quantile-based reconstructions
and small context adjustments are assumptions, not estimated parameters. Hidden
test AUPRC is unknown.

Validation uses `python3 check.py` for the required interface and
`python3 run.py verify_model.py` for constructed-input behavior checks:
monotonic power responses, target-frequency loss, sign invariance, cancellation
at matching reconstructed frequencies, deterministic construction, and correct
behavior under reordered feature and class names. These checks use no real data
and do not select or fit weights.
Both validation commands completed successfully.
