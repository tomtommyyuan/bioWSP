# Hand-written RBFOX2 binding model

The final model is `weights.py`, exposing `build(features, classes)`. It uses
64 filters, with widths from 1 to 16. Every weight is specified by hand or
expanded deterministically from the motif constants. There is no training,
optimizer, regression, randomness, file access, network access, or process
creation in `build()`.

## Recognition and rationale

- **Direct recognition dominates.** `GCAUG` is the main core, and the preferred
  `UGCAUG` receives additional weight. An exact-match filter assigns 1 to the
  required base at each position and uses bias `1 - motif_length`, so its ReLU
  output is exactly 1 for a match and 0 otherwise.
- **Position and multiplicity matter modestly.** Max pooling finds a site
  anywhere in the 101-base transcript-oriented window. Nested intervals within
  approximately 35, 20, and 10 bases of the center add progressively smaller
  bonuses. Mean pooling, multiplied by the number of valid starts, counts
  canonical sites. This preserves evidence from sites away from the peak center
  and rewards multiple sites. Reverse complements are not scanned.
- **Weaker direct-site hypotheses break ties.** Smaller weights detect
  `GCUUG`, `GCACG`, `GAAUG`, `GCCUG`, `GCGUG`, and `GCAUA`, their upstream-U
  versions, and central occurrences. Very weak `GCAUC`/`GCAUU` variants and a
  downstream-U preference complete the hand-set affinity hierarchy. These
  weights express qualitative hypotheses, not measured binding energies.
- **RNA context supplies secondary evidence.** Whole-window and central
  mean-pooled base preferences favor U-rich sequence. Lower-weight GU-rich,
  G-rich, and poly-U motifs represent possible recruitment through RBFOX2's
  associated RNA-binding proteins, including LASR partners. Eight- and
  sixteen-base filters also detect tracts exceeding 75% G/U, allowing
  interruptions in exact repeats. These are contextual heuristics rather than
  claims that every such sequence directly binds RBFOX2.

The first output row is zero; the second sums these features and adds the
fixed intercept -3.5. The scores are ranking scores, not calibrated binding
probabilities. The intercept does not affect AUPRC or AUROC. No transcript
region labels, gene identities, or cell-line identifiers are used.

The sequence specificity of the RBFOX RNA-recognition domain should transfer
across genes and cell lines. Protein-partner and composition features may
transfer less reliably. The hidden HepG2 test set was not accessed; the dev
results below do not establish its performance.

## Dev evaluations

All 10 permitted evaluations were used. Each candidate was written manually;
the only real-data information returned was the evaluator's aggregate scores.
The final candidate had the highest observed dev AUPRC and was retained.

| Call | Hand-written candidate | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Canonical motifs, broad position bonuses, site counts | 0.3643 | 0.6419 | 0.3846 | 0.8619 |
| 2 | 1 plus weaker core variants | 0.3969 | 0.6505 | 0.3985 | 0.8521 |
| 3 | 2 plus U-rich context | 0.4072 | 0.6545 | 0.4224 | 0.8408 |
| 4 | 3 plus partner-associated motifs and counts | 0.4287 | 0.6837 | 0.4830 | 0.8045 |
| 5 | 4 with doubled positional bonuses | 0.4236 | 0.6827 | 0.5095 | 0.7743 |
| 6 | 4 with saturating partner-repeat evidence | 0.4270 | 0.6797 | 0.4603 | 0.8228 |
| 7 | 4 plus additional GU-rich partner motifs | 0.4297 | 0.6895 | 0.5359 | 0.7544 |
| 8 | 7 plus interrupted GU-rich tracts | 0.4326 | 0.6952 | 0.6557 | 0.6375 |
| 9 | 8 with direct-recognition contributions halved | 0.4183 | 0.6918 | 0.5977 | 0.7011 |
| **10** | **8 plus terminal variants and downstream U (final)** | **0.4339** | **0.6955** | **0.6633** | **0.6318** |

The dev set contains 3,965 windows with 20% bound; random ranking has expected
AUPRC approximately 0.20. The evaluator reported final `weights.py` SHA-256
prefix `a2e60f9dd645`. Selecting among ten candidates can make the best dev
score optimistic; no hidden-test result is available.

## Validation

Both checks passed for the final model, with SHA-256 prefix `a2e60f9dd645`.

- `python3 check.py` validates the final model's shapes, values, and execution
  on random synthetic input.
- `python3 run.py verify_synthetic.py` checks deterministic construction,
  canonical versus weaker recognition, a modest center preference, increased
  evidence from two sites, both window boundaries, and strand specificity on
  constructed sequences. It performs no fitting and uses no real data.
