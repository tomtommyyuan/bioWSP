# Hand-written enhancer detector

The final model is in `weights.py`. It uses 26 convolutional filters of widths
1–32 and was selected by its highest dev AUROC: **0.7421** on 4,000 windows.
All 10 permitted dev evaluations were used. The hidden test set was not accessed.

## Model and rationale

The score combines four kinds of hand-specified evidence:

- **Composition:** mean GC content in the central 200 bases and the complete
  400-base window, plus the frequency of exact CpG dinucleotides in the central
  240 bases. Their output coefficients are 4, 2, and 16, respectively.
- **Local GC enrichment:** a width-32 filter with weights 1/32 for C and G and
  bias -0.5. Max pooling over the complete window detects a short GC-rich tract;
  its output coefficient is 4.
- **Transcription-factor motifs:** six consensus patterns represent AP-1, CREB,
  two ETS patterns, TEAD, and RUNX. These are scanned over the central 280 bases
  with max pooling. Their coefficients are 0.80, 0.50, 0.40, 0.30, 0.35, and
  0.30, respectively.
- **Repeat evidence:** four conserved Alu-like patterns are scanned over the
  whole window, each with coefficient -0.80. Poly-C/G and CA/TG repeat patterns
  are scanned centrally, with coefficients -0.60 and -0.40. These penalties help
  distinguish GC-rich repeats from regulatory sequence.

Accessible regulatory DNA often has GC/CpG enrichment and transcription-factor
binding sites. Local GC enrichment accommodates a regulatory tract within a
mixed-composition window. The repeat penalties address a source of misleading
composition and motif signals. These are sequence heuristics, not direct
measurements of enhancer activity.

For each non-N IUPAC consensus position, a fixed probability mass of 0.85 is
distributed equally across allowed bases, and 0.15 across disallowed bases.
Weights are log2 odds against a uniform base background. N positions have zero
weights. Each motif is normalized to give response 1 for a consensus match;
the mismatch allowance is `min(6, 0.45 * maximum_log_odds)` bits. Reverse-
complement filters share coefficients; palindromic matrices are included only
once. Pooling intervals are symmetric, making the complete score invariant
under reverse complementation.

The no-enhancer logit is zero. The enhancer logit is the weighted feature sum
minus a fixed prior offset of 4.10. The offset is
`6 * 0.45 + 16 * 0.025 + 0.50 + 4 * 0.125`; it was not calibrated to dev labels.
Class-row placement follows the supplied class names.

All constants and motif-construction rules were written manually. No training,
optimizer, regression, or parameter estimation was performed, including on
synthetic inputs. Dev summary metrics were used to compare hand-specified
feature designs. `build()` is deterministic, uses NumPy, and performs no file,
network, or process access.

## Dev results

Sensitivity and specificity are reported as fractions. All classification
metrics use the prescribed threshold `score > 0`.

| Evaluation | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Central/global GC and central CpG | 0.6995 | 0.5905 | 0.315 | 0.866 | 22.4% |
| 2 | 1 + broad TF motif panel, max pooling | 0.7027 | 0.6438 | 0.569 | 0.718 | 42.5% |
| 3 | 2 + Alu and simple-repeat penalties | 0.7152 | 0.6520 | 0.534 | 0.770 | 38.2% |
| 4 | 3 with motif/repeat occurrence sums via mean pooling | 0.6656 | 0.5910 | 0.835 | 0.347 | 74.4% |
| 5 | 3 with central-versus-flanking GC contrast | 0.6953 | 0.6400 | 0.564 | 0.716 | 42.4% |
| 6 | 3 with all composition and motif/repeat features over the full window | 0.7101 | 0.6502 | 0.770 | 0.531 | 62.0% |
| 7 | 3 + max-pooled 32-base GC enrichment | 0.7285 | 0.6617 | 0.556 | 0.767 | 39.5% |
| 8 | 7 without TF motifs | 0.7214 | 0.6278 | 0.380 | 0.875 | 25.2% |
| 9 | 7 with only the six retained TF patterns | 0.7343 | 0.6462 | 0.432 | 0.861 | 28.5% |
| **10** | **9 with shorter Alu signatures, full-window Alu pooling, and an Alu linker replacing poly-A/T** | **0.7421** | **0.6410** | **0.395** | **0.887** | **25.4%** |

The final choice optimizes the requested AUROC, not threshold accuracy. Its
fixed threshold is conservative: sensitivity is 39.5% and specificity 88.7%.
The score is not a calibrated probability. Extreme GC homopolymers can still
score positively despite the repeat penalties. Dev performance was used for
model selection and does not establish performance on the hidden chromosomes.

## Validation and reproducibility

`python3 check.py` passed for every evaluated candidate. The final model also
passes `python3 run.py verify_model.py`, which checks deterministic construction,
class-order handling, finite synthetic scores, reverse-complement invariance,
and consensus-response normalization. These checks use no real sequences and
do not fit parameters.

Evaluation 10 reported source SHA256 prefix `8296c235a12c`. Subsequent cleanup
only removed unused motif definitions and the redundant selection step. The
complete model-parameter SHA256 was checked before and after cleanup and is:

`612111380c61c9766fba6c8bd27dada06de89463925c69d1b901c5092c4ab5b6`

Thus the final filters, pooling settings, output weights, and biases match the
evaluated model exactly. `verify_model.py` prints this parameter digest.
