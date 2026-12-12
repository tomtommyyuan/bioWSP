# Final enhancer detector

The final model is `weights.py`, with `MODEL = "global_full"`. It contains
58 convolutional filters with widths from 1 to 24 bases. Its best observed
development AUROC was **0.7193** on 4,000 windows. At score > 0, accuracy was
**65.45%**, sensitivity **52.8%**, specificity **78.1%**, and the predicted
positive share **37.4%**. This is the exact file evaluated in call 6, with
SHA-256 prefix `520f42eee8c8`.

## What the model does

- One mean-pooled filter measures whole-window GC fraction, with coefficient
  12. GC enrichment is a useful, imperfect prior for human regulatory DNA.
- Forty-three max-pooled filters recognize 25 hand-written TF consensus
  patterns, covering AP-1, ETS, GATA, RUNX, C/EBP, E-box factors, TEAD,
  SP/KLF, and other regulatory families. IUPAC degeneracy determines the
  mismatch costs. Each motif has a reverse-complement filter unless its
  weight matrix is already reverse-complement symmetric.
- Ten mean-pooled filters penalize simple-repeat abundance: homopolymers,
  alternating CG, and CA/TG repeats.
- Four max-pooled filters penalize matches to two longer Alu consensus
  segments on either strand. These help distinguish repeat-associated GC
  enrichment from regulatory sequence evidence.

The class-0 logit is zero. The class-1 logit sums these fixed contributions
with intercept -6.3. The final model pools over the entire window; it does
not assume that the enhancer sits at the center. Maximum pooling caps each
TF motif's contribution, which reduced the influence of repeated incidental
matches compared with counting all matches in the tested designs.

These features are expected to help because enhancer sequences often contain
TF binding sites and have sequence composition that differs from background
genomic DNA. The model cannot measure accessibility, histone modifications,
or cell-type-specific activity. Its scores are not calibrated probabilities.

## Development results

All ten permitted development evaluations were used. Every coefficient and
motif was hand-written; there was no training, regression, optimization, or
fitting on synthetic inputs. Only the reported aggregate development metrics
were observed. The initial four candidates were specified before evaluation
1, and the remaining six comparisons were specified before evaluation 5.
The final candidate was selected by reported AUROC, without calibrating the
score-zero threshold. `DESIGN.md` describes the comparisons.

| Call | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | gc | 0.7002 | 0.6228 | 0.425 | 0.820 | 30.2% |
| 2 | composition | 0.6985 | 0.6138 | 0.393 | 0.834 | 28.0% |
| 3 | composition_repeats | 0.7070 | 0.6168 | 0.365 | 0.868 | 24.9% |
| 4 | full | 0.7164 | 0.6465 | 0.482 | 0.811 | 33.5% |
| 5 | full_density | 0.6887 | 0.6320 | 0.644 | 0.620 | 51.2% |
| **6** | **global_full (selected)** | **0.7193** | **0.6545** | **0.528** | **0.781** | **37.4%** |
| 7 | global_density | 0.6865 | 0.6312 | 0.719 | 0.543 | 58.8% |
| 8 | focal_full | 0.7179 | 0.6195 | 0.348 | 0.891 | 22.8% |
| 9 | core_full | 0.7159 | 0.6012 | 0.284 | 0.918 | 18.3% |
| 10 | core_density | 0.7133 | 0.6135 | 0.321 | 0.906 | 20.8% |

The selected model improved reported development AUROC by 0.0191 over the
GC-only baseline. These comparisons do not establish statistically significant
differences between nearby scores. Hidden test performance is unknown.

## Verification

- Final `python3 check.py`: **CHECK OK**, 58 filters, widths 1-24, matching
  the SHA-256 prefix from development evaluation 6.
- `python3 run.py synthetic_checks.py`: all ten candidate designs passed
  structural bounds, finite-score, reverse-complement invariance, all-N
  negative-score, and deterministic-build checks.
- `build()` uses only NumPy and constants. It reads no files, accesses no
  network, starts no processes, and uses no random state.
