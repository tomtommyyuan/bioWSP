# Final model

`weights.py` contains a deterministic, hand-written three-filter model using
NumPy. No weights were trained or numerically fitted, and no genomic examples
were inspected. Dev metrics were used to compare manually specified biological
hypotheses. The final model is the design from scored evaluation 9.

## Features and rationale

1. **CpG density:** a width-2 convolution with weights for C followed by G and
   bias -1 detects exact CpGs. Whole-window mean pooling gives the fraction of
   the 999 adjacent base pairs that are CpGs. Its output coefficient is 40.
   H3K4me3 commonly marks active promoters, many of which overlap CpG islands.
   CpGs are depleted in much of the methylated human genome, making their
   abundance a useful sequence prior for promoter-associated chromatin.
2. **Alu repeat evidence, both strands:** two width-31, max-pooled filters
   recognize `GCCTGTAATCCCAGCACTTTGGGAGGCCGAG` and its reverse complement.
   Each matching base contributes 1/5, with bias -26/5. A perfect match gives
   activation 1; up to four substitutions give a smaller positive activation.
   Each filter has output coefficient -0.5. Alu elements can contribute CpGs
   without indicating an active promoter, so this provides a modest penalty.

The negative-class logit is zero. The positive-class logit, and thus the score,
is:

`40 * CpG_fraction - 0.5 * Alu_forward - 0.5 * Alu_reverse - 1`.

The intercept corresponds to a permissive 2.5% CpG threshold before repeat
penalties. It is a hand-set decision threshold, not a calibrated probability.
All filters scan the whole window. The model is invariant to reverse
complementation, appropriate because gene orientation is not supplied. Class
indices are obtained from the provided class names. The build function performs
no file access, networking, process creation, or random sampling.

## Dev evaluations

All results below are the evaluator's reported values on 4,000 windows.
Accuracy, sensitivity, specificity, and predicted-positive share use score > 0.

| Evaluation | Hand-written design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Whole-window GC + CpG density | 0.8608 | 0.7143 | 0.455 | 0.974 | 24.1% |
| 2 | Extra emphasis on central 500 bases | 0.8481 | 0.7630 | 0.603 | 0.923 | 34.0% |
| 3 | GC + CpG + local GC richness | 0.8610 | 0.7498 | 0.555 | 0.944 | 30.6% |
| 4 | Design 3 plus general promoter motifs | 0.8557 | 0.7408 | 0.527 | 0.954 | 28.7% |
| 5 | CpG density alone | 0.8670 | 0.7540 | 0.554 | 0.954 | 30.0% |
| 6 | CpG density minus a GpC background term | 0.8364 | 0.7340 | 0.498 | 0.970 | 26.4% |
| 7 | CpG density plus nearby CpG pairs | 0.8670 | 0.7580 | 0.566 | 0.950 | 30.8% |
| 8 | CpG density plus GC context around CpGs | 0.8670 | 0.7628 | 0.592 | 0.934 | 32.9% |
| **9** | **CpG density minus Alu evidence; selected** | **0.8682** | **0.7442** | **0.522** | **0.967** | **27.8%** |
| 10 | Design 9 plus a tandem-CG-repeat penalty | 0.8681 | 0.7435 | 0.520 | 0.967 | 27.7% |

There were exactly 10 scored evaluations. One additional invocation failed
before scoring because of a syntax error in the experimental repeat filter;
the evaluator explicitly reported that it was not counted. The error was fixed
and the check passed before evaluation 10. The repeat filter was subsequently
removed to restore the selected model.

The improvement over CpG density alone is small (0.0012 AUROC) and has not been
established as statistically significant. Hidden-test performance is unknown.
The model has no direct measurement of methylation, expression, or chromatin,
and its sequence priors cannot establish whether a promoter is active in K562.
At the chosen threshold it favors specificity over sensitivity.

## Validation

`python3 check.py` passed for the selected model: 3 filters, widths 2–31,
SHA-256 prefix `7d3bb036909b`, matching evaluation 9. Additional synthetic
checks in `verify.py`, run with `python3 run.py verify.py`, also passed, covering determinism,
finite outputs, exact CpG detection, the Alu penalty, reverse-complement
invariance, unknown bases, and reversed class ordering. These checks use no
biological data and perform no fitting.
