# Final enhancer detector

`weights.py` selects the manually specified `gc_repeat_extended` design. It
uses 32 convolutional filters, with widths from 1 to 32 bases, and returns the
required `filters`, `V`, and `b` dictionary from `build(features, classes)`.

## Model and rationale

Two mean-pooled filters measure the GC fraction across the full 400-base
window and across its central 200 bases. Each contributes four times its GC
fraction to the enhancer score. GC enrichment is a broad sequence correlate
of regulatory DNA; the central feature emphasizes the likely element location.

The remaining 30 filters penalize recognizable repeats:

- Eight filters recognize four approximately 30-base Alu consensus fragments
  and their reverse complements. A perfect match contributes -0.8 per filter;
  matches with up to five substitutions receive smaller penalties.
- Eight filters recognize four additional Alu fragments and their reverse
  complements. A perfect match contributes -0.4 per filter, with smaller
  penalties for up to four substitutions.
- Fourteen filters recognize long homopolymers and periodic sequences derived
  from A, C, CA, GA, CAG, CCG, CG, and AT, including distinct reverse complements.
  Perfect matches contribute -0.6 per filter, with smaller penalties for up to
  two substitutions.

Repeat filters use maximum pooling over the full window. These penalties
reduce the score of repetitive sequences whose GC content could otherwise
suggest regulatory activity. All repeat weights are binary consensus matches;
the ReLU biases specify the allowed mismatch counts. Repeat-derived enhancers
can consequently receive undeserved penalties, which is a limitation of this
heuristic.

The final score is the sum of these contributions minus 3.36, a manually chosen
reference corresponding to 42% GC in the absence of repeat matches. The
`no_enhancer` logit is zero. The model is invariant to reverse complementation
and uses the supplied class names to assign its output rows.

All numerical parameters were authored manually. Development evaluations were
used to select among fixed biological designs, without parameter fitting,
optimization, training, or access to individual development examples. Explicit
CpG and transcription-factor motif terms were explored but did not improve on
the selected GC-and-repeat model. Earlier alternatives remain in the source for
auditability; `DESIGN` fixes the final choice.

## Development results

All evaluations used the same 4,000-window development set. The selected model
is evaluation 9, with **AUROC 0.7264**.

| Evaluation | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | composition | 0.6897 | 0.5810 | 0.260 | 0.902 | 17.9% |
| 2 | motifs | 0.6824 | 0.5413 | 0.106 | 0.977 | 6.5% |
| 3 | repeats | 0.6966 | 0.5403 | 0.099 | 0.981 | 5.9% |
| 4 | cpg | 0.6464 | 0.5240 | 0.062 | 0.986 | 3.8% |
| 5 | gc | 0.7159 | 0.5880 | 0.244 | 0.932 | 15.6% |
| 6 | gc_counts | 0.7144 | 0.5487 | 0.124 | 0.973 | 7.5% |
| 7 | gc_repeats | 0.7224 | 0.6603 | 0.571 | 0.750 | 41.0% |
| 8 | gc_local | 0.7165 | 0.6525 | 0.577 | 0.728 | 42.5% |
| **9** | **gc_repeat_extended** | **0.7264** | **0.6633** | **0.530** | **0.796** | **36.7%** |
| 10 | gc_uniform_repeat_extended | 0.7242 | 0.6623 | 0.509 | 0.815 | 34.7% |

Exactly ten development scoring calls were used. These are development results
used for model selection; hidden-test performance has not been measured.

## Validation

- `python3 check.py` validates the final model's shapes, values, and synthetic
  inference.
- `python3 run.py verify_model.py` checks the manually specified designs for
  filter limits, deterministic construction, reverse-complement invariance,
  finite scores on unknown bases, and correct behavior with reversed class order.
- `build()` uses NumPy and deterministic constants, with no file access,
  network access, process creation, or random sampling.
