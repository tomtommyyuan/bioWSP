The final model is in `weights.py`. It uses 29 manually specified convolutional
filters, with widths from 1 to 32. The selected model is evaluation 10, with
`weights.py` SHA-256 prefix `2c9bb3c4226d`.

On the 4,000-window dev set, it achieved **AUROC 0.9328**, accuracy **0.8628**,
sensitivity **0.818**, specificity **0.908**, and **45.5%** predicted positive.
These are dev results; the hidden test set was not accessed or evaluated.

The model combines the following sequence evidence:

- Global GC content and CpG frequency, with additional weight on the first
  100 bases. Both possible annotated TSS positions, 49 and 10, lie in this
  interval. Many human TATA-less promoters overlap CpG islands, making GC
  enrichment and retained CpGs useful evidence.
- Mean and maximum GC enrichment in 32-base windows. Negative coefficients
  above 62.5% local GC reduce the extra contribution of very GC-rich tracts,
  which can also occur in nonpromoter sequence.
- Weak motif evidence for SP1-like GC boxes, CCAAT, ETS, CREB, E-box and NRF1
  sites. Nonpalindromic motifs are represented in both orientations.
- Position-specific initiator and alternative TCT motifs. The YR boundary
  is tested at forward-strand starts 48 and 10; CA at 48 and its reverse
  complement TG at 10 provide additional evidence. Longer initiator motifs
  place the initiation base exactly at position 49 or 10, respectively.
- A weak negative contribution from global CpA and TpG frequencies. These
  dinucleotides can arise through methylated-CpG deamination, so their
  abundance provides counterevidence to CpG retention. This is a sequence
  proxy, not a measurement of methylation or chromatin.

All coefficients and thresholds are explicit hand-written constants. The
positive-class intercept is -3.6, unchanged across all evaluations; the
negative-class logit is zero. The output is an uncalibrated ranking score.
`build()` uses numpy, is deterministic, and performs no file access, network
access, process execution, or training. Dev feedback was used to select
among manually specified designs; no optimization, gradients, regression,
or fitting on synthetic examples was used.

All 10 permitted dev evaluations were used. Values below retain the precision
reported by the evaluator. Each row describes its change from the indicated
earlier design.

| Eval | Hand-written design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | GC/CpG baseline, weak TF motifs, initiators with position tolerance | 0.9149 | 0.8230 | 0.668 | 0.978 | 34.4% |
| 2 | 1 + clustered CpG pairs and maximum core GC enrichment | 0.9149 | 0.8303 | 0.691 | 0.970 | 36.0% |
| 3 | 2 without CpG pairs; more GC and less CpG weight | 0.9155 | 0.8442 | 0.809 | 0.879 | 46.5% |
| 4 | 3 with stronger emphasis on the first 100 bases | 0.9178 | 0.8440 | 0.823 | 0.865 | 47.9% |
| 5 | 4 + exact TSS-boundary YR and CA/TG motifs | 0.9291 | 0.8435 | 0.886 | 0.801 | 54.2% |
| 6 | 5 with precisely positioned longer initiators and TCT motifs | 0.9312 | 0.8462 | 0.888 | 0.804 | 54.1% |
| 7 | 6 + additional TF motifs and GC-box density | 0.9304 | 0.8273 | 0.904 | 0.750 | 57.6% |
| 8 | 6 + negative CpA/TpG frequency contributions | 0.9321 | 0.8632 | 0.825 | 0.901 | 46.2% |
| 9 | 8 with a 64-base core instead of 100 bases | 0.9281 | 0.8578 | 0.820 | 0.896 | 46.2% |
| 10 | 8 + diminishing contributions from very GC-rich tracts; final model | **0.9328** | **0.8628** | **0.818** | **0.908** | **45.5%** |

Final validation passed:

- `python3 check.py`: valid shapes, values, pooling bounds and synthetic
  execution; 29 filters, widths 1–32.
- `python3 run.py verify_model.py`: deterministic construction, correct
  plus/minus initiation coordinates, higher response to increased CpG
  density at equal GC content, and finite scores for all-N and homogeneous
  synthetic sequences. These checks contain no fitting or real sequence data.

The main limitation is reliance on sequence signatures of CpG-island
promoters. CpG-poor promoters and GC-rich nonpromoter regions can remain
difficult, and small dev differences need not persist on held-out chromosomes.
