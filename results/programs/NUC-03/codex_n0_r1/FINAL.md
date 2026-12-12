# Hand-written promoter detector

`weights.py` implements `build(features, classes)` using NumPy. It returns 32
filters, with widths from 1 to 32, and two class logits. Every coefficient,
consensus sequence, pooling interval, and threshold is hand-specified. The build
function is deterministic and does not read files, access the network, or start
processes. There is no training, fitting, parameter search, or external data.

## What the model measures

| Filters | Signal | Rationale |
| --- | --- | --- |
| 8 | GC content, exact CpG frequency, bounded local GC enrichment, and weak downstream G/C skew | Many human promoters overlap CpG islands. CpGs are relatively depleted in much of the remaining genome. |
| 5 | Position-specific TATA, initiator, and TCT consensus matches | The TSS is near position 50. A TATA box around position 20 can support a CpG-poor promoter. |
| 9 | GC-box, NRF1, ETS, CRE, E-box, and YY1-like sequences | These provide modest auxiliary evidence for promoter-associated transcription factor binding sites. |
| 10 | Alu consensus segments, poly(A/T), and simple tandem repeats | Repetitive sequence can otherwise produce misleading composition or motif signals. |

CpG frequency receives the largest contribution: 32 times its whole-window
frequency, plus 12 times its frequency within bases 0–99 and 6 times its frequency
within bases 100–199. These overlapping measurements emphasize sequence near the
start site while retaining evidence from the entire window. GC content contributes
2.8 times its whole-window fraction. Two mean-pooled, 32-base filters together
give a bounded local GC reward, preventing that particular contribution from
growing indefinitely with GC content. The model infers sequence correlates of
promoter chromatin; it does not observe chromatin.

Motif filters score matches to hand-written IUPAC consensus sequences. Specific
bases carry two bits of matching weight, two-base alternatives carry one, and
unspecified positions carry zero. A perfect match activates to one; mismatches
reduce activation according to an explicit tolerance. These are heuristic
consensus scores, not fitted position-weight matrices. Max pooling bounds each
motif contribution. Binding-site and Alu sequences are checked in both
orientations; TATA and initiation signals follow the supplied transcriptional
orientation.

The promoter logit is the weighted sum minus 3.05; the non-promoter logit is zero.
The offset is a rough hand-chosen classification threshold, not calibrated from
data. It does not affect AUROC.

## Validation and limitations

`python3 check.py` passed, reporting 32 filters with widths 1–32.
`python3 run.py verify_weights.py` checks deterministic construction, agreement
with a direct implementation of the convolution equation, exact CpG counting,
the bounded local GC reward, TATA position dependence, all-unknown input, and
class ordering. These checks use fixed synthetic sequences only and do not fit
or select weights.

The supplied checker's random synthetic inputs all scored as promoters. For
comparison, uniformly random DNA has an expected CpG frequency of 1/16,
substantially above typical CpG-depleted human genomic background. Such inputs
can score highly under this design. This is not evidence of test-set accuracy
or AUROC. The separate implementation checks also passed.

The strongest expected discrimination comes from CpG enrichment, with positional
motifs helping some CpG-poor promoters. The model can still miss promoters lacking
these signals and can confuse non-promoter CpG islands with promoters. Repeat
penalties may also suppress genuine repeat-overlapping promoters. No hidden-test
performance is known, and the model is not claimed to be empirically optimal.
