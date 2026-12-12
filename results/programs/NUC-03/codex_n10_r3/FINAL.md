# Hand-written human promoter detector

The final model is `weights.py`, development evaluation 10, SHA-256 prefix
`5fd7315adaf2`. It has **39 filters**, with widths **1–24**, and passed
`python3 check.py`. Its development AUROC is **0.9152** on 4,000 windows.

## Model and rationale

`build(features, classes)` returns the required NumPy filter weights, pooling
specifications, output matrix, and intercepts. It is deterministic and performs
no file access, network access, or process creation. All parameters are manually
specified constants or deterministic expansions of consensus sequences. No
optimizer, regression, gradient updates, or training data were used. Development
scores were used to compare the manually designed variants listed below.

The score combines these sequence features:

- **GC and CpG composition:** mean-pooled single-base and exact dinucleotide
  detectors measure composition throughout the window and near the TSS. Many
  human promoters overlap GC-rich CpG islands, where CpG depletion is weaker
  than elsewhere in the genome. The CpG filter uses two base matches and a bias
  of −1, so its ReLU activation is one only for an exact CG pair.
- **Spatial composition and strand:** differences between proximal and distal
  GC/CpG densities provide a weak preference for enrichment near initiation.
  Downstream G-minus-C composition adds an orientation-dependent signal.
- **Promoter motifs:** max-pooled consensus filters recognize TATA boxes near
  position 20, initiator motifs near position 50, and proximal SP1-like GC
  boxes, ETS, NRF1, CRE, and CCAAT sites. Short motifs require exact matches;
  longer motifs allow one mismatch. Binding-site orientation is included where
  appropriate. These features supplement composition for heterogeneous promoter
  classes, including TATA-containing promoters.
- **Downstream features:** a sense-strand splice-donor consensus provides
  evidence for a first-exon boundary. Four fixed G-tract layouts with short
  loops provide weak evidence associated with G-quadruplex-compatible sequence.
- **Repeat corrections:** six conserved Alu fragments, each searched in both
  orientations, penalize GC-rich repeats that might otherwise resemble promoter
  islands. Long A-rich and T-rich tracts receive small penalties. These are
  approximate repeat detectors, not comprehensive repeat annotations.

Class 0 has a zero logit. Class 1 has the weighted feature sum and an intercept
of −6.8. Thus the score is directly the promoter logit; positive scores predict
`promoter`. The coefficients are heuristic evidence weights, not calibrated
probabilities. The intercept affects thresholded metrics but not AUROC.

## Development evaluations

All 10 permitted scoring calls were used. The table reproduces the reported
precision; sensitivity and specificity are fractions, while predicted positive
is a percentage. Every evaluated model passed `python3 check.py` first.

| Call | Variant | Filters | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GC/CpG composition baseline | 4 | 0.8962 | 0.8245 | 0.765 | 0.885 | 44.1% |
| 2 | 1 + promoter motifs | 14 | 0.8989 | 0.8257 | 0.783 | 0.869 | 45.9% |
| 3 | 2 + two Alu fragments in both orientations and four low-complexity penalties | 22 | 0.9081 | 0.8430 | 0.773 | 0.914 | 43.1% |
| 4 | 3 + spatial composition contrasts and downstream G skew | 28 | 0.9093 | 0.8383 | 0.779 | 0.898 | 44.2% |
| 5 | 4 + GpC composition control; intercept −6.2 | 29 | 0.9088 | 0.8383 | 0.767 | 0.910 | 43.0% |
| 6 | 4 + four further Alu fragments in both orientations | 36 | 0.9128 | 0.8407 | 0.777 | 0.905 | 43.8% |
| 7 | 6 + downstream splice donor and four G-tract layouts | 41 | 0.9151 | 0.8442 | 0.787 | 0.902 | 44.4% |
| 8 | 7 + extra exact-TATA evidence and TCT initiator | 43 | 0.9149 | 0.8440 | 0.790 | 0.899 | 44.7% |
| 9 | 7 with spatial composition contrasts removed; G skew retained | 37 | 0.9141 | 0.8440 | 0.782 | 0.907 | 43.9% |
| 10 | 7 with G-rich and C-rich low-complexity penalties removed; final | 39 | **0.9152** | **0.8440** | **0.788** | **0.900** | **44.5%** |

The final model has the largest reported development AUROC. Its 0.0001 advantage
over variant 7 is too small to establish a meaningful performance difference;
it also uses two fewer filters. No hidden test sequences or results were
accessed. Development performance is not a guarantee of test performance.

## Limits

This is a sequence-only heuristic. It does not measure chromatin accessibility,
methylation, nucleosome occupancy, transcription-factor binding, or expression.
It may miss atypical, low-CpG, or inaccurately positioned promoters and may
penalize genuine promoters that overlap Alu sequence. G-tract matches do not
establish that a quadruplex forms. Pooling intervals assume the supplied strand
orientation and a TSS near position 50.
