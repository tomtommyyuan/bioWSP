# Hand-written H3K36me3 detector

The final model is `weights.py`, with `MODEL = "gc_gene_body"`. It is the
best of ten manually specified candidates on the allowed dev evaluations:
**AUROC 0.7602**, **accuracy 0.6955**, sensitivity 0.705, specificity 0.686,
and 50.8% predicted positive. The restored file has the same reported SHA-256
prefix, `be79e3daca97`, as evaluation 7. No hidden-test results were available.

## Model and biological rationale

H3K36me3 is associated with transcriptional elongation and active gene bodies.
DNA sequence cannot directly establish this cell-specific chromatin state, but
gene-associated composition and splice signals can supply useful priors.
The selected model uses 22 filters, with widths from 1 to 16:

| Feature | Filters | Pool | Output coefficient | Rationale |
| --- | ---: | --- | ---: | --- |
| GC fraction | 1 | Mean | +10 | GC-rich sequence is a useful proxy for gene-rich, transcriptionally active genomic regions. |
| Splice donor `MAGGTRAGT`, both strands | 2 | Max | +0.4 each | A near-consensus donor provides weak evidence for a gene body. |
| Splice acceptor `YYYYYYYYNCAG`, both strands | 2 | Max | +0.2 each | A pyrimidine tract followed by an acceptor provides complementary gene-structure evidence. |
| CpG frequency | 1 | Mean | +20 | CpG enrichment can indicate gene-associated sequence, although it also occurs at promoters. |
| Homopolymer and alternating dinucleotide tracts | 16 | Mean | -6 each | Discount low-complexity sequence whose GC content alone could be misleading. |

Here `M = A/C`, `R = A/G`, `Y = C/T`, and motif `N` accepts any known base.
An unknown input base remains an all-zero row and earns no match credit.
Each splice filter scores 1 for a full match, 0.5 for one mismatch, and 0
for two or more mismatches. Each repeat filter has width 16 and activation
`max((matches - 12) / 4, 0)`. The repeat set comprises four homopolymers and
both phases of each of the six unordered dinucleotide pairs.

With `g` the GC fraction, `c` the CpG frequency, `d` and `a` the paired splice
scores, and `r` the repeat activations, the final score is

```text
10 * (g - 0.45) + 20 * (c - 0.015)
    + 0.4 * (d_forward + d_reverse)
    + 0.2 * (a_forward + a_reverse)
    - 6 * sum(r)
```

The 45% GC and 1.5% CpG centers are hand-chosen composition priors, not fitted
thresholds. The coefficient scales make composition the main signal, splice
matches supporting evidence, and sustained repeats a discount. Logit 0 is
zero; logit 1 is this score, with intercept -4.8. All selected filters pool
over their complete valid positions. Reverse-complement pairs have equal
coefficients, so the score is invariant to genomic strand.

Every parameter is a literal constant or a deterministic expansion of these
motifs and rules. `build()` uses NumPy and performs no file access, network
access, process creation, random sampling, optimization, or fitting. Dev
metrics were used to select among hand-written hypotheses; no examples or
labels were inspected. The small improvement over GC alone should not be
treated as a guaranteed improvement on chromosomes 20 and 21.

## All dev evaluations

All evaluations used 4,000 windows. Accuracy, sensitivity, specificity, and
predicted-positive share use the specified decision rule `score > 0`.

| Call | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | GC alone | 0.7550 | 0.6773 | 0.572 | 0.781 | 39.5% |
| 2 | GC with CpG penalty | 0.7487 | 0.6785 | 0.603 | 0.754 | 42.4% |
| 3 | GC with simple-repeat penalty | 0.7554 | 0.6755 | 0.559 | 0.791 | 38.3% |
| 4 | GC with local enrichment capped near 50% | 0.7488 | 0.6338 | 0.376 | 0.889 | 24.3% |
| 5 | GC with CpG enrichment | 0.7560 | 0.6735 | 0.552 | 0.794 | 37.8% |
| 6 | GC with splice motifs | 0.7577 | 0.6950 | 0.764 | 0.627 | 56.8% |
| **7** | **GC + CpG + splice motifs - simple repeats (selected)** | **0.7602** | **0.6955** | **0.705** | **0.686** | **50.8%** |
| 8 | Candidate 7 with Alu penalty | 0.7473 | 0.6723 | 0.599 | 0.745 | 42.6% |
| 9 | Candidate 7 with Alu enrichment | 0.7591 | 0.6937 | 0.764 | 0.624 | 56.9% |
| 10 | Candidate 7 with extra central GC weight | 0.7415 | 0.6833 | 0.684 | 0.683 | 50.0% |

The negative CpG hypothesis distinguished methylated gene bodies from CpG-rich
promoters, but did not improve ranking. Capping local GC and emphasizing the
central 500 bases also lost useful information. Neither sign of Alu evidence
improved the combined model, so those features were omitted.

For reproducibility of the alternatives: candidate 2 used a CpG coefficient
of -20, centered at 0.015; candidate 4 subtracted 10 times the mean of
`relu(local_32bp_GC_fraction - 0.5)` from candidate 1. Candidates 8 and 9
added both orientations of six Alu motifs, with coefficients -0.15 and +0.15,
respectively. Their max-pooled activation was
`max((matches - (motif_width - 3)) / 3, 0)`, using these motifs:

```text
GGCCGGGCGCGGTGGC  CTGTAATCCCAGCACT  GGAGGCCGAGGCGGGC
CTGTAATCCCAGCTAC  GGAGGCTGAGGCAGGA  CTCCAGCCTGGGCGAC
```

Candidate 10 replaced the GC term `10 * whole_window_GC` with
`5 * whole_window_GC + 5 * central_500bp_GC`, retaining the same intercept.
The other components used the same hand-written constants as the final model.
Exactly ten dev evaluations were used; none failed before scoring.

## Verification

- `python3 check.py` passed for the restored final file: 22 filters, widths
  1–16, reported SHA-256 prefix `be79e3daca97`.
- `python3 run.py verify_model.py` passed: deterministic construction, finite
  scores, a negative score for all unknown bases, and reverse-complement
  invariance on eleven synthetic inputs. The largest strand difference was
  approximately 8.9e-16. It does not fit any parameters.
