# Hand-written H3K36me3 (K562) detector — final model

## What the model does
`weights.py` builds a one-layer CNN with 64 hand-set filters. Its score is
`logit[1] - logit[0] = sum_k V[1,k] * p_k - 0.44` (with `V[0] = 0`), and it uses these features:

| feature | filters | pooling | weight | rationale |
|---|---|---|---|---|
| G+C fraction | 1 (w=1, C=G=1) | mean | +1.0 | H3K36me3 covers the bodies of transcribed genes. Active genes sit in GC-rich, gene-dense isochores; gene deserts and lamina-associated regions are AT-rich. |
| CpG density | 1 (w=2, fires only on "CG") | mean | +1.0 | Small extra signal for gene-dense, exon-containing sequence. |
| Alu elements | 16 (8 conserved 20-mers × 2 strands, ≤6 mismatches) | max | +0.0006 per match unit | Alus are concentrated in gene-rich, transcribed regions. |
| L1 (LINE-1) | 30 (15 20-mers from the 3' end of ORF2 and the 3' UTR × 2 strands, ≤6 mismatches) | max | −0.0012 per match unit | L1s are concentrated in gene-poor, AT-rich heterochromatin. |
| C2H2 zinc-finger linker | 2 (degenerate 26-mer for HTGEKPYKC, both strands, ≤4 mismatches) | max | +0.03 per match unit | KZFP 3' exons are a well-known H3K36me3 (+H3K9me3) target. |

The score depends on both strands equally because every motif filter has a reverse-complement partner and the
composition filters are symmetric under reverse complement. The bias (−0.44) is set near the GC level that separates
the classes, so about half of the windows are predicted positive.

## Why I expect it to work
H3K36me3 is deposited during transcription elongation, so a sequence-only model can mostly tell "likely inside an
active gene" from "intergenic / gene desert". Local base composition and repeat type are the strongest
sequence-only proxies for that. GC content carries most of the signal. Alu (positive) and L1 (negative) add a little
on top of it. Strand-asymmetry signals inside genes cannot be used, because this architecture cannot compute the
absolute value of a skew summed over the whole window.

## Dev results (4,000 windows; 8 of 10 evals used)
| # | model | AUROC |
|---|---|---|
| 1 | GC only | 0.7550 |
| 2 | GC + Alu (+0.0015) | 0.7532 |
| 3 | GC − 2·CpG | 0.7487 |
| 4 | GC + 2·CpG − Alu | 0.7371 |
| 5 | GC − Alu (0.0015) | 0.7268 |
| 6 | GC + small Alu + CpG + ZNF | 0.7573 |
| 7 | #6 + L1 (−0.0007, 14 k-mers) | 0.7587 |
| 8 | **final**: #6 + L1 (−0.0012, 15 k-mers) | **0.7597** |

Final dev metrics: AUROC 0.7597, accuracy 0.699, sensitivity 0.718, specificity 0.681, 51.7% predicted positive.

Notes: GC content alone gets almost all of the result. The repeat and motif additions improve it by only about
0.005, which is within dev-set noise. I picked the small Alu weight between the results of runs 2 and 5. The L1
k-mers come from my memory of the L1 consensus and are not verified. If they are wrong, they simply never fire. I
expect test AUROC in the 0.74–0.77 range.
