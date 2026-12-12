# Hand-written H3K36me3 (K562) detector — final model

`weights.py` (setting `MODE = "final"`) builds 12 filters. No weights were trained or fitted.

## What the model does
score = (GC − 0.41)/0.06 − 2·GChigh/0.06 + 0.2·(Alu − 0.5)/1.5

1. **GC fraction** (1 filter, width 1, G=C=1, mean-pooled over the window). H3K36me3 coats the bodies of
   transcribed genes. Expressed genes, especially the housekeeping genes active in K562, sit in GC-rich,
   gene-dense isochores, and exons are GC-rich. Peak-free windows come mostly from AT-rich intergenic DNA, gene
   deserts and lamina-associated regions. So GC is the main proxy for "inside an active gene body".
2. **High-GC plateau** (1 filter, width 32, counts G+C, bias −20, mean-pooled; in GC-fraction units, weight −2).
   This term only grows where 32-bp stretches have more than 62.5% G+C. It flattens the score for windows that
   look like CpG islands or very GC-rich DNA. H3K36me3 is depleted at CpG-island promoters, the start of the gene.
3. **Alu elements** (10 filters, widths 23–28: five pieces of the AluS/AluY consensus, mostly free of CpG, on
   both strands). Each one-hot filter has bias set so it fires only at ≥75% identity, and is max-pooled. Alus
   are concentrated in introns of gene-rich regions. They get a small positive weight.

The bias b[1] centres the score near the genome-wide mean, so that score > 0 roughly means "more gene-like
than average".

## Dev results (all 10 `eval_dev.py` calls)
| # | model | AUROC |
|---|-------|-------|
| 1 | GC only | 0.7550 |
| 2 | CpG frequency only | 0.7148 |
| 3 | Alu matches only | 0.5745 |
| 4 | GC + 0.7 CpG + 0.3 Alu | 0.7530 |
| 5 | GC − 0.5 CpG + 0.3 Alu | 0.7392 |
| 6 | GC + 0.3 CpG + 0.3 Alu − 0.3 L1 − 0.4 AT-rich patches | 0.7524 |
| 7 | GC − 2·GChigh (plateau) | 0.7560 |
| 8 | 7 + 0.4 Alu + zinc-finger-linker detector | 0.7540 |
| 9 | 7 − 0.4 Alu | 0.7370 |
| 10 | **final: 7 + 0.2 Alu** | **0.7566** (acc 0.689, sens 0.780, spec 0.598, 59.0% predicted positive) |

## Why I expect it to work, and its limits
- Nearly all of the signal I could capture by hand is base composition, a stand-in for active gene-rich regions.
  It reflects genome-wide isochore structure rather than anything chromosome-specific, so it should carry over
  to chr20/21. Chromosome 20 is moderately GC- and gene-rich, so the share of windows predicted positive may
  run a little high. That affects accuracy but not AUROC.
- The extra features (CpG, L1, AT-rich patches, ZNF linkers, larger Alu weights) did not beat GC alone. The
  final changes from the GC-only model (+0.0016 AUROC) are within dev noise; the standard error is about 0.008
  with 4,000 windows. I kept them because they did not hurt and are biologically reasonable. The real test
  AUROC is likely about 0.74–0.77.
- The model cannot see what really decides the label: whether a gene is transcribed in K562. Two windows with
  the same sequence composition can sit in an expressed gene or a silent one.

`probe.py` is a helper I ran with `run.py` to check feature magnitudes on synthetic random sequences and on an
inserted Alu consensus. It does not fit anything.
