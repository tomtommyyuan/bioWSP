# Hand-written H3K36me3 (K562) detector

## What the model does
23 hand-set filters. score = logit[H3K36me3] − logit[no_H3K36me3] is a weighted sum of:

| Filter(s) | Pooling | Weight | Why |
|---|---|---|---|
| G/C indicator (w=1) | mean → GC fraction | +10 | H3K36me3 covers bodies of transcribed genes, and genes sit in GC-rich isochores. Gene deserts and heterochromatin are AT-rich. |
| CpG dinucleotide (w=2) | mean → CpG density | +15 | Gene bodies of active genes keep more CpG than intergenic DNA, and gene-body methylation tracks H3K36me3. |
| ≥24/32 G/C (w=32) | mean | −3 | Patches that look like CpG islands or promoters. TSSs have little H3K36me3, so this reduces the GC reward for windows dominated by CGIs. |
| 6 Alu consensus 20-mers × 2 strands, ≤4 mismatches | max | +0.15 each | SINEs/Alus are enriched in gene-rich, open, intronic DNA. |
| 4 L1 3′-end 20-mers × 2 strands, ≤4 mismatches | max | −0.15 each | LINEs are enriched in AT-rich, gene-poor regions. |

Bias: −(10·0.44 + 15·0.009). This puts the decision threshold near 44% GC with genome-typical CpG density, so that about half of the windows should be called positive.

The model reads both strands for every motif and pools over the whole window, because genes can lie on either strand.

## Why I expect it to work
The negatives are random genomic windows with no peak, and many of them are intergenic, AT-rich, L1-dense regions. The positives lie inside expressed genes, which have more GC, more CpG and more Alu. Of these signals, GC content is known to be the strongest single sequence predictor of gene-body and active-chromatin marks, and the other features add smaller, roughly independent evidence. I expect an AUROC clearly above 0.5, perhaps around 0.65–0.75. The exact cut-off is a guess, so accuracy and the share predicted positive may be off even if the ranking is good.

## Checks
- `python3 check.py` passes: 23 filters, widths 1–32.
- In `test_model.py`, run via `run.py`, the score rises with GC on random sequences. Inserting Alu fragments raises the score and inserting L1 fragments lowers it.
- No data was seen, and no weights were fit.
