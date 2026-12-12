# Hand-written promoter detector

`weights.py` builds a one-layer CNN with 17 filters. All weights are hand-set constants and nothing was fitted.
`score = logits[1] - logits[0]` (logits[0] is always 0). A positive score means `promoter`.

## Features (filter -> pooled value -> weight in V[1])
1. **CpG density** (main signal). A width-2 filter `C,G` with bias -1 is exactly 1 at every CG dinucleotide.
   - Its mean over the whole window has weight 45.
   - A second copy averaged over positions 0-200 (about -50..+150 around the TSS, where CpG islands are densest) has weight 15.
   - Bulk human DNA has about 1% CpG because of CpG depletion. CpG-island promoters, roughly 60-70% of human promoters, have about 6-9%.
2. **G+C content**: mean of a width-1 `S` filter, weight 4. Promoters are about 0.6 GC and the genome about 0.41. The weight is kept small so that GC-rich but CpG-poor isochores don't count as promoters.
3. **TATA box** `TATAWAWR`: scored +1 per match and -1 per mismatch, firing at 7 or more matches out of 8. Max-pooled only over positions 12-32, which is about -30 from the TSS at ~50. Weight 0.4.
4. **Initiator** `YYANWYY`: max-pooled over starts 40-58, so the A sits at the TSS. Weight 0.25.
5. **Sp1 GC box** `GGGGCGGGG` on both strands, in the first 200 bp. Weight 0.15 each.
6. **Alu repeats** (negative evidence): four conserved Alu 24-mers on both strands, firing at 18 or more matches out of 24. Weight -0.2 each.
   - Alus make up about 10% of the genome and are GC/CpG-rich, so they are the main source of false CpG signal in random windows.
   - They are rare at TSSs.
7. **A/T homopolymer runs** (10 or more): weight -0.3 each. These are typical of repeat tails and intergenic background.

The bias is -4. It puts the decision threshold between typical background (CpG ~0.01, GC ~0.41) and typical CpG-island promoters.

## Why I expect it to work
Most of the separation comes from CpG-island status, which on its own is known to distinguish promoters from random genomic windows well. The motif features with positional constraints (TATA at -30, Inr at the TSS) add a little signal for the CpG-poor promoters. The Alu and poly-A terms remove the most common GC/CpG-rich false positives.

## Sanity check (synthetic sequences only, `sanity.py`; no real data)
Mean scores:

| Synthetic window | Mean score |
|---|---|
| Genome-like | about -1.7 |
| AT-rich | about -2.1 |
| GC-rich isochore | about -0.9 |
| Non-CGI-like promoter | about -0.8 |
| CGI promoter | about +3.2 |
| Strong CGI | about +5.5 |
| Window with a full Alu | about -1.9 |

## Expected weakness
CpG-poor (non-CGI, often tissue-specific) promoters will mostly score like background, which lowers sensitivity. Also, if the negatives were built to match promoter base composition (as in some older versions of this benchmark), the composition features would lose most of their power.
