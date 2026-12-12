# Hand-written enhancer detector — final model

`weights.py` builds a 55-filter one-layer CNN. All weights are hand-set constants (or derived by fixed rules from
IUPAC motif strings and repeat consensus sequences). Nothing was fitted. The score is
`logits[1] - logits[0]` = a weighted sum of pooled filter outputs plus an intercept.

## Components

1. **Base composition (strongest signal).** Enhancers (DNase/H3K27ac-marked ELS cCREs) are GC-richer and CpG-richer
   than bulk genome.
   - GC fraction: a width-1 filter with mean pooling, over the whole window (+10 per unit) and the central 200 bp
     (+10).
   - CpG count: a width-2 C→G detector with mean pooling, over the whole window and the centre (+0.03 per CpG each).
2. **Transcription-factor motifs (both strands).** Each filter counts exact matches of an IUPAC consensus
   (+1 per allowed base, bias −(n−1), mean pooling), weighted by a per-occurrence log-odds guess × 3.
   - Motifs: AP-1, CRE, ETS, SP/KLF GC-box, KLF CACCC box, CTCF, NRF1, NF-Y, E-box, C/EBP, TEAD, RUNX, HNF1,
     HNF4/DR1, NF-κB, YY1, MEF2, GRHL, EGR1 and IRF.
3. **Repeat / non-regulatory sequence penalties.** ENCODE cCREs come from accessible, mostly unique sequence, so:
   - **Alu.** Six 32-bp segments of the AluY consensus are matched on both strands, tolerating ~30% divergence. CpG
     positions also accept TG/CA, because old Alus have lost their CpGs. Each segment is max-pooled and gives
     −0.10 per match unit above threshold. At this size the penalty roughly cancels the GC/CpG boost an Alu would
     otherwise give.
   - **L1.** The 3′ end of L1 is matched the same way (−0.15).
   - **Other.** Long A/T-only runs (≥12 bp) and (CA)n/(TG)n microsatellites are penalised.
4. **Intercept.** Set to the midpoint between the expected scores of a background-like composition (37% GC) and an
   enhancer-like composition (45% GC). It moves only the decision threshold, not the AUROC.

## Why it should work
Most of the separable signal from sequence alone at 400 bp is that open, active regulatory DNA is GC/CpG-rich, while
random genomic windows are AT-rich and full of transposon-derived sequence. TF motif density adds a smaller,
independent signal. All features are generic (not tied to a cell type or chromosome), so they should carry over to
the chr20/21 test set.

## Dev results (4,000 windows; all 10 evaluations used)
| # | change | AUROC | acc | % pred. pos |
|---|--------|-------|-----|-------------|
| 1 | v1: GC 6+6, CpG 0.12+0.12, motifs ×1, Alu −0.15 (4 segs), AT-run, CA-repeat | 0.7372 | 0.604 | 16.7 |
| 2 | composition only (ablation) | 0.6929 | 0.581 | 17.1 |
| 3 | v1 with motifs ×2 | 0.7422 | 0.608 | 16.8 |
| 4 | #3 without repeat penalties (ablation) | 0.7114 | 0.589 | 16.7 |
| 5 | strong Alu −0.25 (6 segs), L1, poly-A penalty; drop weak motifs | 0.7258 | 0.604 | 17.0 |
| 6 | Alu back to −0.10 (6 segs), L1 −0.15, no poly-A | 0.7428 | 0.607 | 17.5 |
| 7 | shift to CpG: GC 4+4, CpG 0.20+0.20 | 0.7329 | 0.582 | 13.4 |
| 8 | shift to GC: GC 8+8, CpG 0.06+0.06; intercept moved | 0.7466 | 0.671 | 36.0 |
| 9 | GC 10+10, CpG 0.03+0.03; intercept moved | 0.7471 | 0.682 | 45.1 |
| 10 | **final**: #9 with motifs ×3 | **0.7482** | 0.680 | 44.0 |

Final dev result: AUROC 0.748, accuracy 0.680, sensitivity 0.620, specificity 0.739, 44.0% predicted positive.

What the ablations showed:
- Composition alone gives about 0.69.
- Repeat penalties add about 0.03, but only at moderate strength. A strong Alu penalty hurt, probably because
  enhancer windows also contain Alus.
- Motifs add about 0.01–0.02.
- GC is a better signal than CpG.

The last few changes moved AUROC by less than 0.002, which is within noise for 4,000 windows. I expect test AUROC
around 0.73–0.75.

`probe.py` is a helper that scores synthetic sequences (random sequence at different GC levels, an inserted Alu).
I used it only to check score sizes.
