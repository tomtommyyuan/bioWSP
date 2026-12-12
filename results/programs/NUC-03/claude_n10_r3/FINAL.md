# Hand-written promoter detector — final model

Final `weights.py` (sha256 `013f521fb867`): 50 hand-set filters, no training. Class 0 (`no_promoter`) has
all-zero weights, so the score is just the promoter logit: a hand-weighted sum of pooled filter outputs
plus an offset (-46).

## What the filters detect
1. **Base composition (the main signal).** Most human promoters sit in CpG islands, while bulk DNA has lost most
   of its CpGs and is about 41% GC.
   - CpG density across the whole window (a `CG` detector, mean-pooled), weight 400.
   - Extra CpG density in the first 150 bp, which spans the TSS at about position 50, weight 150.
   - G+C fraction, weight 80.
   - Counts of nearby CpG pairs (CpGs 2–12 bp apart), with a small **negative** weight (-0.5 per pair). This
     flattens the CpG response at the top end. A positive (convex) weight lowered dev AUROC.
2. **Strand asymmetry downstream of the TSS** (positions 50–300). Windows face the direction of transcription,
   so the coding strand should show more G than C and more T than A. Random genomic windows show no skew on
   average. Weights: ±30 per unit of G/C fraction and ±15 per unit of T/A fraction.
3. **Core-promoter and TF motifs** (all scaled ×2.5 in the final version):
   - Positioned elements: a TATA box (TATAWAWR) at window positions 10–35 (about -40 to -15 from the TSS), and
     an initiator (YYANWYY) around the TSS. Both are max-pooled.
   - Site counts anywhere in the window: Sp1 GC-box (GGGCGG, both strands), NRF1 (GCGCAYGCGC), ETS
     (CCGGAAGT), CRE (TGACGTCA), YY1 (AANATGGCG), and upstream CCAAT.
4. **Repeat penalties (not promoters).**
   - Alu: 9 sixteen-base pieces of the AluY consensus on both strands (18 filters). Each scores the number of
     matching bases minus 12, so it still fires on old copies with up to 3 mismatches; weight -2.5 each. Recent
     Alus are CpG-rich and otherwise look like CpG-island promoters. In a synthetic test, a clean Alu scored like
     a promoter until these penalties were added.
   - (CA)n/(TG)n microsatellites and A or T runs of 10+ bases.

Why I expect it to work: CpG-island promoters (most positives) are far richer in CpG and GC than random
genomic windows. The repeat filters remove the commonest GC-rich false positives. Motifs and strand skew add a
little evidence for promoters without CpG islands, which are still the hard cases (sensitivity is about 0.81).

## Dev results (4,000 windows; all 10 evals used)
| # | change | AUROC | acc |
|---|--------|-------|-----|
| 1 | first full model (composition + motifs + 4 small Alu k-mers) | 0.8970 | 0.824 |
| 2 | composition only (probe) | 0.8909 | 0.817 |
| 3 | + CpG pairs, positive weight (removed) | 0.8952 | 0.819 |
| 4 | 18 Alu-tile filters instead of 4 k-mers | 0.9075 | 0.838 |
| 5 | Alu weight -1.5, + (CA)n/(TG)n | 0.9095 | 0.839 |
| 6 | GC weight 40 → 80 (offset not yet adjusted) | 0.9102 | 0.651 |
| 7 | CpG pairs with weight -0.5, offset re-centred | 0.9105 | 0.844 |
| 8 | stronger downstream G/C and T/A skew | 0.9108 | 0.843 |
| 9 | motifs ×1.5, Alu -2.0 | 0.9118 | 0.843 |
| 10 | motifs ×2.5, Alu -2.5 (**final**) | **0.9120** | 0.842 |

Final dev scores: AUROC 0.9120, accuracy 0.842, sensitivity 0.815, specificity 0.869, predicted positive 47.4%.
Changes after eval 5 each moved AUROC by less than 0.001, which is within noise on 4,000 windows. Expect a
test AUROC of about 0.90–0.91.

Helper scripts `probe.py` and `probe_alu.py` score synthetic sequences only, as checks. They were not used to
fit any weights.
