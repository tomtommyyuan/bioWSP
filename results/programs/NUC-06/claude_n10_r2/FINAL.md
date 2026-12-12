# Hand-written enhancer detector: final model

`weights.py` builds a one-layer CNN with 61 filters, all set by hand. Nothing was trained.
score = logit[enhancer] - logit[no_enhancer] is a sum of these terms:

1. **GC content** (1 filter, width 1, mean pool): +30 per unit GC fraction. Active regulatory DNA (DNase/H3K27ac
   cCREs) is clearly more GC-rich than average genome (~0.40 GC).
2. **CpG density** (1 filter, width 2, exact `CG`, mean pool): +0.25 per CpG. CpGs are depleted genome-wide but
   kept in regulatory elements, especially promoter-proximal ELS and CpG islands.
3. **A6 / T6 homopolymers** (2 filters, mean pool): -0.1 per occurrence. These mark poly-A repeat tails and AT-rich
   background.
4. **TF binding-site counts** (41 filters, mean pool, so they count sites; both strands; palindromes use one
   filter): AP-1, CREB/ATF, ETS (two classes), CTCF, E-boxes, SP/KLF GC box, NRF1, C/EBP, GATA, FOX, RUNX, TEAD,
   NF-kB, nuclear-receptor half site, ERE/IR3, Octamer, TCF/LEF, YY1, MARE, AP-2, p53, RFX, NFI, HNF1, HNF4/DR1.
   Each filter has +1/-1 weights on the IUPAC consensus. It fires at 1 on an exact match and allows 1–3 mismatches
   (with a linearly falling activation) for long motifs. Each motif has a prior per-site log-odds (0.1–1.2), and all
   are multiplied by `MOTIF_SCALE = 3`.
5. **Alu repeat penalty** (14 filters, width 31, max pool): seven 31-bp segments of the AluS consensus, on both
   strands. CpG decay is allowed (CG→YR) and so are up to 8 mismatches. Each segment found costs -1.5. Alus make up
   ~10% of the genome and are GC/CpG-rich. Without this term they would be false positives, and they are rarely
   annotated as cCREs. In synthetic tests the detector never fired on random sequence and still caught Alus with
   15–20% divergence.
6. **(CA)n microsatellite penalty** (2 filters, max pool): -1.
7. **Constant offset**: puts the threshold near the middle of the score range (calibration only).

## Dev results (4,000 windows; 9 of 10 evaluations used)

| # | change | AUROC | acc | pred. pos. |
|---|--------|-------|-----|-----------|
| 1 | GC 12, CpG 0.5, 25 motifs, 5 short Alu segments | 0.7123 | 0.641 | 36% |
| 2 | composition only (no motifs / repeats) | 0.6762 | 0.611 | 34% |
| 3 | bigger motif set, only 2 Alu segments, +(CA)n | 0.7011 | 0.612 | 25% |
| 4 | 7 long CpG-decay-tolerant Alu segments | 0.7226 | 0.616 | 22% |
| 5 | GC 20, CpG 0.35 | 0.7345 | 0.633 | 25% |
| 6 | GC 30, CpG 0.25 | 0.7381 | 0.647 | 27% |
| 7 | motif scale 2 | 0.7427 | 0.658 | 30% |
| 8 | Alu penalty -2.5 (+ threshold shift) | 0.7408 | 0.671 | 45% |
| 9 | **final**: Alu -1.5, motif scale 3, threshold shift | **0.7449** | **0.677** | 50.4% |

Final model on dev: AUROC 0.7449, accuracy 0.677, sensitivity 0.681, specificity 0.673, 50.4% predicted positive.

## Why I expect it to carry over to chr20/21
Each term is a general genome-wide property: GC/CpG enrichment of regulatory DNA, ubiquitous TF motifs, and Alu
repeats in background. None is specific to a chromosome. I adjusted only five global knobs on dev (GC/CpG weights,
motif scale, Alu penalty, offset), in coarse steps, so the risk of overfitting dev is small. Some of the gains between
runs are near the dev noise level (about ±0.008 AUROC), so I'd expect a test AUROC of roughly 0.73–0.75.

`probe.py` is a helper I wrote to check the filters on synthetic sequences (Alu copies, random DNA, motif repeats).
`build()` does not use it.
