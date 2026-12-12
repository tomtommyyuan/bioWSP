# Hand-written non-TATA promoter detector

Final `weights.py` (sha256 prefix `aadbcbbcfdb4`): 38 filters, widths 1–32. No training: every
weight is a constant chosen from prior knowledge, or a motif turned into a filter by a fixed rule.
Motif filters compute relu(#matches − (n − mm − 1)) / (mm + 1), so an exact match gives 1 and a
match at the mismatch limit gives 1/(mm+1). Score = Σ coef_k · p_k − offset (V = ±coef/2).

## Features and rationale
1. **CpG-island signal (main signal).** Most TATA-less human promoters sit in CpG islands, and
   bulk genomic DNA has very few CpGs. Features: CpG density over the whole window (coef 45),
   CpG density over indices 0–120 (15), CGCG clusters (60), G+C fraction over the whole window (9),
   G+C over the core promoter at indices 0–70 (3), and the fraction of 24-bp stretches that are
   >75% GC (0.4). Indices 0–70 hold the core promoter for both strand cases, since the TSS sits at
   49 (plus strand) or 10 (minus strand).
2. **Position-exact initiator.** Mapped TSSs strongly prefer a pyrimidine at −1 and a purine at
   +1, ideally "CA". The filter checks CA/TA/CG at indices 48–49 for plus-strand promoters, and the
   reverse complement (TG…) at indices 10–11 for minus-strand ones (coef 1.5 each). It also checks
   YYANWYY at the same exact positions (0.6 each), and a DPE (RGWYV at +28, index 76; 0.3).
3. **Promoter TF motifs** (presence via max pool, coef 0.3–0.7): Sp1 GC box, NRF1, ETS (GABPA),
   CREB/ATF, YY1, NF-Y CCAAT, ZNF143-like palindrome, E-box.
4. **Repeat penalties (negatives).** Five 32-bp Alu consensus segments in both orientations, each
   tolerating up to 9 mismatches (−1.5 each). Alus are GC/CpG-rich background DNA that would
   otherwise look promoter-like. Also poly-A/poly-T tracts (−0.4) and (CA)n/(TG)n repeats (−1.0).
5. **Weak G>C strand-skew feature** downstream of a plus-strand TSS (0.5).

The offset sits between typical promoter and background values of the CpG and GC features. It
only affects accuracy and the other thresholded scores, not AUROC.

## Dev results (eval_dev.py, 9 of 10 runs used)
| run | change | AUROC | acc | sens | spec |
|---|---|---|---|---|---|
| 1 | CpG/GC + TF motifs + short Alu probes + windowed Inr | 0.9206 | 0.818 | 0.646 | 0.989 |
| 2 | GC weight 5→9, lower offset | 0.9211 | 0.851 | 0.760 | 0.941 |
| 3 | + CGCG clusters, G>C skew | 0.9214 | 0.854 | 0.781 | 0.927 |
| 4 | 32-bp Alu segments (mismatch-tolerant) | 0.9249 | 0.856 | 0.781 | 0.931 |
| 5 | + 3 more Alu segments, (CA)n | 0.9243 | 0.857 | 0.778 | 0.935 |
| 6 | revert extra Alu segments; exact-position TSS YR/Inr | 0.9341 | 0.871 | 0.824 | 0.918 |
| 7 | stronger Inr weights + DPE | 0.9352 | 0.871 | 0.845 | 0.897 |
| **8** | **+ core-promoter GC (0–70), offset adjust — FINAL** | **0.9369** | **0.877** | **0.836** | **0.918** |
| 9 | + core-promoter CpG (0–70) (reverted) | 0.9362 | 0.872 | 0.826 | 0.918 |

The final model is run 8: dev AUROC 0.9369, accuracy 0.877, 45.9% predicted positive. The largest
gains came from CpG/GC content and from exact-position TSS dinucleotides. Changes after run 6 were
about ±0.002 each, which is within dev-set noise (AUROC SE ≈ 0.004 at n = 4000). Expect test AUROC
around 0.93. `probe.py` is a sanity check that runs the model on hand-made sequences (random DNA,
an Alu consensus); it fits nothing.
