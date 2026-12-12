# Final model: hand-set marker-program classifier

`weights.py` builds a model of the form `W0 @ x + b + W2 @ relu(W1 @ x + b1)` with one hidden unit (H = 1).
Every weight is a hand-chosen constant from immunology knowledge. Nothing was fit. The dev set was used only to
check eight versions of the hand-written model.

## How it works
1. **Gene programs.** These are hand-picked marker sets with relative weights. Each program score is a weighted mean
   of the log-normalised expression of its genes, with weights scaled so their absolute values sum to 1:
   - lineage: `B` (MS4A1, CD79A/B, CD19, BANK1, PAX5, …), `MONO` (CD14, LYZ, S100A8/9, FCN1, VCAN, MNDA, …),
     `NK` (GNLY, NKG7, KLRF1, KLRD1, NCAM1, PRF1, SH2D1B, …), `T` (CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28,
     BCL11B, TRAT1, …). Genes that NK cells share with T cells (CD2, LCK, CD247) are left out of `T`, and
     TYROBP/FCER1G are left out of `MONO`.
   - T-cell subsets: `CD4` (CD4, CD40LG, TSHZ2, ANKRD55, MAL, …), `CD8` (CD8A, CD8B, LINC02446, S100B, …),
     `NAIVE` (LEF1, LRRN3, FHIT, NOSIP, PIK3IP1, CCR7, SELL, …), `MEMORY` (S100A4, ANXA1, KLRB1, ITGB1, IL32,
     AQP3, LGALS1, …), `TREG` (FOXP3, IL2RA, RTKN2, IKZF2, CTLA4, LAIR2, MAGEH1, …, with IL7R/CD127 counting against).
2. **Linear part (`W0`, `b`).** Each class logit is a signed sum of program scores. For example:
   - `B_cell = 6·B − 3·T − 2·MONO − 2·NK`
   - `CD4_naive_T = 4·T + 3·CD4 − 3·CD8 + 3·NAIVE − 2·MEMORY − …`

   Every T class is penalised for the B, monocyte and (for CD4 classes) NK programs. Monocytes express CD4 mRNA and
   many "memory" genes, so without this penalty they leak into the T classes. The biases are small hand-set prior
   offsets: CD8 is penalised because CD4 T cells far outnumber CD8 T cells when neither CD4 nor CD8 mRNA is detected,
   and Treg gets a negative bias.
3. **Key reading of the labels.** CD8 memory (CD45RO+) cells were excluded from the data. That means every CD8+ T
   cell in the data counts as `CD8_naive_T`, including CD45RA+ TEMRA cells, which look cytotoxic and NK-like. So the
   CD8 class is driven by T + CD8 evidence and is barely penalised for memory/NK genes.
4. **Hidden unit (Treg co-expression gate).** This is `relu(FOXP3 + 0.8·IL2RA + 0.8·RTKN2 + 0.7·IKZF2 + … − 0.3·IL7R
   − 0.7)`. It feeds +3 to Treg and negative weights to CD4 memory and naive. One stray marker, such as TIGIT or CTLA4
   in an activated memory cell, stays under the threshold. FOXP3 plus a second Treg gene crosses it.

## Dev results (852 cells; 8 of 10 evaluations used)
| version | change | macro-F1 | acc |
|---|---|---|---|
| 1 | linear marker programs | 0.780 | 0.858 |
| 2 | stronger Treg, more naive-specific genes, NK genes removed from MONO/T | 0.802 | 0.853 |
| 3 | + Treg hidden gate, CD8 bias 0 (CD4 naive cells leaked to CD8) | 0.770 | 0.831 |
| 4 | CD8 bias back to −0.8, more CD4/CD8 genes | 0.814 | 0.860 |
| 5 | + ribosomal-content term for naive (removed: shifted the boundary, no net gain) | 0.787 | 0.836 |
| 6 | CD8 class = naive + TEMRA (no memory/NK penalty) | 0.812 | 0.859 |
| 7 | more Treg genes, IL7R in the gate | 0.815 | 0.858 |
| **8 (final)** | T classes penalised for MONO/B programs, memory bias +0.25 | **0.817** | **0.863** |

Final per-class dev F1: B 0.984, CD14 monocyte 0.973, NK 0.902, CD4 memory 0.792, CD8 naive 0.784,
CD4 naive 0.794, Treg 0.490.

## Why I expect it to carry over, and its limits
The lineage classes (B, monocyte, NK) rest on textbook markers and are near ceiling. The main remaining errors are:
- **CD4 memory vs CD4 naive (about 58 dev cells).** CD45RA/RO are isoforms of one gene (PTPRC) that 3' RNA-seq
  cannot tell apart, and central-memory cells share CCR7, SELL and TCF7 with naive cells.
- **Treg (F1 about 0.49).** FOXP3 and IL2RA mRNA are often not detected.

No weight was tuned number by number against dev. The changes were structural choices plus a few round-number
biases, so I expect test macro-F1 near the dev value, roughly 0.80–0.82.

`chk_genes.py` is a helper that checks every listed marker gene exists in `features.txt`. All of them do.
