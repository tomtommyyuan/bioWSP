# Final model: hand-written marker-gene scores, linear (no hidden layer)

## What it does
`weights.py` builds a purely linear model (`W0`, `b`, no hidden layer). The model is never trained or fitted. I set each number
by hand from what is known about PBMC marker genes.

1. **Marker scores.** Each score is a weighted mean of the log-normalised expression of a set of marker genes. The weights
   in a set are normalised to sum to 1, so every score is on the same scale as a typical log-expression value.
   - Lineage scores:
     - B: CD79A/B, MS4A1, CD19, BANK1, PAX5, CD22, FCRLA, TCL1A, IGHM/IGHD, ...
     - CD14 monocyte: CD14, VCAN, FCN1, S100A8/9, LYZ, MNDA, CSF3R, MS4A6A, CD36, ...
     - NK: KLRF1, SH2D1B, NCAM1, NCR1, FCER1G, TYROBP, KIRs, GNLY, PRF1, ...
     - NK-specific: the NK genes that CD8 effector cells lack, such as KLRF1, SH2D1B, NCR1 and NCAM1.
     - T: CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, TRAT1, ...
     - Cytotoxic: NKG7, GNLY, GZMB/H/A, PRF1, FGFBP2, CCL5, ...
   - T-subtype scores:
     - CD8: CD8B weighted above CD8A, because NK cells also make CD8A. A second CD8 score uses LINC02446, S100B, CRTAM and NELL2.
     - CD4: CD4, plus a second score from CD40LG.
     - Naive: CCR7, LEF1, SELL, LRRN3, TSHZ2, FHIT, NOSIP, PIK3IP1, BACH2, ACTN1, ...
     - Memory: S100A4, ANXA1, KLRB1, AQP3, ITGB1, IL32, LMNA, TIMP1, GZMK, CCR6, ...
     - Treg: FOXP3, RTKN2, IL2RA, IKZF2, CTLA4, LAIR2, FCRL3, TIGIT, TNFRSF18, ...
     - IL7R alone, for CD127.
2. **Class logits** are hand-set combinations of these scores. Each logit is a lineage term plus subtype terms:
   - B and monocyte: 4 × their lineage score.
   - NK: 4.5 × NK + 2 × NK-specific + cytotoxic − 2.5 × T.
   - All T classes get 3 × T.
     - CD4 memory: + CD4 + CD40LG − 1.5 × CD8 + 2 × memory − naive.
     - CD4 naive: + CD4 + CD40LG − 1.5 × CD8 + 2 × naive − memory.
     - CD8: + 2 × CD8 + CD8-extra − CD4 + cytotoxic.
     - Treg: + CD4 + CD40LG − 1.5 × CD8 + 7 × Treg − 0.8 × IL7R + 0.5 × (naive + memory).
   - Biases are small: memory +0.3, CD8 −0.4, Treg +0.1.

## Why I expect it to work
- **Lineage separation:** B, monocyte, NK and T cells each have strong, well-known transcript markers. Averaging many
  markers makes the scores robust to dropout.
- **CD8 class contents:** the "CD8_naive_T" protein gate (CD45RA+ CD45RO−) also catches CD8 TEMRA cells. So the CD8 logit
  rests on CD8A/CD8B and rewards cytotoxic genes rather than penalising them. NK-specific genes and the T-lineage score keep
  NK cells apart from these TEMRA cells.
- **Treg prevalence:** Tregs make up about 4.9% of CD4 T cells in the test set but only about 2.4% in dev. I therefore set
  the Treg threshold a little more permissively than the dev set alone would suggest. The same reasoning applies to the
  CD8 bias, since CD8 cells are also relatively more common in test.

## Dev results (8 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first version | 0.831 | 0.971 |
| 2 | Treg weight ×2, CD8 bias loosened | 0.922 | 0.975 |
| 3 | CD40LG / CD8-extra genes, naive genes | 0.923 | 0.976 |
| 4 | stronger cytotoxic term for CD8, Treg bias 0 | 0.929 | 0.975 |
| 5 | removed KLRK1/CTSW from the CD8-extra score, CD8B weighted above CD8A | 0.930 | 0.976 |
| 6 | NK-specific score | 0.930 | 0.978 |
| 7 | Treg weight 7, bias +0.1 (memory bias +0.4) | 0.931 | 0.977 |
| 8 | **final**: memory bias back to 0.3, FGL2 removed from monocyte score | **0.930** | **0.978** |

Final dev scores per class (recall / precision / F1):
B 0.985/1.000/0.993, CD14 mono 1.000/0.995/0.997, NK 0.988/0.997/0.993, CD4 memory 0.937/0.949/0.943,
CD8 naive 0.964/0.977/0.971, CD4 naive 0.935/0.873/0.903, Treg 0.724/0.700/0.712.

The remaining errors are mostly:
- CD4 memory cells called naive (42 cells), probably central-memory cells whose RNA looks naive.
- A few Tregs called naive, and a few naive CD4 cells called Treg.
- About 20 CD8 cells with no CD8 transcripts detected, called CD4.
