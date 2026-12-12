# Final model: hand-set marker-gene classifier with a gated hidden layer

## What it does
All weights are set by hand from marker genes known from immunology. Nothing was trained or fitted.

**Linear part (W0, b): lineage.** Each lineage gets a weighted average of log-expression over its marker genes:
- B: MS4A1, CD79A/B, BANK1, CD19, CD22, PAX5, IGHM/IGHD, TCL1A, …
- CD14 monocyte: CD14, LYZ, S100A8/9/12, FCN1, VCAN, CST3, MNDA, …
- NK: NKG7, GNLY, KLRD1, KLRF1, PRF1, GZMB, SPON2, FCGR3A, …
- T: CD3E/D/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, TRAT1, IL7R, TCF7, …

Each class logit is 4 × its own lineage score minus penalties for the other lineages. The NK logit is also penalized
by T-cell genes and CD8B. All four T classes share the same T-lineage term.

**Hidden layer (H = 4): T-subset evidence, counted only in T cells.**
- A "T-cell gate" is built from the lineage scores: 6·T − 3·NK − 6·B − 6·Mono − 1.8. It is positive in T cells and
  strongly negative elsewhere.
- Three evidence units each compute relu(0.4·e + gate), where e is a per-gene weighted sum in logit units:
  - **cd8**: CD8A, CD8B, CD8B2, NELL2, LINC02446, S100B, CD248 and cytotoxic GZMH/NKG7/FGFBP2 count positive;
    CD4, CD40LG and ANKRD55 count negative.
  - **nm** (memory vs naive): S100A4, ANXA1, KLRB1, ITGB1, AQP3, CCR6, TIMP1, … count positive; CCR7, SELL, LEF1,
    LRRN3, TSHZ2, FHIT, ACTN1, NOSIP, MAL, … count negative.
  - **treg**: FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, FCRL3, LAIR2, TIGIT, FANK1, … count positive; IL7R (CD127),
    KLRB1 and CD40LG count negative.
- A fourth unit, relu(gate), has output weights that cancel the gate's baseline. The result:
  - in clear T cells, each class gets exactly out[c]·e from each unit (a linear contrast among the T classes);
  - in B cells, monocytes and NK cells, every unit is 0.

  This matters because memory genes such as S100A4, ANXA1 and VIM are also very high in monocytes and NK cells.
  Without the gate, they would push those cells toward the T classes.

**Biases** reflect class sizes and how much evidence each class needs:
- CD8_naive_T −0.7: it is the smaller class, and a cell needs a CD8A/CD8B detection to be called CD8.
- Treg −0.3.
- CD4_memory_T +0.3.

Two design choices follow from the protein-based labels:
- "CD8_naive_T" means CD8+ CD45RA+ CD45RO−, which also includes effector-memory-RA (TEMRA-like) cytotoxic cells. So
  the CD8 class gets no penalty for memory genes and only a light penalty for NK genes.
- The Treg label includes CD45RA+ naive Tregs. So the Treg class gets only a small memory term and relies mainly on
  the treg unit.

## Why I expect it to work
B cells, monocytes and NK cells have strong, well-detected markers in 10x 3' data, so the lineage scores separate them
almost perfectly. The harder distinctions inside the T cells are made with several markers per decision. This makes
the model fairly robust to dropout of single genes like CD4 or FOXP3. The gating stops non-T cells from being pulled
into T classes by shared genes.

The main remaining limit is biological: CD45RA vs CD45RO is a protein isoform split that RNA cannot see directly.
Central-memory CD4 cells look naive at the RNA level, so CD4 memory vs naive stays the largest source of error.

## Dev results (6 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first version (all evidence as group averages) | 0.847 | 0.920 |
| 2 | Treg bias up, stronger T penalty on NK | 0.857 | 0.920 |
| 3 | per-gene (raw) evidence units, stronger gate | 0.871 | 0.908 |
| 4 | CD8 bias, smaller memory penalty for CD8 | 0.896 | 0.928 |
| 5 | extra Treg markers (FCRL3, LAIR2, AC133644.2), S100B, AQP3 | 0.910 | 0.934 |
| 6 (final) | no memory penalty for CD8, cytotoxic CD8 evidence, RORA/LGALS3/CXCR6 | **0.911** | **0.935** |

Per-class results for the final model on dev:

| class | recall | precision | F1 |
|---|---|---|---|
| B_cell | 1.000 | 1.000 | 1.000 |
| CD14_monocyte | 0.997 | 0.982 | 0.989 |
| NK_cell | 0.979 | 0.969 | 0.974 |
| CD4_memory_T | 0.883 | 0.864 | 0.873 |
| CD8_naive_T | 0.929 | 0.958 | 0.943 |
| CD4_naive_T | 0.863 | 0.903 | 0.882 |
| Treg | 0.714 | 0.714 | 0.714 |

The remaining errors are mostly CD4 naive ↔ memory (20 and 15 cells) and Treg ↔ conventional CD4. The dev set was
used only for a few coarse changes, so I expect the test score to be similar, possibly a little lower.

`sim.py` and `probe.py` are my helper scripts: a check on hand-made prototype cells and a gene-name check. They are not
part of the model.
