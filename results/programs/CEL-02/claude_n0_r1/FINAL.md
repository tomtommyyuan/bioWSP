# Hand-written PBMC classifier (7 protein-defined classes)

## What the model is
`weights.py` contains a knowledge table, `MEANS`: for ~125 marker genes it gives the expected average
of `x = ln(1 + CP10k)` in each class, written from what is known about 10x 3' PBMC data.
It covers pan-T, naive, memory/effector, CD4/CD8, Treg, B, CD14-monocyte and NK/cytotoxic genes.
Ambient background (for example LYZ/S100A8/9 at low levels in every cell) is included.

A fixed rule turns the table into weights, with no fitting:
**diagonal shared-variance Gaussian discriminant analysis (LDA)**.
- variance of a gene in a class with mean μ: `0.05 + 0.9·μ·exp(−μ/3)`, a heuristic for
  dropout-heavy log data. This is averaged over profiles to give one shared variance σ² per gene.
- `w = μ/σ²`, `b = −Σ μ²/(2σ²) + 0.5·log(class prior)`. The priors are the test-set counts
  from TASK.md, softened by the 0.5 power so the small classes (Treg, CD8) are not
  pushed down too much, since the goal is macro-F1.

**Hidden layer = subtype mixtures (H = 3).** Some protein-defined classes mix
transcriptionally distinct subsets. In those classes each subset gets its own profile, and the
class logit is the max of the two discriminants, computed exactly as `a + relu(b − a)`:
- `CD8_naive_T` = naive CD8 (65%) + **CD45RA+ effector/TEMRA CD8** (35%). The protein definition
  (CD8+ CD45RA+ CD45RO−) also catches TEMRA cells, which express GNLY/NKG7/GZMH/PRF1. With only
  one profile these cells were called NK. The TEMRA profile keeps them in the CD8 class through
  CD3/TRAC/TRBC/CD8A/CD8B and the lack of KLRF1/FCER1G/SH2D1B.
- `CD4_memory_T` = central memory (CCR7/SELL still fairly high) + effector memory
  (GZMK, CCL5, KLRB1, cytotoxic genes).
- `Treg` = memory Treg + naive Treg (CCR7/LEF1 high, but FOXP3/IL2RA/RTKN2 present).

## Why I expect it to work
- B cells (MS4A1, CD79A/B, BANK1, IGHM…), CD14 monocytes (LYZ, S100A8/9, CD14, VCAN, FCN1…) and
  NK cells (KLRF1, SH2D1B, FCER1G, TYROBP, GNLY, with no CD3/TRAC) have strong, well-known markers.
- CD8 vs CD4 rests on CD8B + CD8A (+ S100B, NELL2, LRRN3 for naive CD8). Only cells
  missing both CD8 transcripts are lost.
- CD4 naive vs memory is the hardest pair and the largest (365 vs 425 cells). No single gene
  decides it. Many genes add up: CCR7, LEF1, SELL, TCF7, NOSIP, PIK3IP1, FHIT, LRRN3, TSHZ2 against
  S100A4, ANXA1, LGALS1, IL32, KLRB1, ITGB1, AQP3, GZMK, CCL5, AHNAK, TIMP1, TNFRSF4.
  The expected margins at the two class means are symmetric (about ±19), so the boundary is centred.
- Treg vs other CD4 combines FOXP3, CTLA4, IL2RA, RTKN2, AC133644.2, LAIR2, TNFRSF18, HACD1,
  IKZF2, TIGIT, CCR4, BATF and DUSP4, with low IL7R (CD127−). In the prototype tests, a Treg missing
  FOXP3 and IL2RA was still called Treg, and an activated CD25+ memory cell stayed in memory.

## Checks I ran (synthetic only; there is no real data)
- `check.py` passes.
- Hand-built prototype cells (`protos.py`) go to the expected classes: TEMRA CD8, central-memory
  CD4, naive Treg, FOXP3-negative Treg, CD56bright NK, monocytes with low LYZ, and intermediate
  monocytes.
- Poisson-sampled cells (`sim_test.py`) were drawn at depths of 800–12,000 UMI. The true profiles
  were randomly distorted from my table (log-normal noise up to σ = 0.8 per gene and profile),
  and the class sizes matched the test set. Macro-F1 was about 0.97–0.98. Most errors were
  CD4 memory ↔ naive and Treg ↔ CD4 memory.

The simulation assumes independent genes and clear-cut subsets, so it is optimistic. On real
data I expect B, monocyte and NK to be near-perfect. CD4 naive/memory and Treg should be the main
error sources, because protein-gated naive/memory is a continuum and Treg transcripts drop out a lot.
