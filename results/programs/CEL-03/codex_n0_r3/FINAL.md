# Hand-written PBMC RNA classifier

`weights.py` implements `build(features, classes)` using only numpy and the
supplied names. It returns float32 arrays for the specified model, with 26
hidden ReLU units and 97 contributing genes. Every coefficient and threshold
was specified manually. No expression data, training, fitting, optimization,
network access, or external reference files were used.

## How it works

The classifier combines redundant marker programs for B cells, CD14 monocytes,
NK cells, and T cells. Examples include CD79A/MS4A1/CD79B for B cells,
CD14/LYZ/FCN1/S100A8/S100A9 for monocytes, and CD3/TCR transcripts for T cells.
NK evidence combines cytotoxic genes with innate-associated genes such as
FCER1G, TYROBP, and KLRF1. T-cell evidence reduces the NK score, helping
distinguish cytotoxic T cells from NK cells. Program totals are capped with
ReLUs so that very abundant RNA cannot increase lineage support indefinitely.

Within T cells, a bounded differentiation contrast balances naive-associated
LEF1, TCF7, CCR7, MAL, and supporting genes against memory-associated S100A4,
ANXA1, AQP3, GZMK, and supporting genes. CCR7 has less weight than LEF1 because
central-memory cells can retain CCR7. If this contrast is `q`, CD4 naive cells
receive `q` and CD4 memory cells receive `-q`.

CD8 and Treg receive `abs(q)`, the better of those two state scores. Their
identity decisions therefore do not require a particular differentiation
state. CD8 identity emphasizes CD8B and CD8A, with modest opposing CD4 evidence.
This also accommodates cytotoxic CD8 cells that meet the supplied CD45RA-positive
protein definition; there is no separate cytotoxic-T output class.

The Treg score emphasizes FOXP3, IL2RA, CTLA4, IKZF2, and RTKN2. Other regulatory
and activation markers contribute smaller amounts. An agreement bonus rewards
support from two different marker groups. IL7R expression reduces the score,
reflecting the CD127-negative definition. Individual contributions are capped;
low IL7R alone cannot make a cell a Treg. Both naive and memory Tregs can qualify.

Redundant markers should help with RNA dropout, and opposing lineage evidence
should reduce confusion between related populations. These are biological
expectations, not measured performance claims.

## Validation and limits

- `python3 check.py` passed the sandbox, shape, value, and synthetic-input checks.
- `python3 run.py validate_model.py` passed all 11 main illustrative cases,
  including each output class, naive and memory Tregs, cytotoxic CD8 cells,
  an activated conventional CD4 cell, and a Treg with FOXP3 removed.
- Deterministic rebuilding, reordered feature/class alignment, and the
  differentiation-independent CD8/Treg identity margins passed checks.
- Additional expression-scaling examples were inspected without changing the
  weights. At 0.6 times expression, the FOXP3-dropout Treg example becomes
  CD4 memory, illustrating a limitation when regulatory evidence is weak.

These constructed profiles are sanity checks, not a development set or an
estimate of F1. No real cells were evaluated. RNA dropout and RNA/protein
discordance will limit performance, especially for rare Tregs and the CD4
naive/central-memory boundary. Gene-level PTPRC expression does not directly
identify CD45RA versus CD45RO, so that distinction relies on correlated state
markers. The scores are uncalibrated logits, not probabilities.
