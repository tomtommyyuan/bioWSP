# Hand-written immune-cell classifier

`weights.py` implements `build(features, classes)` and returns float32 arrays
for the specified model: `W0` (7, 33538), `b` (7,), `W1` (63, 33538),
`b1` (63,), and `W2` (7, 63). Gene and class positions are resolved by name.
Every coefficient, threshold, and intercept is hand-written. Building the
model is deterministic and uses only numpy and its arguments, with no file
access, network access, processes, training, or fitting.

## Biological rationale

- **B cells:** MS4A1, CD79A/B, CD19, and supporting B-lineage genes.
  HLA-II contributes less because other antigen-presenting cells express it.
  Immunoglobulin transcripts are omitted to reduce sensitivity to ambient RNA.
- **CD14 monocytes:** CD14, LYZ, LST1, FCN1, S100A8/A9/A12, and supporting
  myeloid genes.
- **NK cells:** NKG7, GNLY, KLRD1, KLRF1, and cytotoxic markers, with penalties
  for T-cell receptor/CD3 expression. NCAM1 and NCR1 provide additional support.
- **T cells:** shared CD3 and T-cell receptor evidence establishes lineage;
  CD8A/B and CD4 distinguish the CD8 and CD4 branches. CD8B receives more
  weight than CD8A because NK cells can express CD8A.
- **Naive versus memory CD4 cells:** LEF1, TCF7, CCR7, MAL, SELL, and LRRN3
  oppose an AQP3, S100A4, GZMK, KLRB1, and related memory program. CCR7 alone
  does not force a naive call. Cytotoxic CD8 T cells remain eligible for the
  supplied CD8+ CD45RA+ CD45RO- class, which can include RA-reexpressing effectors.
- **Treg:** FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, and supporting regulatory genes
  provide alternative sources of evidence. IL7R opposes this class, reflecting
  its CD127-low protein definition. Both naive and memory programs can coexist
  with regulatory identity. FOXP3 detection is not mandatory.

Sixty hidden units cap individual marker contributions using
`x - relu(x - cap)`. This limits domination by highly abundant transcripts
and caps both positive and negative evidence. Two units implement a bounded
bonus for the naive program; one discounts Treg calls lacking core regulatory
evidence. Rival-lineage penalties help keep shared activation and cytotoxic
genes from determining lineage by themselves.

## Verification and limitations

`python3 check.py` passed, including shape, value, sandbox, and random-input
checks. The final model has 63 hidden units and 276 nonzero entries in `W0`.

`python3 run.py audit_model.py` passed checks for deterministic construction,
gene/class reordering, marker-cap arithmetic, and expected classifications of
13 hand-constructed marker profiles. These include CD56-bright-like NK cells,
CCR7-positive memory T cells, activated conventional memory T cells, regulatory
cells without FOXP3 detection, and cytotoxic CD8 T cells. Labels were preserved
in 279 of 286 single-marker deletions from those illustrative profiles.
The naive regulatory example was fragile under marker deletion.

These are implementation and biological sanity checks, not accuracy estimates.
No weights were adjusted using their results. No real data or scoring feedback
was accessed, and hidden-test macro-F1 is unknown. RNA dropout, RNA/protein
discordance, and overlapping T-cell programs limit expected performance.
In particular, gene-level PTPRC cannot resolve the CD45RA/RO isoforms, and
regulatory cells with sparse diagnostic RNA may resemble conventional T cells.
The logits are decision scores, not calibrated probabilities.
