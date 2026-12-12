The final model is `weights.py`, with the required deterministic NumPy
`build(features, classes)` function. Every coefficient, threshold, and bias
is specified by hand from immune-cell marker biology. No expression data,
training, parameter fitting, network access, or external files are used by
the builder.

The model combines several kinds of evidence:

- B-cell identity: MS4A1, CD79A/B, CD19, CD22, and supporting B-cell genes.
- Monocyte identity: LYZ, FCN1, CD14, S100A8/A9, and supporting myeloid genes.
- NK identity: NKG7, GNLY, KLRD1, KLRF1, and cytotoxic genes, opposed by
  CD3/T-cell receptor expression. This helps separate NK cells from
  cytotoxic CD8 T cells, including NK cells that express CD8A.
- T-cell identity: a shared CD3/T-cell receptor score, followed by CD4/CD8
  evidence. CD8B receives more weight than CD8A because it is more specific.
- Naive versus memory CD4 identity: LEF1, MAL, TCF7, CCR7, and other naive
  markers oppose S100A4, ANXA1, GZMK, KLRB1, and other memory-associated
  markers. The contrast is bounded so it cannot dominate lineage identity.
- Treg identity: FOXP3, IL2RA, CTLA4, RTKN2, and supporting regulatory genes,
  with a penalty for appreciable IL7R expression. Missing IL7R alone does
  not establish Treg identity. Tregs may have either a naive or memory program.

The small ReLU layer caps the contributions of 51 individual markers,
bounds the naive/memory contrast, and applies the IL7R threshold: 55 hidden
units in total with the supplied features. Redundant marker panels should
help tolerate sparse RNA detection, while caps limit single-gene dominance.
The CD8 class gets a naive-program bonus but no memory-program penalty:
its protein definition permits CD45RA-positive effector/TEMRA cells too.

The principal uncertainty is the difference between RNA and surface-protein
labels. Gene-level 3' RNA cannot directly resolve CD45RA/CD45RO isoforms;
CD4/CD8 and Treg transcripts can also drop out. The naive/memory boundary,
CD8 cells without detectable CD8 transcripts, and Tregs lacking regulatory
transcripts are therefore expected sources of error. No hidden-test
performance is known or estimated from synthetic inputs.

Validation completed:

- `python3 check.py` passed the required shape, value, sandbox, and synthetic
  execution checks: W0 has shape (7, 33538), with a 55-unit hidden layer.
- `python3 run.py validate_model.py` passed exact determinism and
  feature/class reordering checks, plus 11 illustrative marker-profile
  checks covering all classes, CD4 transcript dropout, CCR7-positive memory
  cells, naive and memory Tregs, and the NK/cytotoxic-CD8 distinction.

These checks did not fit or change any model coefficients. The validation
script is retained for reproducibility; its constructed profiles are not
real-cell observations or an estimate of generalization performance.
