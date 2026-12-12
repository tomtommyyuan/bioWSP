# Hand-written breast tissue compartment classifier

`weights.py` defines the required deterministic `build(features, classes)`
function. It returns NumPy arrays for the specified model, with 35 ReLU hidden
units and 145 distinct genes with nonzero weights. Feature and class indices
are resolved by name. All coefficients and thresholds were chosen by hand;
there was no training, optimization, regression, or data-dependent calibration.
The builder does not read files, access the network, or start processes.

## Biological reasoning

- **Invasive cancer:** KRT8/KRT18/KRT19 and epithelial junction/surface genes
  provide the main evidence. A concurrence term rewards keratins together with
  an independent epithelial program. AGR2, TFF genes, and luminal identity genes
  support ER-positive cancers; basal keratins support triple-negative cancers.
  Strong epithelial evidence can outweigh accompanying connective tissue or
  lymphocytes, consistent with the task's mixed invasive-cancer annotations.
- **Stroma:** Collagens, DCN, LUM, and other matrix genes provide the main
  evidence, supplemented by fibroblast identity genes. Endothelial and mural
  programs make smaller contributions. Matrix expression alone is not taken
  as evidence against invasive cancer, since carcinomas can be desmoplastic.
- **Lymphocytes/TLS:** Pan-leukocyte expression combines with T-cell and B-cell
  programs. Either lineage can support the class, and mixed aggregates retain
  evidence from both. Plasma-cell and cytotoxic programs provide additional
  support. HLA-II and TLS chemokines contribute only alongside lymphocyte
  identity; immunoglobulins contribute only alongside a plasma-cell program.
  Myeloid expression exceeding T/B evidence reduces the lymphocyte score.

Most program contributions use two ReLUs to implement a floor and a ceiling:
`coefficient * min(max(program - floor, 0), ceiling - floor)`.
This discounts weak expression and limits the influence of highly abundant
programs. Concurrence terms implement the minimum of two program scores using
the linear connection and one ReLU. Small fixed biases favor cancer when
evidence is absent, without imposing the training set's large class imbalance
on otherwise informative minority-class signatures.

These lineage programs should transfer across patients better than a rule
depending on one tumor subtype or a single abundant transcript. However,
expression mixtures cannot fully recover morphology-based annotations;
epithelial-poor cancers and compartment boundaries remain plausible errors.

## Validation

- `python3 check.py`: passed shape, value, sandbox, and synthetic-input checks.
- `python3 run.py synthetic_checks.py`: passed 13 fixed qualitative scenarios,
  including luminal and basal cancer, fibroblasts, T/B/plasma-cell programs,
  mixed cancer spots, and stroma with macrophages or isolated antibody/HLA
  expression. Determinism and feature/class reordering checks also passed.

Synthetic mixtures were formed before the log transform. They are schematic
examples, not patient data, and were not used to fit or adjust weights.
No real-data evaluation was available, so macro-F1, accuracy, and per-class
performance are unknown.
