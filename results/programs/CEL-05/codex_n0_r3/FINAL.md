# Hand-written PBMC classifier

`weights.py` implements `build(features, classes)` and returns float32 numpy
arrays for the requested residual model. It uses 150 genes, 34 fixed marker
programs, and 37 ReLU hidden units. All weights, thresholds, caps, and intercepts
are hand-written constants. No training, fitting, real-cell data, network
access, or random choices are used to construct the model.

Each program computes a capped marker score:

`clip(sum(gene_weight * x[gene]) - onset, 0, cap)`.

Class logits add these scores with positive or negative coefficients and a
fixed intercept. The implementation compiles the clipped functions exactly
into `W0 @ x + b + W2 @ relu(W1 @ x + b1)`. For programs with nonnegative
coefficients and zero onset, the first hinge is linear on the specified
nonnegative inputs, saving a hidden unit. Gene and class positions are resolved
by name.

## Biological reasoning

- Broad lineage evidence combines B-cell receptors and B identity, CD3 and
  T-cell receptor transcripts, myeloid markers, or NK receptors and granules.
  Reciprocal penalties help distinguish cytotoxic T cells from NK cells and
  FCGR3A-positive monocytes from NK cells.
- B-naive evidence separates TCL1A from IGHD/IGHM and FCER2. Memory evidence
  includes AIM2, TNFRSF13B, CD27, FCRL genes, and class-switched immunoglobulin.
  Unswitched immunoglobulin alone is not a decisive naive-cell rule, allowing
  intermediate and unswitched memory B cells to enter the memory class.
- Classical monocytes use CD14, FCN1, VCAN, and S100A8/A9/A12; nonclassical
  monocytes use FCGR3A, MS4A7, CDKN1C, and TCF7L2. cDC2 has a separate
  FCER1A/CD1C/CLEC10A/CD1E program. pDC identity uses LILRA4, CLEC4C, IL3RA,
  TCF4, and supporting transcripts rather than relying on GZMB alone.
- NK subtypes compare the XCL1/XCL2, NCAM1, KLRC1, and GZMK program with
  FGFBP2, FCGR3A, and terminal cytotoxic markers.
- T-cell subtypes combine CD4/CD8 co-receptors with separate naive,
  lymph-node-homing, memory, and effector programs. Separating LEF1/TCF7/MAL
  from CCR7/SELL helps distinguish naive from central-memory cells. Regulatory
  identity uses FOXP3, IL2RA, CTLA4, RTKN2, and IKZF-family markers, with weaker
  support from activation-associated genes.
- MAIT identity emphasizes SLC4A10, TRAV1-2, and innate-T markers. Gamma-delta
  identity combines TRDC with gamma-chain transcripts. A missing-CD3 penalty
  helps prevent NK-shared transcripts from producing innate-T calls.

Multiple markers provide redundancy against transcript dropout. Caps limit
the influence of very highly expressed genes and abundant gene families.
These mechanisms should recover recognizable immune identities while giving
rare populations their own explicit evidence.

## Verification and limits

- `python3 check.py`: **CHECK OK**, with the required array dimensions and a
  valid 37-unit hidden layer.
- `python3 run.py audit_model.py`: deterministic and finite arrays; all 150
  marker genes present; agreement between direct clipped-program scores and
  the compiled matrix formula; correct feature/class reordering behavior.
- Sixteen hand-constructed illustrative profiles receive their intended
  labels. These profiles were used only for sanity checking, not parameter
  fitting or estimating accuracy.

No development or test cells were available, and no empirical F1, accuracy,
precision, or recall is claimed. The greatest expected uncertainty is among
nearby T-cell states, particularly CD4 naive versus central memory, and in
cells with dropout of subtype-specific transcripts. RNA alone also cannot
fully reproduce annotations that used surface proteins.
