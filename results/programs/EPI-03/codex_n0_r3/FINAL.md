The final model is `weights.py`. Its deterministic `build(features, classes)`
returns the requested NumPy arrays, with 63 hidden ReLU units, 39 manually chosen
marker groups and 97 active promoters. It does not read files, access the network,
start processes or fit parameters. The linear matrix `W0` is zero; a small
epithelial intercept of 0.12 supplies a fallback when no marker group is active.

For each selected promoter, the model measures demethylation relative to the
median supplied in TASK.md:

`e_gene = (median - methylation) / max(median - first_percentile, 0.25)`.

The percentile constants are transcribed from the supplied unlabeled summary.
The normalization floor limits amplification of small methylation differences.
Promoters that remain nearly unmethylated throughout the cohort, such as GPC5,
SFRP2, ATOH1 and HBM, receive no weight despite their expression associations.

Each group takes a manually weighted average of its promoters' evidence, applies
a threshold and contributes to the relevant lineage logit. Separate subtype
groups can independently support the same lineage. Twenty-four groups have a
capped contribution, implemented exactly with two ReLUs; the remaining fifteen
use one ReLU each. All transformations are compiled into the allowed affine and
ReLU operations, so no external input preprocessing is needed.

The principal biological assignments are:

| Lineage | Representative evidence |
|---|---|
| Epithelial | Hepatocyte CYP8B1/CCL16, acinar CELA2B/CELA3A, lung surfactants, renal transporters, intestinal secretory genes and keratinocyte genes, in separate groups |
| Endothelial | SELE and MMRN1, supported by CD300LG; FABP4/CD300LG provide weaker capillary evidence |
| Lymphoid | Separate MS4A1/FCRL1/VPREB3 B-cell, T-cell receptor and NCR1/FGFBP2 NK-cell groups |
| Myeloid | Granulocyte defensins, FPR2/LILRA5 monocytes, TREM2 macrophages, GYPB/SLC4A1 erythroid cells and P2RY12/SMIM35 microglial support |
| Mesenchymal | FABP4 adipocytes, CCL11/VEGFD fibroblasts, KCNMB1 smooth muscle and IBSP/MEPE/UCMA osteoblastic support |
| Neural | OPALIN/MOG/ST18 oligodendrocytes; tentative GRIP1/OR14I1 neuronal and S100B/PCDH15 supporting evidence |
| Endocrine | SLC30A8 with INS/PPY for islets, INSL5/PYY/LCN15 for intestinal endocrine cells and a separate GHRL group |
| Striated muscle | Separate MYBPC3/TECRL/TNNT2 cardiac and MYH2/MYL1/MYOG skeletal groups |

The design is motivated by lineage-associated promoter hypomethylation.
Combining related markers should reduce dependence on individual ambiguous
genes, while separate subtype groups accommodate heterogeneous lineages. For
example, FABP4 alone supports adipocytes, additional vascular markers support
endothelium, and microglial evidence goes to myeloid rather than neural. TRAF1
provides weak support to both immune lineages without deciding between them.

Epithelial groups generally have stricter thresholds and smaller contributions
because there are many such groups. Other lineages receive substantial evidence
from a single coherent subtype program. These are manual choices intended to
support macro F1; the model does not use the training class frequencies as log
priors. No constants were adjusted against the synthetic checks.

Validation completed successfully:

- `python3 check.py`: accepted all array shapes, finite values, sandbox behavior
  and the 63-unit hidden layer.
- `python3 run.py audit_model.py`: checked reference-table transcription, network
  arithmetic including caps, determinism, feature/class reordering and ignored
  features. All 37 constructed marker examples spanning the eight classes passed,
  as did the shared adipocyte/endothelial example.

These checks establish implementation consistency, not predictive performance.
No real samples or evaluation scores were available. Expression specificity does
not guarantee promoter-methylation specificity; neuronal and fibroblast evidence
is particularly limited, and some epithelial subtypes lack direct markers.
The supplied marginal summaries cannot establish class-conditional behavior or
marker covariance. Any eventual score has the proxy-split and transductive
coverage-QC limitations described in TASK.md.
