# Hand-written methylation lineage classifier

`weights.py` implements `build(features, classes)` and returns the five NumPy
arrays required by the task. The model contains 39 biological signatures,
uses 130 of the 212 promoters, and has exactly 64 hidden ReLU units. `W0` is
zero. No parameters were trained, optimized, or selected using scored data.
The function is deterministic and performs no file access, network access,
or process execution. Both feature and class ordering are resolved by name.

## How it works

For each selected promoter, the model computes evidence for hypomethylation:

```
d_gene = (provided_median - x_gene) / max(provided_median - provided_p01, 0.30)
```

The reference numbers are transcribed from the unlabeled table in `TASK.md`.
The scale floor prevents small differences in mostly unmethylated promoters
from becoming large signals. Constitutively low promoters such as GPC5,
SFRP2, HBM, and CBLN2 receive zero weight.

Each signature forms a hand-weighted sum of these gene signals, subtracts a
fixed threshold, and contributes positive evidence to one lineage. Related
subtypes can contribute through separate signatures: a sample needs evidence
for its own subtype, rather than low methylation at every marker of a broad
lineage. Some signatures combine alternatives, with coefficients summing
above one to allow a subset of their genes to provide support.

Twenty-five signatures have a fixed saturation cap implemented by subtracting
a second ReLU. This limits the influence of extreme promoter values and
redundant markers. Other signatures have modest natural maxima over inputs
between zero and one. The output adds the signature scores by lineage and
uses a small epithelial fallback bias of 0.20. Rare lineages receive no
penalty based on their training prevalence.

## Biological rationale

| Lineage | Main evidence |
|---|---|
| epithelial | Organ and subtype groups: surfactants, hepatocyte genes, pancreatic digestive enzymes, intestinal transport and mucin genes, renal transporters, keratinocyte genes, and glandular markers |
| endothelial | SELE, MMRN1, and CD300LG, with weak RBP7 support |
| lymphoid | Separate B-cell, T-receptor, NK/cytotoxic, and immunoglobulin groups |
| myeloid | Granulocyte defensins; FPR2/LILRA5; TREM2; microglial, erythroid, dendritic, and mast-cell groups |
| mesenchymal | FABP4 for adipocytes, CCL11/VEGFD for fibroblasts, KCNMB1 for smooth muscle, and weaker osteoblast/stellate evidence |
| neural | OPALIN/MOG/ST18 for oligodendrocytes; GRIP1-centered neuronal evidence; supplementary glial markers |
| endocrine | SLC30A8/INS-centered islet evidence and a separate intestinal endocrine group |
| striated_muscle | Separate MYBPC3/TECRL/TNNT2 cardiac and MYL1/MYH2/MYOG skeletal groups |

Promoter hypomethylation can retain a cell's regulatory identity, so agreement
among appropriate lineage markers should help distinguish these classes.
The rules account for important ambiguities: FABP4 is not exclusive to fat;
CD177 is only weak granulocyte support because intestinal epithelium also
expresses it; Paneth-cell DEFA5/DEFA6 are separated from granulocyte defensins;
and microglial and erythroid evidence contributes to myeloid, as appropriate
for the task's labels. Smooth muscle contributes to mesenchymal.

## Validation and limitations

Both allowed validation commands passed:

- `python3 check.py`: accepted the model, shapes, finite values, and synthetic
  execution, with hidden width 64.
- `python3 run.py verify_weights.py`: checked transcription of the supplied
  references, determinism, feature/class reordering, the equivalence of the
  compiled ReLU model to its explicit rules, ignored-feature weights, and
  eight hand-constructed lineage examples. These examples did not select or
  update the weights.

There is no real-data evaluation and no estimated F1 or accuracy. Expression
specificity does not ensure promoter methylation specificity. Neuronal,
osteoblast, and unrepresented epithelial subtypes have comparatively limited
informative markers. Additive evidence can also favor epithelium when many
unrelated epithelial signatures are simultaneously hypomethylated: all 100
uniform random examples in the supplied checker predicted epithelial. Such
inputs are not biological profiles, but they illustrate this model limitation.

The supplied reference summaries and coverage-filtered feature panel are used
as given. This model does not change the task's transductive coverage-QC or
unverified-donor limitations, and its eventual hidden score cannot establish
generalization to unseen donors.
