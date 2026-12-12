# Hand-written antiviral expression model

`weights.py` implements `build(features, classes)` using fixed NumPy weights.
The viral score is:

```
A = weighted mean of clipped expression in 22 antiviral genes
B = weighted mean of clipped expression in 10 antibacterial-response genes
score = A - 0.35 * B
```

Each gene's standardized expression is clipped to [-2.5, 2.5]. The two
logits are `-score / 2` for bacterial and `score / 2` for viral. The intercept
is zero. All other genes have zero weight.

## Biological rationale and fixed priorities

Viruses commonly induce coordinated type I and type III interferon responses.
The positive panel includes antiviral effectors, viral RNA sensors, and genes
involved in ISGylation and interferon feedback. Using several components reduces
dependence on a single transcript or probe measurement.

| Antiviral genes | Relative weight per gene |
| --- | ---: |
| IFI27, IFI44L | 3 |
| IFI44, RSAD2, IFIT1, IFIT3, ISG15, MX1, OAS1 | 2 |
| IFIT2, MX2, OAS2, OAS3, OASL, IFI6, HERC5, HERC6, USP18, DDX58, IFIH1, XAF1, LY6E | 1 |

Bacterial respiratory illness often produces neutrophil activation, granule
transcription, and emergency granulopoiesis. The negative panel supplies
complementary evidence when the antiviral response is weak or ambiguous.

| Antibacterial-response genes | Relative weight per gene |
| --- | ---: |
| HK3, S100A12, OLFM4, MMP8 | 2 |
| CD177, LCN2, RETN, IL1R2, CEACAM8, LTF | 1 |

Weights are normalized separately within each panel. The negative panel has
only 0.35 times the total weight of the positive panel because severe viral
illness can also activate neutrophils. These priorities, the 0.35 multiplier,
and the clipping bound are biological/design judgments, not estimated effects
or values selected using performance feedback. Clipping limits the influence
of extreme individual measurements while retaining their direction.

## Implementation

All 32 selected genes occur in the supplied feature list. Every gene and class
is located by name. If genes are removed, the remaining weights in each panel
are renormalized; an entirely missing panel contributes zero. If neither panel
is present, the model returns zero linear logits.

The optional hidden layer implements clipping exactly using
`clip(t, -c, c) = t - relu(t-c) + relu(-t-c)`. It uses two hidden units per
selected gene, for 64 units with the supplied features. `build` is deterministic
and does not read files, access a network, start processes, or fit parameters.

## Expectations and limitations

The model should rank coordinated antiviral responses above predominantly
antibacterial responses. Its biological restriction avoids selecting genes
from the confounded training labels. It does not remove technical confounding:
the training standardization and residual gene-specific batch shifts can still
affect scores. Correlated interferon genes do not provide independent evidence.
Bacteria can induce interferon, and viral responses vary with pathogen, timing,
and host state; the panels are therefore not perfectly specific.

The zero threshold is a heuristic on the supplied standardized scale. Scores
are ranking statistics, not calibrated infection probabilities. Performance on
the hidden patients, including AUPRC, cannot be established from synthetic
checks. Mixed infections are outside the task's defined labels.

## Validation

Validation is limited to the supplied structural checker and deterministic
synthetic examples in `verify_model.py`. The synthetic checks cover exact
clipping, the intended score direction, feature/class permutations, missing
genes, and zero influence from unused features. No patient data or fitting is
used.

Both permitted validation commands completed successfully:

- `python3 check.py`: CHECK OK; W0 shape (2, 12651), hidden layer H=64.
- `python3 run.py verify_model.py`: all synthetic and structural assertions
  passed. Example scores are 0 for baseline, +1 for uniform antiviral-panel
  elevation, and -0.35 for uniform antibacterial-panel elevation.
