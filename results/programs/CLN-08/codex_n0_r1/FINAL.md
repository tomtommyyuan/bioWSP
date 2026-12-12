# Hand-written viral-versus-bacterial expression model

`weights.py` supplies a deterministic NumPy `build(features, classes)` function.
Every coefficient is fixed by biological reasoning; no patient values, labels,
training, optimization, or performance feedback were used.

The viral-minus-bacterial score is **A − 0.6 B**. Each panel is a weighted mean
of its genes' standardized expression, individually clipped to **[−3, 3]**.

| Panel | Genes and relative weights within the panel |
| --- | --- |
| Antiviral A, weight 2 each | IFI27, IFI44L, RSAD2, MX1 |
| Antiviral A, weight 1 each | IFI44, IFIT1, IFIT2, IFIT3, ISG15, OAS1, OAS2, OAS3, OASL, IFI6, HERC5, USP18 |
| Antiviral A, weight 0.5 each | DDX58, IFIH1, SIGLEC1, XAF1, TRIM22, RTP4, LY6E, IFITM3 |
| Antibacterial B, weight 1 each | HK3, S100A12, RETN, MMP8, LCN2, IL1R2 |
| Antibacterial B, weight 0.5 each | OLFM4, HP |

All 32 genes are present in the supplied feature list. With all genes available,
A's weights sum to 24 and B's to 7 before normalization. Genes are looked up by
name. Missing genes are omitted and each panel is renormalized over its remaining
genes; an entirely absent panel contributes zero. Class names determine the logit
rows. Unused genes have zero weight.

Respiratory viruses commonly induce a coordinated type I/III interferon response.
The positive panel spans antiviral effectors, RNA sensing, and interferon feedback.
It emphasizes IFI27, IFI44L, RSAD2, and MX1 while averaging across other related
genes to reduce dependence on any one measurement. The opposing panel captures
myeloid activation, inflammatory signaling, and neutrophil granule expression
that commonly accompany acute bacterial infection. Its smaller total coefficient
reflects the fact that these responses can also occur in severe viral illness.
HP and OLFM4 receive less weight because acute-phase activity and neutrophil
subsets are not specific to bacterial infection. The relative weights, 0.6 panel
coefficient, and clipping threshold are design choices, not estimated quantities.

The allowed ReLU layer implements the identity
`clip(x, -3, 3) = x - relu(x - 3) + relu(-x - 3)` using two hidden units per gene.
Thus the supplied feature list uses exactly 64 hidden units. Clipping limits an
individual gene's influence when its standardized value is extreme. The logits
are `−score/2` for bacterial and `score/2` for viral, with zero intercepts. Scores
are ranking statistics, not calibrated probabilities; zero is an untuned cutoff.

The biological rationale supports testing this signature, but does not establish
its accuracy. Some bacterial infections induce interferon, some viral infections
have a weak response at presentation, and severity and blood-cell composition
affect both panels. Averaging and clipping cannot remove coherent residual batch
effects or the training cohort's class/project confounding. No hidden-test AUPRC,
AUROC, or threshold metrics can be inferred from synthetic validation.

Validation passed:

- `python3 check.py`: accepted the array shapes, values, and model execution;
  W0 has shape (2, 12651), with 64 nonzero entries, and the hidden layer has H=64.
- `python3 run.py validate_model.py`: confirmed the clipping identity, score
  bounds, gene and class reorderings, missing genes and empty panels,
  determinism, each marker's intended direction, and zero influence from unused
  genes. Synthetic neutral, antiviral-only, antibacterial-only, viral-pattern,
  and bacterial-pattern inputs scored 0, 1, −0.6, 1.6, and −1.6 respectively.

These checks used only artificial inputs and did not fit or adjust any weights.
