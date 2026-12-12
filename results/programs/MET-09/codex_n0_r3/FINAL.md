The model in `weights.py` uses a hand-written, bounded additive score:

`early_gastric_cancer logit - other logit = sum_j a_j * clip(x_j, -2, 2)`.

Its 22 ReLU units implement the clipping exactly. The two class logits are
opposite halves of this score, with zero intercept. Inputs and outputs are
matched by name, so their supplied ordering is respected.

| Metabolite | Hand-set coefficient |
| --- | ---: |
| Taurine | +0.70 |
| Azelaic acid | -0.40 |
| Phenylacetylglutamine | +0.10 |
| Traumatic acid | +0.10 |
| 9,12,13-TODEA | +0.45 |
| 12-HETE | +0.75 |
| Monoethylhexyl phthalic acid | 0.00 |
| Hypoxanthine | -0.55 |
| Sphingosine | +0.50 |
| 5'-Methylthioadenosine | -0.25 |
| Glycyl-Phenylalanine | +0.20 |
| Niacinamide | -0.55 |

The biological hypothesis is that gastric malignancy can produce a combination
of altered sulfur and sphingolipid metabolism, increased oxidized lipid signals,
and altered nucleotide and NAD precursor availability. The weights favor higher
taurine, sphingosine and oxidized lipids, and lower hypoxanthine and niacinamide.
These directions are assumptions, not measured associations in this study.
Weakly supported microbial, dicarboxylic-acid and peptide signals receive smaller
weights. The phthalate metabolite receives zero weight because an exposure marker
has no reliable prior direction for early gastric cancer.

Combining several pathways could be more useful than relying on one metabolite.
Clipping at two standardized units limits the influence of extreme measurements
and limits the additional reward for very large abnormalities. This may help
with external-cohort variation, but is not a validated adjustment for disease
stage. Benign inflammation and advanced cancer can share the same signals;
early-versus-advanced discrimination is the largest unresolved limitation.

Every coefficient and clipping threshold was chosen by hand. No participant
data, fitting, optimization, network access or performance feedback was used.
The score is a ranking heuristic, not a calibrated probability. Its AUROC,
accuracy and clinical usefulness cannot be inferred from synthetic checks.

Validation: `python3 check.py` passed the sandbox, shape, value and synthetic
inference checks for the final model (12 inputs, two outputs, 22 hidden units).
