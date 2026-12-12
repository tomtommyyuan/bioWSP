# Final hand-written disorder model

The final model is `weights.py`, with `build(features, classes)` returning
`filters`, `V`, and `b`. It has 21 filters of widths 9–31, using no pooling,
mean pooling, or max pooling within the permitted limits. The exact final
model passed `python3 check.py`; its reported SHA-256 prefix is
`80800df20a7b`.

## What it does

The main signal combines a hand-set side-chain packing scale (75%) with the
published TOP-IDP amino-acid disorder propensity scale (25%). Cysteine's
TOP-IDP value is explicitly replaced with a negative propensity because
cysteines often stabilize metal-binding and disulfide-rich structures. The
packing scale is a biological heuristic, not a fitted or published parameter
table: bulky hydrophobic residues favor order, while small polar residues
and glycine favor flexibility. It also reduces the disorder contribution of
charged residues that can occur in stable helices.

A 31-residue convolution followed by a 65-residue mean pool gives the main
signal a 95-residue receptive field. Paired positive and negative filters
preserve the signed propensity through ReLU, using
`relu(x) - relu(-x) = x`. Broad context helps distinguish an extended
disordered region from a short polar loop in a folded domain.

The remaining filters provide more local corrections:

- Dense hydrophobic patches and cysteine clusters favor order.
- Net charge of either sign and unusually high total charge favor disorder.
- Excess proline, glycine/serine, and glutamine/asparagine favor disorder.
- Strong enrichment of individual disorder-associated amino acids provides
  a simple approximation to low sequence complexity.
- A four-heptad hydrophobic pattern favors coiled-coil structure. Proline
  and glycine weaken this signal; a seven-residue max pool handles phase.
- Missing neighbors give a small disorder bonus at actual sequence termini.

The ordered score is zero; the disordered score is a weighted sum of these
features with a fixed intercept of -0.6. The score is for ranking, not a
calibrated probability. No threshold was adjusted to improve the reported
sensitivity or specificity.

All constants were written by hand. Building the model is deterministic and
uses NumPy without file access, network access, subprocesses, or randomness.
No optimizer, gradient calculation, or regression was used, including on
synthetic inputs. No real protein sequences or per-residue labels were
inspected. Aggregate dev results were used to select among hand-written
model variants.

## Dev evaluations

All 10 permitted evaluations were used. Each scored 14,846 residues with
known labels. Higher AUPRC was the selection criterion.

| Call | Variant | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | TOP-IDP baseline with mixed context windows | 0.8857 | 0.9032 | 0.8104 | 0.8810 |
| 2 | Add cysteine clusters, total charge, coiled coils, and termini | 0.8852 | 0.9037 | 0.8145 | 0.8809 |
| 3 | Put more weight on broad composition context | 0.8934 | 0.9079 | 0.8176 | 0.8954 |
| 4 | Use broad context for the entire main propensity signal | 0.9001 | 0.9102 | 0.8049 | 0.9071 |
| 5 | Also broaden pooling for the local corrections | 0.8986 | 0.9045 | 0.8077 | 0.9226 |
| 6 | Restore local corrections; add nearby folding-core support | 0.8982 | 0.9075 | 0.7999 | 0.9096 |
| 7 | Return to call 4; blend in 25% packing propensity | 0.9073 | 0.9147 | 0.7691 | 0.9629 |
| 8 | Equal TOP-IDP and packing contributions | 0.9116 | 0.9173 | 0.7062 | 0.9827 |
| 9 | Packing propensity alone for the main signal | 0.9117 | 0.9180 | 0.4179 | 0.9964 |
| 10 | **Final: 25% TOP-IDP, 75% packing** | **0.9131** | **0.9185** | **0.5653** | **0.9910** |

The final model improves dev AUPRC by 0.0274 over the first model. Its fixed
decision threshold is conservative; the task's objective is the ranking
measured by AUPRC. These are dev results, not a hidden-test estimate.

## Synthetic verification

`python3 run.py probe_model.py` evaluates invented sequences without changing
any weights. Final interior mean score differences include:

| Invented sequence type | Disordered minus ordered score |
| --- | ---: |
| Charged/proline/serine tail | 1.093 |
| Polar uncharged repeat | 0.925 |
| Proline-disrupted heptad repeat | 0.506 |
| Leucine heptad repeat | -0.172 |
| Cysteine-rich polar segment | -1.386 |
| Hydrophobic segment | -6.420 |

All 20 single-residue inputs also produced finite scores. These probes check
biological plausibility and edge-case execution; they are not training data.
