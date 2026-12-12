The final model is in `weights.py`. It uses 13 biological group scores and
26 fixed ReLU units. All coefficients are hand-specified; no training, fitting,
participant data, or performance feedback was used. `build()` uses only the
provided feature names, class names, constants, and NumPy.

The strongest positive contributions come from sphingomyelins,
phosphatidylcholines, and cholesterol sulfate. The hypothesis is that invasive
cancer increases the fecal contribution of epithelial membranes through turnover,
shedding, and bleeding, while altered sphingolipid and cholesterol metabolism
adds information about the malignant phenotype. These processes may be more
pronounced in cancer than in advanced adenoma, which remains a negative class.

The weights of the weighted-mean standardized abundances are:

| Group | Weight |
|---|---:|
| Cholesterol sulfate | +0.70 |
| C16 ceramide | +0.30 |
| Other ceramides | +0.05 |
| Glucosylceramides | +0.35 |
| Sphingomyelins other than d18:0 species | +0.85 |
| Dihydrosphingomyelins (d18:0) | +0.15 |
| Diacyl phosphatidylcholines | +0.80 |
| Ether phosphatidylcholines | +0.20 |
| Diacyl phosphatidylethanolamines | +0.30 |
| Ether phosphatidylethanolamines | +0.10 |
| Cholesteryl esters | +0.25 |
| Diacylglycerols | +0.10 |
| Triacylglycerols | -0.15 |

Glucosylceramides and C16 ceramide receive positive priors for membrane
remodeling and altered ceramide handling. Other ceramides receive little weight
because their roles in apoptosis and their fecal sources make the direction
uncertain. Ether lipids, phosphatidylethanolamines, and cholesteryl esters supply
weaker supporting evidence. Common saturated and monounsaturated membrane species
receive modestly higher relative weights within their groups; several odd-chain
and omega-3 annotations receive lower weights because diet and microbial sources
can complicate interpretation. Composite annotations are counted once.

Diacylglycerols receive only a small positive weight because fecal abundance is
an indirect measure of tumor lipid signaling. The small negative triglyceride
term provides a contrast between membrane enrichment and dietary/storage fat
abundance. It is a weak prior, not an assertion that every triglyceride decreases
in cancer. The single monoacylglycerol has zero weight.

Each group is averaged before applying its coefficient, so the 51 triglyceride
features cannot dominate simply by their number. For a group mean `z`, the model
uses `z - 0.85*relu(z - 1.5) + 0.85*relu(-z - 1.5)`. This leaves ordinary values
unchanged and reduces the slope to 0.15 outside [-1.5, 1.5], retaining rankings in
the tails while reducing their influence across groups. The limits and slopes
are fixed robustness choices, not fitted cutoffs. These group means and
contrasts operate on standardized inputs; they are not molecular concentration
ratios.

The CRC-minus-negative score includes an intercept of `log(37/68)`, using the
supplied class counts. This constant has no effect on AUROC. The output is an
uncalibrated ranking score; tissue biology does not establish fecal effect
directions or discrimination against adenoma. No empirical AUROC, accuracy,
sensitivity, or specificity can be claimed without the hidden evaluation.

Validation passed with `python3 check.py`: the arrays have the required shapes,
finite values, and an allowed hidden-layer size. `python3 run.py verify_model.py`
also passed checks of determinism, the reference intercept, score directions for
all 127 inputs, invariance to feature/class reordering, and tail behavior. These
checks use synthetic inputs exclusively and do not assess diagnostic performance.
