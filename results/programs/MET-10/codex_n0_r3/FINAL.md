# Fixed fecal lipid model

`weights.py` implements `build(features, classes)` using NumPy. It returns a
127-input residual ReLU model with 64 hidden units. Every coefficient is fixed
by hand; construction uses only feature names, class names, and the supplied
class counts. There is no training, optimization, file access, network access,
process execution, or randomness in `build()`.

The CRC logit is a weighted sum of 32 scalar modules, plus `log(37/68)`.
The `ctrl_or_aa` logit is zero. Advanced adenomas remain in the negative class.
The intercept sets a conservative score origin and does not affect ranking.
The resulting score is not a calibrated probability.

| Signal | Total coefficient before tail attenuation |
|---|---:|
| Seven ceramides, weighted individually | +1.20 |
| Two glucosylceramides, weighted individually | +0.60 |
| Cholesterol sulfate | +0.35 |
| Eight cholesteryl esters, weighted individually | +0.40 |
| Six diacyl phosphatidylethanolamines, weighted individually | +0.30 |
| Mean diacyl phosphatidylcholine | +0.10 |
| Mean sphingomyelin | +0.10 |
| Mean ether phosphatidylcholine | +0.05 |
| Mean ether phosphatidylethanolamine | +0.05 |
| Mean diacylglycerol | +0.10 |
| Mean triacylglycerol | -0.15 |
| Mean ceramide minus mean sphingomyelin | +0.20 |
| Mean diacyl PE minus mean diacyl PC | +0.10 |

The primary hypothesis is that malignant epithelial turnover and altered
sphingolipid metabolism can increase fecal ceramides and glucosylceramides.
The C16 ceramide receives the strongest individual ceramide coefficient,
motivated by CerS6-associated remodeling. Tissue ceramide signaling and fecal
ceramide abundance are distinct measurements: these weights do not interpret
every ceramide as intrinsically tumor-promoting.

Smaller positive cholesterol weights represent possible changes in cholesterol
handling and sulfation. Membrane phospholipids supply weaker evidence of
epithelial shedding and turnover. The small negative triglyceride weight is a
tentative depletion/remodeling prior; stool triglycerides also reflect diet
and absorption, so the 51 triglyceride measurements share one small weight.
The single monoacylglycerol receives zero weight because its direction is
unclear. Ether lipids and ambiguous combined species get modest, shared
influence rather than separate weights for unresolved molecular identities.

Family means prevent large measured families from dominating by feature count.
The two family contrasts describe relative standardized abundance patterns;
they are not concentration ratios or direct measurements of enzyme activity.
Broad membrane signals remain weak because adenomas and inflammation may
also alter these lipids.

For each module value `t`, the model applies
`r(t) = 0.1*t + 0.9*clip(t, -2, 2)`.
Two ReLU units implement this exactly alongside the linear branch. Tail slopes
are reduced tenfold, limiting the influence of extreme values while preserving
ordering within the tails. Higher-priority lipids receive this transformation
individually; the weaker family signals receive it after averaging.

The expected benefit depends on these biological directions carrying over to
feces and distinguishing CRC from both controls and advanced adenomas.
These are uncertain priors, not associations established in this study.
No participant data or scoring feedback were accessed, so AUROC, accuracy,
sensitivity, specificity, and predicted-positive fraction are unknown.

Validation uses `python3 check.py` and the fixed synthetic checks in
`python3 run.py verify_model.py`. Synthetic checks cover dimensions, finite
values, deterministic construction, feature and class reordering, the ReLU
formula, the intended ceramide direction, and tail attenuation. They do not
measure predictive performance or select weights.

Both commands passed. The supplied checker reported `CHECK OK`, with `W0`
shape `(2, 127)` and hidden layer `H=64`. Its random synthetic classifications
were not used to revise the model or interpreted as study performance.
