# Hand-written CRC lipid score

`weights.py` provides `build(features, classes)` with deterministic NumPy
weights for the specified model. It distinguishes `crc` from `ctrl_or_aa`;
advanced adenomas remain negative. Construction uses only the supplied names
and fixed constants, with no training, fitting, file access, network, or
process creation inside `build()`.

The score combines 13 lipid groups. Each multi-species group is an equal-weight
average of its standardized inputs. This prevents the large triglyceride panel
from dominating simply because more triglycerides were measured. Unresolved
isomer mixtures are treated as the single input actually measured.

| Input group | Total score coefficient |
| --- | ---: |
| Cholesterol sulfate | +1.25 |
| Sphingomyelins | +0.85 |
| Diacyl phosphatidylcholines | +0.75 |
| Glucosylceramides | +0.45 |
| Cholesteryl esters | +0.45 |
| Ether phosphatidylcholines, including plasmalogens | +0.20 |
| Diacyl phosphatidylethanolamines | +0.20 |
| Ceramide d18:1/16:0 | +0.15 |
| Ether phosphatidylethanolamines, including plasmalogens | +0.10 |
| Diacylglycerols | +0.10 |
| Ceramide d18:1/18:0 | -0.05 |
| Remaining ceramides, with C20–C24 acyl chains | -0.20 |
| Triglycerides | -0.25 |
| Monoacylglycerol 18:0 [MG(18:0/0:0/0:0)] | 0.00 |

The biological hypothesis is that invasive cancer can produce a fecal signal
from altered sterol sulfation, sphingolipid turnover, and release of host-cell
membranes. Cholesterol sulfate receives the strongest individual weight because
cholesterol sulfation can participate in tumor signaling and immune evasion.
Positive sphingomyelin and glucosylceramide contributions, together with a small
negative contribution from longer-chain ceramides, encode a possible shift away
from ceramide-generating breakdown toward accumulated or glycosylated
sphingolipids. C16 ceramide receives a separate modest positive prior because
ceramide effects depend on chain length and cellular context.

Positive phosphatidylcholine and cholesteryl-ester contributions represent
possible host-membrane shedding and altered lipid handling. Ether lipids,
phosphatidylethanolamines, and diacylglycerols have smaller weights because their
fecal concentrations also reflect microbial activity, digestion, and diet.
Triglycerides supply a weak negative adjustment for neutral dietary lipid
abundance relative to the proposed host-membrane signal. That sign is a
conservative modeling assumption, not evidence that all stool triglycerides
decrease in cancer. No negative weight is assigned merely because a lipid
contains an omega-3 or odd-chain fatty acid.

For each group average `z`, the model applies

`g(z) = z - 0.85 * relu(z - upper) + 0.85 * relu(lower - z)`.

The hinges are -1.5 and +1.5, except for cholesterol sulfate, whose hinges are
-2 and +2. Beyond these points, a group retains 15% of its original slope.
This limits the influence of extreme values while retaining their ordering.
Two ReLU units per group implement the transformation exactly, for **26 hidden
units** in total. The model uses symmetric class logits, so the class-logit
difference is the sum of the transformed group contributions plus
`log(37/68)`. This intercept uses the supplied class counts and does not affect
AUROC. Scores are not calibrated probabilities. Differences between
standardized lipid abundances are not biochemical concentration ratios.

These mechanisms motivate a candidate ranking; they do not establish the
directions or effect sizes in this particular study. Tissue and plasma lipid
changes need not carry over to stool, and adenomas can share cancer-associated
metabolic changes. The coefficients deliberately give little influence to
generic dietary and lipid-signaling features. No real participant data or
outcome feedback were available, so AUROC, accuracy, sensitivity, and specificity
cannot be estimated here.

Validation passed with `python3 check.py` for the supplied sandbox checks and
`python3 run.py verify_model.py` for synthetic checks of finite nonconstant
scores, deterministic construction, feature and class permutation invariance,
directional responses, monotonicity through the tail hinges, and family-size
normalization. These checks evaluate implementation behavior only.
