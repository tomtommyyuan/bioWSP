# Hand-written serum N-glycome model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-selected constants. It uses 27 of the 62 compositions and 54 ReLU units;
the other compositions have zero weight. There is no training, fitting,
patient-data access, external lookup, or randomness.

The main signal compares fucosylated triantennary compositions with
compositions compatible with fucosylated, bisected biantennary glycans. This
is motivated by the GlycoHCC-type branching contrast: malignant liver disease
can enrich branched, fucosylated serum glycans relative to the bisected-like
patterns associated with cirrhosis. Several sialylation states contribute,
with larger weights on abundant and consistently detected peaks.

Smaller contrasts provide corroboration:

| Contrast favoring HCC | Hand-set strength |
| --- | ---: |
| Fucosylated triantennary versus bisected-like biantennary | 1.10 |
| Tri-/tetraantennary versus common biantennary | 0.55 |
| Fucosylated versus nonfucosylated triantennary | 0.30 |
| Biantennary versus bisected-like, matched on galactose and fucose | 0.18 |
| Difucosylated versus less-fucosylated triantennary | 0.16 |
| Fucosylated versus nonfucosylated sialylated biantennary | 0.10 |
| Nonfucosylated biantennary versus bisected-like | 0.10 |
| Fucosylated versus nonfucosylated tetraantennary | 0.05 |

Each contrast subtracts two weighted pools whose coefficients separately sum
to one. These are contrasts of standardized features, not physical abundance
ratios. Their balance reduces sensitivity to a shared additive shift while
inputs remain in the central linear range. The model gives no independent
cancer signal to global agalactosylation, high mannose, or sparsely detected
compositions, whose interpretation in HCC versus cirrhosis is less specific.

The network computes `score = log(310/112) + sum(w[i] * g(x[i]))`, where
`g(x) = x - 0.85*relu(x-2.5) + 0.85*relu(-x-2.5)`.
Beyond +/-2.5 standardized units, the slope falls to 0.15. This limits the
influence of extreme peaks and low imputed values while preserving ordering
within the tails. The class logits are symmetric around zero. The supplied
class prevalence determines the intercept, which affects the zero-score
decision threshold but not AUROC.

Composition does not uniquely identify a glycan structure, bisecting residue,
fucose linkage, or carrier protein. The biological directions and all effect
sizes are hypotheses, and cirrhosis shares several of these changes. The
model is intended as an untrained ranking score; its probability scale and
performance in another centre are unvalidated. Synthetic checks can verify
implementation but cannot estimate clinical discrimination.

Validation completed successfully with `python3 check.py` and
`python3 run.py validate_model.py`. The constructed-input checks cover
determinism, finite weights, dimensions, the intercept, the intended primary
contrast direction, central-range common-offset cancellation, tail slopes,
unused-feature invariance, and feature/class reordering. No validation result
was used to select or tune a weight.
