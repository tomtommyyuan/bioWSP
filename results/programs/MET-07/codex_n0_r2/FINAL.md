# Hand-written serum metabolite model

`weights.py` implements `build(features, classes)` using NumPy. Every coefficient
is fixed by hand; no training, fitting, patient data, or external information was
used. The score for the supplied class order is:

```
logits[1] - logits[0] = 0.66 + sum(w[j] * clip(x[j], -2.5, 2.5))
```

Twenty metabolites contribute; the other 43 have zero weights. Forty ReLU units
implement the clipping exactly within the architecture in TASK.md. Inputs are
already standardized, so coefficients describe effects per standardized unit,
not concentration ratios. Feature and class positions are resolved by name.

## Biological rationale

| Evidence | Metabolites and signed coefficients |
|---|---|
| Muscle turnover and reduced muscle mass | tau-Methylhistidine +0.42; Creatinine -0.32; Creatine +0.14; pi-Methylhistidine -0.05 |
| Amino acid depletion and inflammation | Glutamine -0.28; Histidine -0.22; Tryptophan -0.18; Alanine -0.12; Glycine -0.06; Threonine -0.05 |
| Branched-chain amino acid availability | Valine, Leucine, Isoleucine: each -0.10 |
| Energy deficit and fat metabolism | 3-Hydroxybutyrate +0.24; Acetone +0.12; O-Acetylcarnitine +0.08; Carnitine -0.06 |
| Glycolysis and energy turnover | Lactate +0.16; Pyruvate +0.04; Hypoxanthine +0.06 |

The strongest direct signals combine higher tau-methylhistidine
(3-methylhistidine, released with myofibrillar protein breakdown), lower
creatinine as a possible indicator of reduced muscle mass, and higher creatine
as a possible sign of altered muscle metabolism. Dietary meat and renal
clearance complicate these interpretations. The small negative coefficient on
pi-methylhistidine (1-methylhistidine) weakly discounts a shared dietary signal;
it does not establish or fully correct dietary confounding.

Reduced glutamine and alanine can reflect increased substrate demand and
gluconeogenesis. Lower histidine and tryptophan can accompany inflammation and
poor nutritional status. Small weights on the correlated branched-chain amino
acids express a depletion hypothesis without allowing that group to dominate:
proteolysis can instead increase their circulating concentrations.

Ketones provide complementary evidence of energy deficit. Smaller contributions
from carnitine metabolism, lactate, pyruvate, and hypoxanthine represent altered
fuel use and energy turnover. These are plausible physiological associations,
not established study-specific directions. Markers with particularly uncertain
directions or strong unrelated influences are otherwise excluded.

Clipping at 2.5 standardized units limits the influence of extreme concentrations.
The bias of 0.66 approximates the log odds from the supplied 31:16 class counts;
it affects the zero-score decision threshold but leaves AUROC unchanged. Scores
are not calibrated probabilities.

## Validation and limits

Validation uses `python3 check.py` for the required sandbox, shapes, finite
values, and synthetic forward passes, plus `python3 run.py verify_model.py`
for synthetic directional scenarios, saturation, unused-feature invariance,
feature/class reordering, and deterministic construction. These checks do not
fit or select coefficients.

Both commands passed. The checker accepted all arrays and the 40-unit hidden
layer. The constructed opposite, neutral, and wasting patterns scored -1.84,
0.66, and 3.16 respectively; these are implementation checks, not performance
estimates.

The rationale is that agreement across muscle turnover, substrate depletion,
and energy deficit may rank wasting patients above other cancer patients.
Tumour type, treatment, diet, fasting, inflammation, and kidney function can
alter or reverse individual associations. No real-data performance or clinical
validity can be established here; hidden-test AUROC, accuracy, sensitivity,
specificity, and predicted-positive share are unknown.
