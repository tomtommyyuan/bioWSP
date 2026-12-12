The model in `weights.py` is a deterministic, hand-written additive score using
19 of the 63 standardized serum metabolites. Every coefficient is specified in
the source; the other 44 metabolites have zero weight. No weights were fitted,
and no patient data were accessed.

Its score is `log(31/16) + sum(weight * clip(x, -2.5, 2.5))`. A 38-unit ReLU
layer implements the clipping within the required architecture. Each feature's
contribution saturates beyond 2.5 standard deviations to reduce sensitivity to
extreme concentrations. The two logits are minus and plus half the score. The
intercept reflects the provided class counts and has no effect on ranking.

The strongest positive feature is tau-methylhistidine (3-methylhistidine), a
product of myofibrillar protein turnover. Higher creatine and lower creatinine
provide additional, imperfect evidence of muscle disruption and reduced muscle
mass. A small negative pi-methylhistidine coefficient is a heuristic counterweight
for dietary meat exposure; it is not a measured dietary adjustment.

Lower histidine, glutamine, tryptophan, alanine and several essential amino acids
increase the score, reflecting the hypothesis that sustained catabolism,
inflammation and substrate consumption deplete circulating amino-acid pools.
The three branched-chain amino acids share a moderate total weight because they
are correlated and can instead increase with proteolysis or insulin resistance.
Higher lactate provides supporting evidence of glycolytic stress. Ketones and
acetylcarnitine receive small positive weights for altered energy metabolism;
quinolinate and hypoxanthine receive small positive weights for inflammatory
tryptophan metabolism and purine turnover.

The expected ranking signal comes from agreement among these biological
processes. Serum concentrations also depend on diet, renal function, tumour
biology and treatment. Ketogenesis can be impaired in cachexia, and amino-acid
directions are context dependent, so these are deliberately tentative supporting
signals. The score is not an empirically calibrated probability. There is no
patient-level performance feedback, and no AUROC or clinical accuracy is claimed.

Validation: `python3 check.py` passed the sandbox, array-shape/value and synthetic
inference checks. It confirmed `W0` has shape `(2, 63)` and the hidden layer has
38 units. These checks establish implementation validity, not predictive quality.
