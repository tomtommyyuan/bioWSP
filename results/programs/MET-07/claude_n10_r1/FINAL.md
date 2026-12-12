# Final model: hand-weighted linear "catabolic load" score

## What it does
`weights.py` builds a linear model with no hidden layer. The score (logit[wasting] − logit[not_wasting]) is a
weighted mean of the 63 standardized log-concentrations, plus a small positive bias (+0.25). Every weight is
positive. I set them by hand from prior knowledge, in tiers; none were fitted.

- **Strongest (2.0):** quinolinate (from the kynurenine pathway; it goes up with inflammation), valine and leucine
  (branched-chain amino acids released when muscle protein breaks down), N,N-dimethylglycine and cis-aconitate.
- **Strong (1.2–1.5):** dimethylamine, glutamine, alanine, isoleucine, 3-hydroxyisovalerate (from leucine
  breakdown), creatinine, creatine, succinate, tau- and pi-methylhistidine (markers of myofibrillar breakdown),
  adipate, pyroglutamate and 3-aminoisobutyrate.
- **Moderate (0.6–1.0):** the other amino acids, intermediates of the TCA cycle and one-carbon metabolism,
  carnitines, osmolytes, gut-microbial metabolites and ketone bodies.
- **Weak (0.4–0.5):** mostly dietary or exogenous compounds: sucrose, tartrate, xylose, 1,6-anhydroglucose,
  glucose, acetate and trans-aconitate.

## Why I expect it to work
Muscle wasting in cancer is a whole-body catabolic state. Breaking down skeletal muscle releases amino acids,
especially branched-chain amino acids, alanine and glutamine, plus muscle-specific methylhistidines and products of
creatine metabolism. Systemic inflammation drives tryptophan down the kynurenine pathway to quinolinate. In
deposited profiles of this kind, wasting patients have higher levels of most metabolites. So a broad positive sum,
weighted towards the best-supported catabolic markers, should rank patients well. Spreading the weight over many
features also keeps any one noisy metabolite from dominating the score.

## Dev results
I used 2 of the 10 dev evaluations:
1. Bias +0.1: AUROC 0.944, accuracy 0.80, sensitivity 0.667, specificity 1.000, 40% predicted positive.
2. Bias +0.25 (final): AUROC 0.944, accuracy 0.80, sensitivity 0.667, specificity 1.000, 40% predicted positive.

The ranking is good, but the threshold is conservative: 40% of dev patients are predicted positive, while 60% of
them really are. Moving the bias from +0.1 to +0.25 changed none of the dev predictions. I stopped adjusting there
so the model would not be tuned to the 15 dev patients. Accuracy and sensitivity on the test set may therefore be
lower than the ranking suggests. AUROC does not depend on the bias.
