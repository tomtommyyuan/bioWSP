# Final model: hand-set linear score for cancer-associated muscle wasting

`weights.py` builds a linear model with no hidden layer. Every weight is a constant I chose from prior knowledge. Nothing was fitted.

## What it does
- **Shared base weight:** every metabolite gets a small positive weight (+0.08). Concentrations in this kind of NMR panel rise and fall together with overall analyte load, and wasting patients tend to show higher levels across most metabolites.
- **Extra weight for catabolic markers:**
  - **Muscle protein breakdown:**
    - the branched-chain amino acids valine, leucine and isoleucine, plus the leucine breakdown product 3-hydroxyisovalerate
    - the muscle-protein markers tau- and pi-methylhistidine
    - creatine, which leaks out of shrinking muscle
    - alanine and glutamine, which carry nitrogen out of muscle, and other free amino acids
  - **Inflammation:** quinolinate, from tryptophan breakdown along the kynurenine pathway.
  - **Disturbed energy metabolism and insulin resistance:** glucose, myo-inositol, succinate, cis-aconitate and adipate.
  - **Choline and one-carbon breakdown:** N,N-dimethylglycine and dimethylamine.
- **Slightly negative weight for diet and gut-microbe markers:** hippurate, sucrose, tartrate, trigonelline, xylose and 1,6-anhydroglucose. These reflect food intake, which falls in wasting.
- **Scaling and bias:** the weight vector is rescaled to norm 1.5 and split as ±w/2 across the two logits. The bias of ±0.35 per logit puts the score's offset near the prior log-odds of wasting (31/16 in training, about +0.66).

## Why I expect it to work
Cachexia is a net catabolic state: muscle protein breaks down, inflammation is active and glucose and lipid handling go wrong. That pushes up the circulating amino acids and the muscle and inflammation markers weighted above. Because the score is a broad positive sum, it is fairly robust when there are few patients. I would not trust it on its own outside this study.

## Dev results
I made one `eval_dev.py` call, on the final weights shown here (15 patients, 9 positive):

AUROC 0.944, accuracy 0.800, sensitivity 0.667, specificity 1.000, predicted positive 40.0%.

The cutoff at score > 0 is conservative: it flags 40% of patients as wasting, against 60% wasting in the dev set. I left the bias as it was rather than tuning it on dev. Moving the cutoff would change accuracy, sensitivity and specificity, but not AUROC.
