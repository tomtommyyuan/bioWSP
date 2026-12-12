# Final model

A linear model I wrote by hand in `weights.py`. Nothing was trained. The score is a
weighted average of the 63 standardized log-concentrations. Every weight is positive and
they are scaled to sum to 1. The two class logits are +score/2 and −score/2, and a small
positive bias (0.15) is added because about two thirds of patients are in the wasting class.

## Weights
- **Highest (≈0.8–1.0):** metabolites tied to muscle protein breakdown and the catabolic,
  inflammatory state of cachexia:
  - branched-chain amino acids (valine, leucine, isoleucine) and the leucine breakdown
    product 3-hydroxyisovalerate
  - alanine and glutamine, the main amino acids muscle releases when it breaks down
  - creatine, which leaks from muscle that is wasting
  - tau-methylhistidine, a marker of myofibrillar protein breakdown
  - quinolinate, from the tryptophan–kynurenine pathway, which inflammation drives
  - N,N-dimethylglycine and dimethylamine, breakdown products of choline and methylamines
- **Middle (≈0.5–0.65):** the other amino acids, TCA cycle intermediates, ketone bodies,
  carnitines and nucleotide breakdown products.
- **Lowest (≈0.1–0.35):** compounds that mostly reflect diet or gut bacteria: sucrose,
  tartrate, xylose, hippurate, trigonelline, TMAO, 1,6-anhydroglucose, trans-aconitate,
  formate and acetate.

## Why I expect it to work
In cachexia the body breaks down muscle protein faster and its overall metabolism shifts
towards catabolism, so most of these metabolites rise together in wasting patients. A
weighted average with all-positive weights captures that shared rise. It is also robust
with only about 47 patients, because no single noisy feature can dominate it. Giving extra
weight to the specific markers of muscle breakdown should sharpen the ranking, which is what
AUROC measures.

## Caveats
- I have not scored the model on any real data. The only check is `check.py` (shapes,
  values, synthetic inputs); I did not run any `run.py` tests.
- Accuracy, sensitivity and specificity depend on where the score > 0 threshold falls, and
  I chose the bias by rough reasoning. On the synthetic inputs, which are independent
  random draws, 79 of 100 come out positive, so that check says little about real data. On real patients, where the metabolites move together, I would expect roughly
  60% to be called positive.
