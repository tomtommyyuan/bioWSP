# Final model

A hand-set **linear** model (no hidden layer). Only the `wasting` logit has weights, so
score = w · x + b.

## Weights
- **Every metabolite gets a small positive base weight of +0.10.** Cancer cachexia is a
  whole-body catabolic state: with muscle protein breakdown, inflammation and energy wasting,
  most metabolites in an NMR panel like this one go up together. Spreading weight across all
  of them captures that shared "catabolic load" axis, which is the most robust signal, and
  averages out noise from any single metabolite.
- **Extra weight goes to the markers with the strongest mechanistic case:**
  - inflammation / tryptophan–kynurenine pathway: quinolinate (largest weight, 0.65 in total)
  - branched-chain amino acids and their catabolite: valine, leucine, isoleucine,
    3-hydroxyisovalerate
  - markers of muscle and myofibrillar breakdown: creatine, tau-/pi-methylhistidine
  - amino acids released by proteolysis: glutamine, alanine, pyroglutamate, threonine,
    tyrosine, serine, asparagine, glycine, plus smaller weights on other amino-acid catabolites
  - one-carbon metabolism / amines: N,N-dimethylglycine, dimethylamine, ethanolamine, creatinine,
    hippurate
  - energy metabolism: glucose, ketone bodies (3-hydroxybutyrate, acetone), succinate,
    adipate, cis-aconitate
- **Compounds that mostly come from diet or xenobiotics get less weight (0.05):** sucrose,
  tartrate, xylose, trigonelline, TMAO, 1,6-anhydroglucose and trans-aconitate, since they
  say little about wasting.
- **Bias:** shifted upward, so that about two thirds of typical patients score positive. This
  matches the roughly 66% prevalence in training. It affects only the accuracy, sensitivity
  and specificity numbers, not AUROC.

## Why I expect it to work
Published NMR metabolomics of cancer cachexia (the 63-metabolite panel matches the
well-known cachexia dataset) shows that wasting patients have higher levels of most measured
metabolites. The clearest differences are in quinolinate, valine, leucine,
N,N-dimethylglycine, glutamine, dimethylamine, pyroglutamate, creatine, alanine and
3-hydroxyisovalerate. A broad all-positive sum with extra weight on these markers is a
low-variance ranking rule, which suits a test set of only 15 patients.

## Caveats
- The model was never checked on real data. `check.py` only confirmed the shapes and that
  it runs on random inputs: 66 of 100 synthetic inputs were predicted `wasting`.
- The bias assumes the features are roughly independent. If metabolites are as strongly
  correlated as I expect, the scores spread more widely and the share predicted positive will
  differ from two thirds.
