# Final model

A linear model, with no hidden layer: `score = sum_j w_j * x_j`. W0 has row `after_exercise` = +w/2 and row
`before_exercise` = -w/2, and the bias is zero. Each of the 32 nonzero weights comes from what is known about how blood
changes one minute after a maximal incremental cycle test. No data was used.

## Signals, from strongest to weakest weight
- **Glycolysis end products** (largest weights): lactate +1.5 (roughly 1–2 mM at rest, 10–15 mM at exhaustion),
  pyruvate +0.9, N-lactoyl-phenylalanine +0.7 (made from lactate) and alanine +0.6.
- **TCA-cycle intermediates leaving working muscle**: succinate +0.9, malate +0.7, fumarate +0.7, 2-hydroxyglutarate
  +0.4. α-ketoglutarate, citrate, cis-aconitate and oxaloacetate get small positive weights.
- **Carnitine buffering of excess acetyl-CoA**: acetylcarnitine (CAR 2:0) +0.8, plus smaller weights on CAR 3:0, 4:0
  and 5:0. Free carnitine gets −0.4 because it is used up making acylcarnitines.
- **Breakdown of adenine nucleotides**: hypoxanthine +0.5, inosine +0.35, xanthine +0.25.
- **Small weights for other reported acute responses**: glucose, nicotinamide, pantothenate, 2-hydroxybutyrate,
  the branched-chain keto acids, noradrenaline (kept small because I am not sure the assay measures what its name says)
  and cortisol. Glutamate (taken up by muscle) and 3-hydroxybutyrate get small negative weights.

## Why I expect it to work
At exhaustion, high lactate and the related metabolites (pyruvate, Lac-Phe, alanine, succinate/malate/fumarate,
acetylcarnitine) are among the largest and most consistent changes in exercise metabolomics. Many of them are added
together, so a weak or missing measurement of one marker is made up for by the others. A value that was not quantified
is imputed near 0, which adds nothing to the score. That is neutral, not misleading.

Only the ranking matters for AUROC, so the bias is set to 0. With the scaling used here, 0 is about halfway between the
two classes, so accuracy at the cutoff score > 0 should also be reasonable.

## Limits
- I could only confirm the format: `check.py` passed on random synthetic inputs, and all 32 names in my table matched
  `features.txt`. There is no feedback on real data, so how well the model separates the classes is untested.
- I left out the glycolytic intermediates that come mainly from red blood cells (hexose and triose phosphates, 2-/3-PG)
  and the whole-blood nucleotides, because I don't know which way they move in dried whole blood.
