# Faecal host-lipid index for colorectal cancer (hand-set, untrained)

## What the model does
- Each of the 127 lipid species is assigned to a family using only its name: diacyl PC, PE,
  ether/plasmalogen PC/PE, SM (d18:1/d18:2), dihydro-SM (d18:0), Cer, GlcCer, PUFA CE (20:4/20:5/22:4/22:5/22:6),
  other CE, cholesterol sulfate, TG, DG and MG.
- For each family the model takes the mean of its standardized inputs, s_g. It then caps that mean at +2 with
  one hidden ReLU unit per family (min(s, 2) = s − relu(s − 2), so H = 11), and adds the families together with
  positive weights. score = Σ w_g·min(s_g, 2) + bias.
- Weights: PC 1.0, SM 0.9, PE 0.8, ether/plasmalogen 0.8, PUFA-CE 0.8, CE 0.5, Cer 0.5, GlcCer 0.5,
  dihydro-SM 0.4, TG 0.15, cholesterol sulfate 0.1, DG and MG 0.
- The bias puts score = 0 where every family mean is −0.10 (the medians are around −0.3). This should flag
  roughly the upper third of participants as positive, close to the training prevalence of 35%. AUROC does not
  depend on the bias.

## Why I expect it to work
- Carcinomas bleed (occult blood) and shed many epithelial cells into the lumen. Advanced adenomas and normal
  mucosa do this much less. This is the same signal faecal immunochemical tests use. Blood and shed cells carry
  host lipids into stool: lipoprotein and erythrocyte phospholipids (PC, PE, plasmalogens), sphingomyelin,
  ceramides and glucosylceramides from membranes, and plasma-type PUFA cholesteryl esters. Changes in
  sphingolipid and ceramide metabolism in tumour tissue push the same way.
- The table shows these species are strongly right-skewed: the median is about −0.3 and the 99th percentile is
  +4 to +6. That fits a subgroup of participants with a large extra supply of host lipid, which is what a
  bleeding tumour would produce.
- Faecal TG, DG and MG mostly reflect diet and bacterial lipolysis, so they get little or no weight.
- Averaging within each family reduces noise from single species. Capping each family stops one extreme family
  (for example one unusual meal) from dominating the ranking.

## Caveats
- I couldn't validate this: there is no data and no feedback. `check.py` only confirms the shapes and that the
  model runs.
- The signs and sizes of the weights are prior beliefs. If the deposited normalization removes total-lipid
  differences (for example by normalizing each sample to its own total), the bleeding signal may be weaker than
  I assume.
