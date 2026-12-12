# Final model: faecal "blood and shed-cell lipid" score for CRC

## What it does
The score is a weighted sum of lipid-class averages. Each class average is capped at +2:

    score = sum_g w_g * min(mean_g(x), 2)

Lipid classes are assigned from the feature names, and the weights are:

| group | members | weight |
|---|---|---|
| CE | all cholesteryl esters | 1.0 |
| PC | diacyl phosphatidylcholines | 1.0 |
| SM | sphingomyelins with a d18:1, d18:2 or d17:1 base | 1.0 |
| ether | PC(O-/P-) and PE(O-/P-) plasmalogens and alkyl-ethers | 0.8 |
| PE | diacyl phosphatidylethanolamines | 0.6 |
| Cer | ceramides | 0.6 |
| GlcCer | glucosylceramides | 0.5 |
| dhSM | dihydro-sphingomyelins (d18:0) | 0.4 |
| CholS | cholesterol sulfate | 0.3 |
| TG, DG, MG | — | 0 |

How this maps onto the required format:
- The linear part `W0` holds the weighted group means.
- A hidden layer of 9 units, one per group, computes `relu(mean_g - 2)`. `W2` subtracts it, which turns the linear term into `min(mean_g, 2)`.
- Logits are ±score/2. The biases are 0, so a person at the cohort mean on every input scores 0.

## Why I expect it to work
- **Bleeding and cell shedding:** colorectal cancers bleed into the lumen and shed a lot of epithelial and immune cells. Faecal blood tests rely on the same thing. Blood brings in lipoprotein cholesteryl esters (CE 18:2, CE 20:4), plasma and red-cell PCs and SMs, and plasmalogens. Shed cells add membrane PC, PE, SM and ceramides. Normally the gut digests and absorbs these intact polar lipids and esters efficiently, so finding more of them in stool is a direct trace of a bleeding, ulcerated tumour.
- **Advanced adenomas count as negatives:** they bleed much less than cancers, so on this axis they should rank with the controls.
- **Glycerolipids left out:** TG, DG and MG in stool mostly reflect diet, malabsorption and bacterial lipolysis, so I gave them no weight rather than guess a direction.
- **Averaging over groups:** blood-derived species rise together, so averaging within a group cuts measurement noise.
- **The cap:** most inputs are strongly right-skewed (medians about −0.3, 99th percentiles at +4 to +6). Capping keeps one extreme sample or a single dominant class from deciding the ranking.

## Threshold
With biases at 0, "score > 0" means "above the cohort mean on the blood/membrane-lipid axis". Because the features are right-skewed, I'd expect roughly the top third of participants to land there, which is close to the 35% CRC rate in training. Only the ranking affects AUROC; the threshold matters only for accuracy, sensitivity and specificity.

## Checks run
- `python3 check.py` passes: shapes are valid, H = 9.
- `python3 run.py sanity.py` runs the model on constant inputs. Score is −1.86 at −0.3, 0 at 0, 6.2 at 1, and 12.4 at both 2 and 5, so the cap works.
- `check.py`'s random synthetic inputs were all called CRC. Those inputs aren't real data and I don't know how they are drawn, so this doesn't show how many real participants will be called positive.
