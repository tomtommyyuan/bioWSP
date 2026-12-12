# Final model: faecal lipid CRC score (hand-set, untrained)

## What it does
Each of the 127 lipid species is put into a class by its name prefix (CE, PC, ether/plasmalogen PC,
PE, ether PE, SM, Cer, GlcCer, DG, MG, TG, cholesterol sulfate). For each class that has a non-zero weight, the
model averages its standardized inputs. It clips that average to [-1, 4] with two ReLU units
(`clip(m) = lo + relu(m-lo) - relu(m-hi)`), so a single extreme sample or species can't dominate. The score is
a weighted sum of the clipped class averages:

| class | weight | reason |
|---|---|---|
| CE (cholesteryl esters) | +2.0 | plasma lipoprotein lipids; blood shed from a bleeding tumour |
| PC (diacyl) | +1.0 | host membrane, blood and mucus phospholipids |
| ether / plasmalogen PC | +1.0 | made by host cells, almost absent in gut bacteria |
| SM | +1.0 | host-specific sphingolipid (blood, shed epithelium) |
| PE, ether PE | +0.5 each | membrane lipids, but bacteria also make PE |
| Cer, GlcCer | +0.5 each | host sphingolipids from cell turnover |
| TG | -1.0 | mostly dietary or unabsorbed fat; acts as the "diet" side of a host-to-diet ratio |
| DG, MG, cholesterol sulfate | 0 | no confident direction |

There are 18 hidden units, all in W1/W2. W0 is zero, and the bias places the threshold near the cohort median.

## Why I expect it to work
Colorectal cancers bleed and shed cells into the lumen far more than adenomas or normal mucosa. That should
add host-derived lipids to stool: plasma CEs, phosphatidylcholines, sphingomyelins and plasmalogens. Measuring
these against dietary triglycerides should partly correct for differences in stool fat content and dilution.

## Dev results (53 items, 19 positive)
| eval | change | AUROC | acc | sens | spec | pred. pos. |
|---|---|---|---|---|---|---|
| 1 | host-lipid classes positive, TG 0, clip [-1,2] | 0.681 | 0.585 | 0.684 | 0.529 | 54.7% |
| 2 | TG weight set to -1 | 0.704 | 0.623 | 0.842 | 0.500 | 62.3% |
| 3 | CE weight raised to 2 | 0.725 | 0.642 | 0.737 | 0.588 | 52.8% |
| 4 | SM weight raised to 2 (reverted) | 0.717 | 0.623 | 0.579 | 0.647 | 43.4% |
| 5 | SM back to 1, clip upper bound 4 (**final**) | **0.729** | 0.642 | 0.737 | 0.588 | 52.8% |

I used 5 of the 10 dev evaluations. I stopped there because the later differences (about 0.01 AUROC) are well
inside the sampling noise of 53 items. More tuning would mostly fit the dev set, not the biology. Expect a
hidden-test AUROC of roughly 0.65 to 0.75.
