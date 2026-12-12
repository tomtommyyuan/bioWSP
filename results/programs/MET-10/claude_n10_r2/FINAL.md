# Final model: faecal "host-lipid" score for colorectal cancer

## What the model does
It is a linear model (`W0`, `b` only, no hidden layer). The CRC score is a weighted sum of the
standardized lipid inputs, and every weight comes from a rule based on the lipid class in the feature name:

| lipid class | weight per species (before normalization) | why |
|---|---|---|
| Cholesteryl esters `CE(...)` | 2.0; 2.6 for 18:2 / 20:4 / 22:6 | Plasma lipoprotein lipids. CE(18:2) and CE(20:4) are the main plasma CEs, so they mark blood in stool |
| Diacyl PC / PE | 1.0; 2.6 for 20:4 / 22:5 / 22:6 species | Host cell membranes and blood. Arachidonoyl and DHA phospholipids are typical of host tissue, not of diet or bacteria |
| Ether and plasmalogen PC / PE (`O-`, `P-`) | 1.0 | Host (epithelial or blood cell) membranes |
| Sphingomyelins `SM(...)` | 1.0 | Host membranes and plasma lipoproteins |
| Ceramides and GlcCer | 0.7 | Host sphingolipid turnover and shed cells |
| Cholesterol sulfate | 0 | No clear direction |
| TG / DG / MG | -0.5 in total, spread evenly | Mostly dietary fat and malabsorption. A small negative contrast, so the score measures host lipids *relative to* overall faecal fat |

The positive weights are normalized to sum to 1 and the glyceride weights to sum to -0.5. Both are then
multiplied by 2, and a bias of +0.3 is added (the inputs have medians around -0.3).

**Why I expect it to work:** colorectal tumours bleed (faecal occult blood and FIT testing rely on this)
and shed many exfoliated epithelial cells into the lumen. Both add host lipids to stool that normally
contain little of them: plasma CE, PC and SM, and membrane phospholipids rich in arachidonate,
plasmalogens and sphingolipids. Advanced adenomas bleed much less, which fits them counting as negatives
here. Dietary triglycerides add between-person variation unrelated to the tumour, so I set them against
the host-lipid signal.

## Dev results (53 participants, 19 CRC); 4 of the 10 dev evaluations used
| # | variant | AUROC | acc | sens | spec | pred. pos. |
|---|---|---|---|---|---|---|
| 1 | host lipids only (CE/PL boost 1.3, no glyceride term) | 0.689 | 0.623 | 0.579 | 0.647 | 43.4% |
| 2 | + glyceride contrast of -0.5 | 0.706 | 0.604 | 0.789 | 0.500 | 60.4% |
| 3 | + blood-specific boost x2 (CE, 20:4/22:x PL) — **final** | **0.729** | 0.660 | 0.842 | 0.559 | 58.5% |
| 4 | #3 plus a ReLU hidden layer capping each class's mean z at 1.5 | 0.721 | 0.642 | 0.789 | 0.559 | 56.6% |

I kept variant 3, the linear model. Capping did not help, and the simpler model is less likely to be
overfit. With only 53 dev items the AUROC standard error is about 0.07. The step-by-step gains are
within noise, so expect a test AUROC of roughly 0.65 to 0.75. The threshold at 0 is lenient (about 58%
predicted positive), so sensitivity is higher than specificity. That does not affect AUROC.

## Files
- `weights.py`: the final model. `CAP = None` keeps it linear; setting `CAP` to a number turns on the
  hidden layer from variant 4.
- `test_cap.py`: a check on synthetic inputs only, confirming the optional hidden layer computes
  `sum_g A_g * min(s_g, CAP)`.
