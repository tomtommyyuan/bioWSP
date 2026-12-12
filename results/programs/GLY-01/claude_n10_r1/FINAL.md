# Final model: HCC vs cirrhosis from the serum N-glycome

## What it does
A linear model (no hidden layer). Score = Σ w_i·x_i + 12. Each weight w_i comes from a rule applied to the
glycan composition name, which is parsed into Hex / HexNAc / dHex / NeuAc counts. Nothing was trained or fitted.

Two axes, added together:

1. **Tumour axis (pushes towards HCC).**
   - Tri- and tetra-antennary galactosylated glycans (HexNAc ≥ 5, Hex ≥ 6): +0.5 each, plus +0.5 for each
     fucose they carry. Examples are the A3F/A3F2/A4F families such as `Hex(6)HexNAc(5)dHex(1-2)NeuAc(n)` and
     `Hex(7)HexNAc(6)dHex(1)NeuAc(n)`. The prior: GnT-V/GnT-IV branching and outer-arm (sialyl-Lewis-x) fucosylation
     of liver-made acute-phase proteins rise in HCC. This is the classic "NA3Fb" marker of the GlycoHCCTest.
   - Biantennary glycans with two fucoses (`Hex(5)HexNAc(4)dHex(2)`, `…dHex(2)NeuAc(1)`), i.e. core plus
     antennary fucose: +0.6.
2. **Liver-disease severity axis, ×2 (pushes towards cirrhosis when the disease is more advanced).**
   - Neutral agalactosylated, monogalactosylated or bisected glycans, most of them IgG-type, e.g.
     `Hex(3)HexNAc(4)dHex(1)` (NGA2F), `Hex(3)HexNAc(5)dHex(1)` (NGA2FB) and `Hex(4)HexNAc(5)dHex(1)`: −1.0 if
     fucosylated, −0.5 if not. These are the GlycoCirrhoTest glycans, which go up as fibrosis advances.
   - Bisected sialylated glycans (HexNAc ≥ 5, Hex ≤ 5): −0.5.
   - Non-fucosylated sialylated biantennary glycans (A2, A1; mostly transferrin, α1-antitrypsin and other
     hepatocyte proteins): +1.0. Their share falls as liver function declines.

The reasoning behind the severity axis: in these cohorts the cirrhosis-only group is probably clinically more
advanced (often decompensated) than the HCC group, and many HCC patients have compensated or even no cirrhosis.
Glycans that track how advanced the liver disease is should therefore separate the groups in the HCC-up
direction. Every input is a within-patient relative abundance, so the model is a contrast between glycan
classes. That should make it fairly robust to differences between centres.

Groups I considered and left at 0: high-mannose (adding +0.25 changed nothing on dev), core-fucosylated
monofucosylated biantennary, hybrid and truncated glycans. I had no confident direction for any of them.

The bias (+12) only moves the threshold for "score > 0 means HCC"; it does not change the ranking or the AUROC.
The dev scores ran far below the training-median score, and I raised the bias so that a reasonable share of
patients is called HCC. The test cohort comes from another centre and may be shifted differently, so its
accuracy, sensitivity and specificity are less reliable than its AUROC.

## Dev results (126 patients, 96 HCC / 30 LC); 9 of 10 evaluations used
| # | model | AUROC | acc | sens | spec | pred HCC |
|---|---|---|---|---|---|---|
| 1 | first prior: branched/fucose up, agalacto down, A2 down, high-mannose up | 0.595 | 0.318 | 0.115 | 0.967 | 9.5% |
| 2 | tumour axis only (branched + fucose) | 0.585 | 0.333 | 0.135 | 0.967 | 11.1% |
| 3 | severity axis only | 0.582 | 0.429 | 0.344 | 0.700 | 33.3% |
| 4 | tumour + severity | 0.615 | 0.333 | 0.156 | 0.900 | 14.3% |
| 5 | same, more weight on fucose than branching | 0.604 | | | | |
| 6 | #4 + high-mannose +0.25 | 0.614 | | | | |
| 7 | #4 with severity ×2 | 0.623 | 0.318 | 0.156 | 0.833 | 15.9% |
| 8 | #7, bias +4 | 0.623 | 0.333 | 0.198 | 0.767 | 20.6% |
| 9 | **#7, bias +12 (final)** | **0.623** | 0.524 | 0.479 | 0.667 | 44.4% |

After run 9 I only tidied the code (the bias assignment and comments). The numbers are unchanged, so the file
hash differs from the one in run 9. I checked the final file with `check.py` but did not re-score it on dev.

## Caveats
The signal is modest: dev AUROC is about 0.62, and with only 30 cirrhosis patients the standard error is about
±0.06. Most of the differences between variants are within noise, so I kept the choices that have a clear prior
behind them rather than tuning further. Serum glycan differences between HCC and cirrhosis are known to be small,
because both conditions share the liver-disease glycan changes.

`show.py` is a helper I used to print the weight each feature gets; the model does not use it.
