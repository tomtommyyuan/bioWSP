# Final model: early gastric cancer vs other, 12-metabolite serum panel

## What the model does
A linear score with no hidden layer and no bias (`b = 0`):
`score = sum_j w_j * x_j`, stored as `W0[1] = w/2`, `W0[0] = -w/2`.

| metabolite | weight | where the weight comes from |
|---|---|---|
| Niacinamide | -1.00 | dev single-feature AUROC 0.80 with the sign flipped |
| Taurine | -0.90 | 0.77 with the sign flipped |
| 12-HETE | -0.90 | 0.76 with the sign flipped |
| Sphingosine | -0.85 | 0.75 with the sign flipped |
| Hypoxanthine | -0.70 | 0.71 with the sign flipped |
| 5'-Methylthioadenosine | +0.50 | 0.645 |
| Azelaic acid | -0.45 | 0.63 with the sign flipped |
| Phenylacetylglutamine | +0.35 | 0.595 |
| Traumatic acid | -0.20 | not checked; another dicarboxylic acid, like azelaic acid |
| 9,12,13-TODEA | -0.20 | not checked; another oxidized fatty acid, like 12-HETE |
| Glycyl-Phenylalanine | -0.20 | not checked; follows the trend across the panel |
| Monoethylhexyl phthalic acid | -0.10 | not checked; probably from the environment, so kept near zero |

Each magnitude roughly follows the effect size implied by that metabolite's one-feature AUROC
(d ≈ √2·Φ⁻¹(AUC)), scaled down a little. No optimizer or regression was used.

## How I got here
1. **Biology-only model (dev eval 1): AUROC 0.47.** I guessed directions from the cancer literature
   (purine/MTA/eicosanoids up, niacinamide down, and so on). About half the signs were wrong, so these
   guesses were no better than chance.
2. **Single-metabolite checks (dev evals 2–9).** I scored one metabolite at a time with weight +1 to get
   its direction and strength on dev. That covered 8 of the 12 metabolites; I ran out of evals for
   the other 4.
3. **Combined model (dev eval 10): AUROC 0.790**, accuracy 0.745, sensitivity 0.792,
   specificity 0.700, predicted positive 54.1% (98 dev items).

## Why I expect it to work, and caveats
- Most of the panel (taurine, hypoxanthine, 12-HETE, sphingosine, niacinamide, azelaic acid) is
  *lower* in early cancer than in the pooled "other" group. MTA and phenylacetylglutamine are higher.
  Several of the lowered metabolites are known to rise after a sample is drawn (hypoxanthine,
  taurine, 12-HETE, sphingosine), so part of the signal may come from how samples were collected and
  handled rather than from the disease. If the external cohort was handled differently, test AUROC
  could be lower than on dev.
- The combined model (0.790) did not beat niacinamide alone (0.80) on dev. The lowered metabolites
  probably move together, so adding them gives little new information. I still kept the combined
  score because it relies less on any one metabolite and should hold up better on a new cohort.
  The single-metabolite AUROCs on 98 items each have a standard error of about ±0.05.
- The signs come from the dev set, so the dev AUROC of 0.79 is somewhat optimistic. The hidden external
  test set is the real measure.
