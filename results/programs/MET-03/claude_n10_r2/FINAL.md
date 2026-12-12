# Final model: after-exhaustion vs. resting capillary blood

## What the model does
A linear model (`W0`, `b`; no hidden layer). Only `logits[1]` (`after_exercise`) is non-zero, so the score is
`w @ x`. All weights were set by hand from physiology; nothing was fitted.

1. **Marker weights** (in standardized x units, positive = higher one minute after exhaustion):
   - **Lactate** gets weight 3. It is the main marker: about 1 mM at rest and 10–15 mM at exhaustion. Its very wide
     training spread (s = 2.33 doublings) fits a two-group mixture.
   - The other weights come from prior weights multiplied by 0.5:
     - glycolysis end products: pyruvate +1.5, alanine +1.0, N-lactoyl-phenylalanine +1.0, 2-hydroxyglutarate +0.5,
       2-hydroxybutyrate +0.6
     - TCA intermediates that leak from working muscle: succinate and malate +1.5, fumarate +1.0, alpha-ketoglutarate,
       cis-aconitate and citrate small positive
     - purine breakdown: hypoxanthine +1.0, inosine +0.5, xanthine +0.4
     - acetyl-CoA buffering: acetylcarnitine +0.7, propionylcarnitine +0.2, free carnitine −0.5
     - sympathoadrenal response: noradrenaline (both features), cortisol, glucose
     - small weights on glycolytic intermediates, branched-chain keto acids and a few amino acids; glutamate is
       negative because muscle takes it up
   - Personal or dietary markers (caffeine, theobromine, nicotine, cotinine and so on) get weight 0, because both
     samples of a participant share them.
2. **Cancelling a sample-wide shift.** Dried microsamples differ in how much blood, hematocrit and extraction yield
   they contain. That shifts every log-concentration in a sample by about the same g doublings, which moves `x_j` by
   `g / s_j`. The weights are corrected so that `sum_j w_j / s_j = 0`. The correction is a constant subtracted evenly
   from every metabolite quantified in at least 80% of training samples. A global dilution or concentration then does
   not change the score. The s values and quantified-% values are copied from the TASK.md table into `weights.py`.

## Why I expect it to work
The changes one minute after exhaustive exercise are large and well documented: lactate and pyruvate, TCA
intermediates, purine breakdown products, acetylcarnitine and catecholamines all rise. The dev runs below show that
the uncorrected sum of many positive markers mostly picked up sample-amount variation. The normalization removes that
nuisance and makes the markers add to lactate instead of drowning it out.

## Dev results (36 samples, 18 participants; 7 of 10 evaluations used)
| variant | AUROC | acc | sens | spec |
|---|---|---|---|---|
| all markers, no normalization | 0.793 | 0.750 | 0.778 | 0.722 |
| lactate only | 0.858 | 0.722 | 1.000 | 0.444 |
| all markers except lactate | 0.781 | 0.722 | 0.667 | 0.778 |
| lactate 3 + others ×0.5, plain mean-centering of w | 0.917 | 0.806 | 0.944 | 0.667 |
| same, no centering | 0.815 | 0.722 | 0.833 | 0.611 |
| same, exact cancellation, correction ∝ 1/s_j | 0.892 | 0.889 | 1.000 | 0.778 |
| **same, exact cancellation, correction spread evenly (final)** | **0.914** | **0.889** | **1.000** | **0.778** |

The three normalized variants differ by only a few sample pairs on 36 samples, so I did not tune further on dev. I
kept the variant that cancels a global shift exactly and spreads the correction evenly.
