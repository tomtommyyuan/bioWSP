# Hand-set murmur model

**What it does.** For each auscultation site (AV, PV, TV, MV) the model computes a hand-weighted "murmur evidence" score s_L
from the nine signal summaries of that site:

| summary | weight | reason |
|---|---|---|
| power 120-200 Hz | +0.55 | turbulent flow puts sustained energy in roughly 100-400 Hz |
| power 200-400 Hz | +0.65 | same (harsher, higher-pitched murmurs) |
| power 20-60 Hz | -0.45 | relative share of low-frequency S1/S2 thump drops when murmur energy is added |
| spectral entropy | +0.30 | the spectrum gets flatter and broader |
| envelope coeff. of variation | -0.50 | sound fills systole (or diastole), so the envelope is less peaked |
| envelope autocorrelation | -0.10 | beat-to-beat pattern is slightly less crisp (weak, ambiguous) |
| power 400-800 Hz, zero crossings, 60-120 Hz | +0.10, +0.05, +0.05 | weak: murmurs reach there, but so does broadband noise |

Site multipliers are close to 1 (PV/TV 1.05, MV 1.0, AV 0.95), since paediatric murmurs such as VSD, Still's and pulmonary flow murmurs are often loudest at the left sternal border.

The visit score combines two parts:
- **Linear part:** 0.30 × the sum of s_L over the four sites. Murmurs spread to neighbouring sites, so consistent evidence across sites counts.
- **Hidden layer (H = 8):** two hinges per site, 0.6·relu(s_L − 0.8) + 0.6·relu(s_L − 1.8). These act like a soft maximum, so one strongly abnormal site raises the score even when the other sites are quiet.

The recorded-mask inputs get weight 0. When a site was not recorded, its summaries are filled with the training medians, so s_L sits near baseline and that site adds almost nothing. There are no biases, because only the ranking matters.

**Why I expect it to work.** The features point in the directions that the physics of a murmur predicts: extra mid-frequency energy, a flatter spectrum and a less peaked envelope. The weights are moderate and spread over several features that are related but carry partly separate information. That makes the model less sensitive to any one noisy summary. The weakest features (very high band, zero crossings) also respond to noise, so they get small weights.

**Testing.** I never saw the data, so I could not measure performance. `check.py` passes. I also ran `sanity.py` on inputs I built by hand:
- A visit at the median values scores about 0.
- A murmur-like pattern at any single site scores about 3.
- Mild evidence at every site scores about 3.
- A crisp, low-frequency normal recording scores −0.7.
