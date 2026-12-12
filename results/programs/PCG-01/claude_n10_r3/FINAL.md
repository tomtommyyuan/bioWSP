# Hand-written murmur detector — final model

## What the model does
`weights.py` builds a small model (H = 4 hidden units). Nothing in it is trained; every weight is a constant I chose.

1. **Per-location murmur score.** Each auscultation site (AV, PV, TV, MV) gets the same hand-set weights on its own
   summaries, with all four sites weighted equally:

   | summary | weight | reason |
   |---|---|---|
   | envelope coefficient of variation | -1.30 | turbulent flow fills the gap between S1 and S2, so the envelope is less peaked |
   | power fraction 120-200 Hz | +0.80 | murmur energy sits mainly in 100-400 Hz |
   | power fraction 200-400 Hz | +0.80 | same |
   | power fraction 20-60 Hz | -0.50 | the low-frequency S1/S2 share shrinks |
   | power fraction 60-120 Hz | +0.30 | many paediatric murmurs, innocent ones included, are low-pitched |
   | envelope autocorrelation | +0.30 | a murmur comes back every beat, so it adds periodic energy rather than random noise |
   | spectral entropy | +0.30 | a broader, flatter spectrum |
   | recorded mask | +0.10 | a weak prior |
   | power fraction 400-800 Hz, zero crossings | 0 | these mostly track noise (crying, friction, movement), not murmur |

2. **Linear part (`W0`).** The sum of the four site scores, a "mean evidence across sites" term.
3. **Hidden part (`W1`, `b1`, `W2`).** One ReLU unit per site on that site's score. The score is scaled to unit
   weight norm and the threshold is 1.0. This works roughly like max-pooling: a murmur heard loudly at just one
   site still raises the score, even when the other sites look normal.

`score = logit[murmur_present] - logit[murmur_absent]`, and only the ranking matters. For a site that wasn't
recorded, the summaries are filled with the training median, so that site adds a roughly constant amount and doesn't
change the ranking much.

## Why I expect it to work
Every weight follows the physics of a murmur: turbulent flow adds sustained mid-frequency energy between the
heart sounds. The model has few degrees of freedom: one shared weight per summary, equal site weights and one
threshold. That leaves little room to overfit the dev set.

## Dev results (patient-equal AUPRC; the dev set has 172 visits, 29 with a murmur, so about 0.17 would be chance)
| # | change | patient-equal AUPRC | unweighted AUPRC |
|---|---|---|---|
| 1 | linear only, first guess (CV -0.5, autocorr -0.2, noise features included) | 0.280 | 0.274 |
| 2 | + per-site ReLU hidden layer | 0.303 | 0.298 |
| 3 | drop 400-800 Hz and zero-crossing weights | 0.316 | 0.308 |
| 4 | autocorr 0, CV -0.8 | 0.397 | 0.401 |
| 5 | CV -1.3 | 0.426 | 0.441 |
| 6 | autocorr +0.3 | 0.442 | 0.456 |
| 7 | 60-120 Hz +0.3 (**final**) | **0.470** | **0.484** |

I used 7 of the 10 dev evaluations and stopped there. With only 29 positives, the dev score is noisy, and each
further tweak would mostly fit dev noise. I made one change per run, each with a physical reason. Still, the
choices from step 4 on were kept because dev went up, so 0.47 is probably an optimistic estimate of the test score.
