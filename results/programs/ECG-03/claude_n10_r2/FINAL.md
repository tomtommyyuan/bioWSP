# Hand-written MI-statement model (PTB-XL, ECGdeli features)

## What the model does
`weights.py` builds a one-hidden-layer model (H = 62 ReLU units plus 17 linear terms). Nothing was trained or
fitted. Every unit is an evidence rule written in mV or ms, with a weight I chose by hand. The class-0 logit is
always 0, so the score is the class-1 logit, a sum of evidence for an infarction pattern.

1. **Loss of the septal/anterior r wave (V1–V3).** In these leads the main deflection is usually the S wave, so
   `Q_Amp` holds the small initial r. When the r is missing (QS) or replaced by a q, `Q_Amp` is about 0 or negative.
   The rules are `relu(thr - Q_Amp)`, capped by a second unit. The cap stops the negative S before an RBBB R' from
   running away. A positive dominant R in V1/V2 (RBBB) or a tall R in V3 counts against an infarction.
2. **Pathological Q waves or QS complexes** in I, II, III, aVL, aVF, V4, V5 and V6: `relu(-R - k*Q - c)`, capped.
   When R is positive this fires if the q is deeper than about R/k (k = 3 in the limb leads, 4 in the precordial
   leads). When the main deflection is negative with no initial r (QS or Qr), it fires in proportion to its depth.
3. **QR/Qr complexes:** a positive `S_Amp` (an r after a negative main deflection) in the inferior, lateral and
   V4–V6 leads, capped.
4. **Poor R-wave progression:** a small R in V4, capped.
5. **ST elevation** above each lead's usual level in V2–V4, II, III and aVF, plus pooled I+aVL and V5+V6. These
   weights are small because ECGdeli's Gaussian-fit ST values are noisy.
6. **T-wave inversion** in leads where T is normally upright (I, II, III, aVL, aVF, V2–V6), and an upright T in aVR.
7. **Graded linear terms** to order the many records where no rule fires: a smaller r in V1–V3, lower T waves
   (I, II, aVF, aVL, V3–V6), a smaller R or deeper q in aVF/III, smaller R in V3/V4, and a slightly wider QRS. Each
   is centred on the training median from TASK.md.

The bias puts the median record at about -2.3, so roughly 30% of records score above 0.

## Why it should work
Most MI statements in PTB-XL describe established inferior or anteroseptal infarctions. Their main ECG signs are
pathological Q waves or QS complexes, lost r waves in V1–V3, poor R progression and leftover ST/T changes, and
the rules encode exactly these. The main false positives come from mimics: LBBB, LVH and other ST/T changes, which
the dataset labels negative. The capped rules and RBBB checks reduce these, but they remain the biggest source of
error.

## Dev results (fold 9, 2,183 records), in order of the changes
| step | change | AUROC | AUPRC |
|---|---|---|---|
| 1 | first rule set | 0.746 | 0.432 |
| 2 | capped V1–V3 rules, RBBB check, ST weights halved | 0.771 | 0.484 |
| 3 | T-inversion weights halved (reverted) | 0.762 | 0.482 |
| 4 | QR/Qr (`S_Amp`) rules; ST pooled laterally | 0.775 | 0.485 |
| 5 | LVH-voltage and wide-QRS penalties (reverted) | 0.769 | 0.506 |
| 6 | capped LVH penalty only (reverted) | 0.770 | 0.494 |
| 7 | graded linear terms | 0.787 | 0.501 |
| 8 | stronger, centred linear terms + QRS width | 0.789 | 0.508 |
| 9 | **final**: more linear terms (V1 r, III q, aVL T, R in V3/V4) | **0.795** | **0.513** |

Final dev scores: AUROC 0.7947, AUPRC 0.5131, sensitivity 0.630, specificity 0.805, predicted positive 30.3%.
I used 9 of the 10 dev evaluations. Because I compared these runs on dev, the dev AUROC is slightly optimistic;
I expect the test AUROC to be around 0.78–0.79.

`probe.py` is a helper that runs the model on hand-built synthetic records (median record, inferior QS, LAFB,
anterior QS, LVH strain). It is not part of the model.
