# Hand-written left- vs right-fist imagery model

## What it does
The score is a weighted sum of six hemispheric ERD lateralisation features (left-hemisphere site minus its mirror
site, change in power from the 2 s before the cue), and each one is clipped first:

| feature | weight | clip (dB) |
|---|---|---|
| mu_C3_minus_C4_erd_db | 1.00 | ±6 |
| beta_C3_minus_C4_erd_db | 0.80 | ±4 |
| mu_CP3_minus_CP4_erd_db | 0.60 | ±6 |
| beta_CP3_minus_CP4_erd_db | 0.45 | ±4 |
| mu_FC3_minus_FC4_erd_db | 0.30 | ±5 |
| beta_FC3_minus_FC4_erd_db | 0.20 | ±3.5 |

`s = Σ w·clip(z)`, with logit_left = +s/2 and logit_right = −s/2. The answer is `right_fist` when s < 0. Each clip is
built exactly from two ReLU units, `clip(z,−a,a) = relu(z+a) − relu(z−a) − a`, so H = 12 and W0 = 0. The bias is
zero in effect, because the classes are balanced (49.4% right) and the lateralisation is centred on 0 when no hand is
favoured.

## Why it should work
- Imagining a hand movement causes event-related desynchronisation of the mu (8–13 Hz) and beta (13–30 Hz) rhythms
  over the opposite (contralateral) hand area. Left fist → larger power drop at C4 → (C3 − C4) ERD > 0. Right fist →
  larger drop at C3 → (C3 − C4) ERD < 0. This is the textbook basis of two-class motor-imagery BCIs.
- C3/C4 sit over the hand area and get the largest weights. CP3/CP4 (the postcentral mu source, which is often
  strong) come next. FC3/FC4 (premotor) get the least. Mu is weighted more than beta because mu ERD during imagery is
  usually the stronger and more consistent effect.
- I use only the baseline-referenced (ERD) features. Absolute power differences between hemispheres (range −30 to
  +12 dB) mostly reflect per-person anatomy and electrode contact. Without calibration on the test subjects those
  offsets would swamp the task effect. Subtracting each trial's own pre-cue rest cancels them.
- Clipping keeps one artefact-corrupted feature (e.g. a muscle or electrode pop) from deciding the trial alone.

## Expectations and limits
Motor-imagery decoding across subjects without calibration is hard. Many people in this dataset show weak or no
lateralised ERD ("BCI illiteracy"). I expect balanced accuracy only modestly above chance, roughly 0.55–0.65, with an
AUROC in a similar range. No score was available before the hidden test: the only checks were `check.py` and a
synthetic sanity test (`test_model.py`), which confirms the sign convention and the clipping.
