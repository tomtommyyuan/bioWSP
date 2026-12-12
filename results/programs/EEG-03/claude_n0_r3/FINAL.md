# Final model

**What it does.** The model scores how lopsided the drop in sensorimotor rhythm power is between the two hemispheres in each trial, then picks the side whose hand is opposite the hemisphere where the rhythm dropped.

**Inputs.** It uses only the six features that compare the left and right hemisphere *relative to the trial's own baseline* (`<band>_<L>_minus_<R>_erd_db`):

| feature | weight | clipped to |
|---|---|---|
| mu C3−C4 ERD | 1.00 | ±4 dB |
| mu CP3−CP4 ERD | 0.70 | ±4 dB |
| mu FC3−FC4 ERD | 0.35 | ±4 dB |
| beta C3−C4 ERD | 0.60 | ±3 dB |
| beta CP3−CP4 ERD | 0.40 | ±3 dB |
| beta FC3−FC4 ERD | 0.25 | ±3 dB |

**How it computes the score.**
- Each feature is clipped with two ReLU hidden units: `clip(x) = relu(x+c) − relu(x−c) − c`. That gives H = 12 hidden units, and `W0 = 0`.
- The clipped values are summed with the weights above to give a score `s`.
- The logits are `left = s/2` and `right = −s/2`. So the answer is `right_fist` when `s < 0`. There is no bias term, since the classes are about balanced (49.4% `right_fist`).

**Why I expect it to work.**
- **Contralateral ERD.** Imagining movement of one hand weakens the mu (8–13 Hz) and beta rhythms over the opposite hemisphere's sensorimotor hand area. For right-fist imagery the drop is at C3/CP3, so (C3 change − C4 change) is negative. For left-fist imagery it is positive. This is the best-established marker of which hand is being imagined.
- **Mu and C3/C4 get the most weight.** The effect is strongest in the mu band and at C3/C4 over the hand area. CP sites come next, and FC sites and beta are weaker but add independent evidence.
- **Raw power features are left out on purpose.** The `*_db` features and their left−right differences mostly reflect differences between people: skull, electrode impedance, and artefacts (C4 reaches 40 dB). Their skewed ranges, for example C3−C4 from −30 to +12 dB, show offsets between people that dwarf any task effect. With no calibration trials from a new person, these offsets cannot be removed. The ERD features subtract each trial's own pre-cue baseline, which cancels most of that offset.
- **Clipping.** Noisy, artefact-hit trials can give one feature a huge value. The clipping stops a single such feature from deciding the trial alone, so the vote is shared across sites and bands.

**Expected performance.** Accuracy at telling left from right imagery on new people with no calibration is modest in this dataset, because many people show weak or no lateralised ERD. I expect a balanced accuracy somewhat above chance, around 0.55–0.65. Nothing has been scored, since no data was available.
