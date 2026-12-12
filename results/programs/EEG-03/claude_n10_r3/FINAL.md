# Final model: left vs right fist motor imagery from hand-set weights

## What the model does
It is a linear model (no hidden layer). The difference logit(right) - logit(left) is

    score = -[ 1.0*mu_C3-C4_erd + 0.8*mu_CP3-CP4_erd + 0.4*mu_FC3-FC4_erd
             + 1.0*beta_C3-C4_erd + 0.8*beta_CP3-CP4_erd + 0.4*beta_FC3-FC4_erd
             + 0.15*mu_C3-C4 + 0.1*mu_CP3-CP4 + 0.15*beta_C3-C4 + 0.1*beta_CP3-CP4 ]

Half of the score goes into each logit with opposite signs, and the bias is 0. The model answers `right_fist` when the
score is above 0. The other 38 inputs get a weight of 0.

## Why I expect it to work
- When a person imagines moving one hand, the mu (8–13 Hz) and beta (13–30 Hz) rhythms weaken over the sensorimotor
  cortex on the opposite side (event-related desynchronisation, ERD). This is strongest at C3 for the right hand and
  at C4 for the left hand, a little weaker at CP3/CP4, and weaker again at FC3/FC4. So for right-fist imagery,
  left-hemisphere ERD minus right-hemisphere ERD comes out negative, and the score comes out positive.
- The main inputs are the ERD features, which compare each trial with its own pre-cue baseline. That removes most of
  the large differences between people in absolute power and absolute left/right asymmetry, which matters because
  there is no calibration on test subjects. The imagery-period asymmetry without the baseline subtraction gets only a
  small weight. It holds the same contralateral effect without the baseline noise, but it also carries a large offset
  that differs from person to person.
- The model is antisymmetric by design: mirroring the hemispheres flips the answer, and the bias is zero. That keeps
  the share of `right_fist` answers near 50%, which suits balanced accuracy.

## Dev results (720 trials, 16 persons), 4 of 10 evaluations used
| version | bal. acc | AUROC | pred. right |
|---|---|---|---|
| 1. linear, ERD lateralisation, mu weighted above beta | 0.560 | 0.583 | 51.9% |
| 2. same, each feature clipped to ±4 dB (mu) / ±3 dB (beta) with ReLUs | 0.554 | 0.580 | 52.2% |
| 3. linear, mu and beta weighted equally, C:CP:FC = 1:0.8:0.4 | 0.560 | 0.586 | 53.1% |
| 4. **final**: version 3 plus small weights on the imagery-period asymmetry | **0.561** | **0.594** | 51.0% |
(Version 4 recalls: left 0.551, right 0.571.)

The four versions are within dev noise of each other: the standard error is about ±0.02 at 720 trials. The signal is
real but modest, which is typical when motor imagery is decoded across subjects without calibration in this dataset.
Many volunteers show little or no lateralised ERD. I chose the final version on physiological grounds rather than by
searching weights against the dev set. I expect a balanced accuracy of about 0.55–0.57 on the test set.

(`t1.py` is a small helper I used to check the clipping version on made-up inputs. The final model does not use it.)
