# Hand-written model: left vs right fist motor imagery

## What it does
The right-fist score is a weighted sum of the left-minus-right hemispheric **ERD differences**, with the sign flipped. Each difference is clipped first:

    s = -[ 1.0·clip(mu_C3−C4_erd, ±6) + 0.6·clip(mu_CP3−CP4_erd, ±6) + 0.3·clip(mu_FC3−FC4_erd, ±6)
         + 0.6·clip(beta_C3−C4_erd, ±4) + 0.4·clip(beta_CP3−CP4_erd, ±4) + 0.2·clip(beta_FC3−FC4_erd, ±4) ]
    logits = [-s/2, +s/2]   (right_fist when s > 0); bias 0

Each clip is built exactly from ReLUs: clip(z) = z − relu(z−c) + relu(−z−c). The linear part is in `W0`, and the two
ReLUs per feature make up the hidden layer (H = 12).

## Why I expect it to work
- When a person imagines moving one hand, the mu and beta rhythms weaken (event-related desynchronisation) over the
  sensorimotor cortex on the opposite side: C3 for the right hand, C4 for the left. So in a right-fist trial C3
  desynchronises more than C4 and (C3 − C4) ERD goes negative. In a left-fist trial it goes positive. This
  lateralised ERD is the best-known marker of hand motor imagery.
- The weights follow how strong the effect usually is at each site. It is largest at C3/C4, and it is still clear at
  CP3/CP4 because hand areas often lie slightly posterior. It is weaker at FC3/FC4. Mu weighs more than beta because
  mu ERD is usually the more reliable signal.
- I use the ERD versions (imagery minus the 2 s of rest before the cue) and not the raw power differences. Each
  person has a large fixed left/right power asymmetry from anatomy and electrode contact (raw C3−C4 runs from −30 to
  +12 dB), and the model must work on new people with no calibration. Subtracting each trial's own pre-cue baseline
  removes most of that offset.
- The clipping (±6 dB for mu, ±4 dB for beta) stops one channel with an artefact from deciding a trial on its own,
  since no artefacts are removed upstream.
- The bias is 0: the task is symmetric and the classes are close to balanced (49.4% right).

## Expected performance
Motor imagery classification across subjects in this dataset with no calibration is hard. Many people show little
lateralised ERD. I expect balanced accuracy above chance but modest, roughly 0.55–0.65.

## Checks run
`python3 check.py` passes. `sanity.py`, run through `run.py`, confirms the behaviour on constructed inputs: ERD at C3
gives right_fist, ERD at C4 gives left_fist, and a huge artefact is clipped.
