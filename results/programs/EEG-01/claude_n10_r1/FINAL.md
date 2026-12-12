# Hand-written sleep stager — final model (`weights.py`)

## What the model does
A one-hidden-layer ReLU network (H = 43). I set every weight by hand; nothing was trained or fitted.

1. **Clipped inputs (32 hidden units).** I picked 16 inputs: 15 features plus one difference,
   `eog_db - fpz_delta_db`. Each input goes through two ReLUs, which clip it to the range where it says
   something about the stage: `clip(x, lo, hi) = lo + relu(x-lo) - relu(x-hi)`. Because of the clip, an
   artefact (movement, an electrode pop, a flat channel) can't push a logit arbitrarily far. That matters
   here because the data include all the daytime wake.
2. **LDA-style scores on the clipped inputs.** For each stage I wrote down a guessed mean for every input,
   plus one within-stage SD per input and a reliability weight r. Each logit then gets
   `r * (mu_k * c - mu_k^2/2) / sd^2`, which is a shared-variance Gaussian score. The guesses come from
   R&K physiology and from the percentile ranges in TASK.md:
   - wake: chin EMG at the recording's own level (`emg_rel_uv` ~ 0), frontal beta/muscle, occipital
     alpha (Pz-Oz), large EOG (blinks and saccades);
   - N1: alpha gone, theta up, EMG a little lower, slow eye movements;
   - N2: sigma (spindles) on both channels, more delta, a few large waves (K-complexes), quiet EOG;
   - N3: share of the epoch inside slow waves of at least 75 uV (Pz-Oz and Fpz-Cz), high delta share and power;
   - REM: lowest EMG (atonia), theta, little sigma or delta, and EOG power beyond what frontal delta explains
     (rapid eye movements).
3. **One-sided rules (11 hidden units)** for things the Gaussian score can't express:
   - Toward wake: a jump in the chin envelope within the epoch (movement), a very large EOG, and slow
     power above anything sleep produces (artefact).
   - Against N3, REM and N2: chin EMG at the wake level of the recording.
   - Against N3: frontal beta/muscle and blinks (high EOG kurtosis).
   - Against REM: frontal beta/muscle.
4. **Biases.** I used the training priors raised to the power 0.5, which flattens them because
   macro-F1 rewards the small stages, plus hand offsets: W +1.0, N1 -1.3, REM -0.8.

## Why I expect it to work
Each stage is found from the features a scorer uses to tell it apart: alpha, EMG and eye movements for wake,
spindles for N2, slow-wave amplitude for N3, atonia and eye movements for REM. Most of the weight sits on
inputs that don't depend on the person: band shares, the slow-wave share, and EMG relative to the recording.
The clipping and artefact rules deal with the daytime wake, which is noisy and makes up most of the data.

## How it was tuned, and the dev results
I made 8 of the 10 allowed dev evaluations. After each one I changed the model by hand, using the confusion
matrix. The changes were bias offsets, the clip limits, and the rules added in step 3.

| eval | change | dev macro-F1 |
|---|---|---|
| 1 | plain linear LDA from guessed means | 0.292 |
| 2 | clipped inputs, more weight on EMG/beta, Pz slow waves | 0.504 |
| 3 | N1/REM bias down, movement rule, more weight on sigma | 0.543 |
| 4 | `eog_db - fpz_delta_db` input, EMG gate on N3/REM | 0.570 |
| 5 | wake bias up, artefact-delta → wake, beta gate on N3 | 0.595 |
| 6 | beta gate on REM, REM bias down | 0.603 |
| 7 | EOG mobility input, kurtosis gate on N3 | 0.610 |
| 8 | EMG gate on N2 (**final**) | **0.612** |

Final dev result (eval 8): **macro-F1 0.6116**, accuracy 0.8236.

| stage | recall | precision | F1 |
|---|---|---|---|
| W | 0.911 | 0.962 | 0.936 |
| N1 | 0.309 | 0.239 | 0.270 |
| N2 | 0.730 | 0.755 | 0.742 |
| N3 | 0.614 | 0.497 | 0.549 |
| REM | 0.646 | 0.496 | 0.561 |

The remaining errors:
- N1 is the weakest stage. It gets confused with wake, N2 and REM, as it does for human scorers.
- Some wake epochs are labelled REM or N3. These are probably quiet nocturnal wake and artefacts.
- Some N3 epochs fall to N2. That is the 20 % slow-wave boundary.

Since the dev set guided the changes, the test score could come out a little below the dev score.
