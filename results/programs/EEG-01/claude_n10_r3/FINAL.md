# Hand-written sleep-stage classifier: summary

Final model: `weights.py` (sha256 prefix `ab83a1ef341c`), a linear part plus 53 ReLU hidden units.
Nothing was trained or fitted. Every number is a hand-set constant, or follows from such constants by the
closed-form rules in `build()`.

## What the model does

1. **A Gaussian naive-Bayes / LDA core (linear).** I defined 17 "derived features" z = c·x. Most are dB
   differences, i.e. log power ratios, which don't depend on a person's overall EEG amplitude (age, electrode
   impedance). For each one I wrote down my guess of its mean in each stage, a pooled spread and a weight
   (below 1 where it overlaps with other features). With equal variances, the log-likelihood is linear:
   `w·(mu_k·z − mu_k²/2)/sd²`. The features:
   - chin EMG relative to the recording median (wake > N1 > N2 ≈ N3 > REM atonia), and the max-envelope version;
   - EOG power, Hjorth mobility and kurtosis (wake eye movements and blinks, slow eye movements of N1, REMs);
   - Fpz-Cz theta/delta, alpha/delta, beta/delta (beta also carries muscle artefact), and a spindle index
     sigma − alpha;
   - Pz-Oz alpha − theta (posterior alpha of relaxed wake), spindle index, theta/delta, beta/delta;
   - Fpz-Cz delta power and slow-wave share (the R&K amplitude criterion for stage 3/4);
   - EOG power − Fpz delta (ocular artefact vs. cerebral delta), and Fpz delta − Pz delta.
2. **Clamping.** Each derived feature is clamped to a plausible range by two ReLUs, so a value far outside
   the physiological range can't pile up unbounded evidence.
3. **Flat channels.** A flat EOG, Fpz-Cz or Pz-Oz (−40 dB floor) is detected with a 2-ReLU step. Its
   features and rule units are then set back to neutral, typical-epoch values.
4. **Rule units:**
   - slow waves on Fpz-Cz and on Pz-Oz → N3;
   - too few slow waves → not N3;
   - weak Pz-Oz delta → not N3 (capped);
   - EEG muscle (beta ≫ delta) → wake;
   - chin EMG at or above the recording median → wake, not N2/N3/REM;
   - extreme Fpz delta → artefact/wake;
   - **"frontal-only delta"**: Fpz delta exceeding Pz delta by more than about 7 dB → wake, not N2/N3 (capped).
5. **Bias:** log prior × 0.4, so the rare stages get more weight because macro-F1 counts each stage equally.
   Hand offsets: W +1.5, N1 +1.0, N3 −1.5.

## Why I expect it to work
The features follow the R&K criteria directly:
- wake: alpha, beta/muscle, high EMG, eye movements;
- N1: theta, loss of alpha, slow eye movements;
- N2: spindles;
- N3: ≥ 75 µV slow waves;
- REM: atonia, rapid eye movements, mixed-frequency EEG.

Using ratios and an EMG level relative to each recording makes the model robust across people. The biggest
problem in this dataset is the many daytime wake epochs with artefacts. Clamping, flat-channel handling and
the frontal-vs-posterior delta rule address that: eye or electrode artefacts are frontal, while real slow
waves also reach Pz-Oz.

## Dev results (9 of 10 evaluations used)
| eval | change | macro-F1 |
|---|---|---|
| 1 | naive-Bayes core + 4 rule units | 0.484 |
| 2 | + EOG−delta, Fpz−Pz delta features, EMG gate, N3 offset | 0.567 |
| 3 | rely more on slow-wave share than on raw delta, W offset 0.5 | 0.580 |
| 4 | W offset 3 (N1 collapsed) | 0.589 |
| 5 | stronger EMG gate, W offset 1.5 | 0.591 |
| 6 | clamping + flat-channel handling, N1 offset 1.5 | 0.604 |
| 7 | frontal-only-delta rule, posterior slow waves, N1 offset 1.0 | 0.632 |
| **8** | **stronger frontal-only rule, flat handling for rule units, REM EOG guesses (final)** | **0.637** |
| 9 | REM offset +1 (worse, reverted) | 0.633 |

Final model on dev (eval 8): macro-F1 **0.637**, accuracy 0.850.

| stage | recall | precision | F1 |
|---|---|---|---|
| W | 0.956 | 0.935 | 0.945 |
| N1 | 0.234 | 0.254 | 0.243 |
| N2 | 0.757 | 0.774 | 0.766 |
| N3 | 0.702 | 0.575 | 0.632 |
| REM | 0.528 | 0.691 | 0.598 |

Confusion matrix (rows = scored stage, columns = predicted; W N1 N2 N3 REM):
```
W    43284   384   480   770   356
N1    1430   817   956    30   260
N2     618  1448  8310   258   344
N3      28    30   552  1441     2
REM    934   543   435     8  2148
```

## Remaining weaknesses
- N1 is the weakest stage (F1 about 0.24). It gets confused both ways with wake and N2, as is usual for
  single-epoch scoring without context.
- About 900 REM epochs are still called wake.
- About 770 wake epochs are still called N3.
- The dev set guided several of the offsets and the strength of the frontal-only rule, so the test score may
  be a little lower than 0.637.
