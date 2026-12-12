# Hand-written sleep-stage classifier

## What the model is
`weights.py` builds a **robust naive-Bayes classifier written as the one-hidden-layer network** (H = 60).
No weight was fitted. Every number is a hand-set belief about how a stage looks in the signals.

1. **Ten derived measurements**, each a fixed linear combination of the 28 inputs. Most are dB differences, i.e.
   log power ratios, so they don't depend on how large a person's EEG is (which varies a lot with age, 25 to 101):
   | measurement | inputs | stage it points to |
   |---|---|---|
   | alpha vs theta, Pz-Oz | `pz_alpha_db - pz_theta_db` | relaxed wake (alpha rhythm); R&K stage 1 = alpha drops below half the epoch |
   | beta vs theta, both channels | mean beta dB minus mean theta dB | wake (muscle artefact, fast EEG); lower in N1/REM; lowest in N2/N3 |
   | spindle index, both channels | sigma dB minus the mean of alpha and beta dB | N2. For a smooth 1/f^a spectrum this is about -2.2 dB whatever a is. Spindles push it up; an alpha peak or EMG pulls it down |
   | delta vs theta, both channels | delta dB minus theta dB | rises with NREM depth; lowest in N1/REM (most theta) |
   | slow-wave share | `fpz_` + `pz_slow_wave_share` | the R&K stage 3/4 rule itself (more than 20% of the epoch in waves of at least 75 uV at 2 Hz or slower); a little in N2 from K-complexes |
   | relative chin EMG | `emg_rel_uv` | the recording median is a wake level, so W is about 0 or above; tone falls in sleep and is lowest in REM (atonia) |
   | EOG vs frontal delta | `eog_db - fpz_delta_db` | eye movements (wake saccades and blinks, REMs, N1's slow rolling movements) against an EOG that holds only frontal EEG (N2/N3) |
   | EOG kurtosis | `eog_kurtosis` | separate large deflections: blinks, phasic REM |
   | EOG mobility | `eog_mobility_hz` | muscle activity on the EOG means wake; N3 is lowest |
   | frontal delta power | `fpz_delta_db` | amplitude N3 > N2 > N1/REM (low weight because it depends on age) |
2. For each stage and each measurement I wrote down a density: a Gaussian, or a mixture of two Gaussians where a
   stage has two kinds of epoch. Wake, for example, is eyes-open vs eyes-closed, active vs quiet, and daytime vs
   night-time EMG. Each density also has a 2% uniform floor, so one measurement hit by an artefact cannot rule a
   stage out. Wake's densities are wide and the sleep stages' are narrow. So an epoch is called sleep when it fits
   a sleep stage on most measurements, and wake when it falls outside the sleep ranges on several.
3. Each weighted log-density is evaluated at 6 knots and becomes a piecewise-linear function that is flat outside
   the outer knots. The 6 hinges `relu(z - t_j)` per measurement are the hidden units, shared by all classes, and
   the class-specific slope changes go into `W2`. The weights per measurement (0.3 to 1.0) are lowered for
   measurements that overlap with others or that I trust less, so correlated evidence is counted less often.
4. **Biases**: 0.6 × log(training prior) plus a bonus for the hard stages (N1 +0.6, N3/REM +0.3, N2 +0.2).
   - The prior is damped because the ambiguous epochs are night-time ones, where wake is much less common than
     its whole-day share of 68.8%.
   - The bonus is there because macro-F1 rewards predicting rare, hard classes more often than accuracy would.
5. A small linear term in `W0`: an EMG burst within the epoch (max minus median) adds a little to W and N1
   (movement or arousal).

## Why I expect it to work
- The measurements follow the rules a technician applies under Rechtschaffen and Kales:
  - alpha, beta, eye movements and EMG for wake
  - loss of alpha, a theta background, slow eye movements and no spindles for N1
  - spindles and K-complexes for N2
  - the amount of high-amplitude slow waves for N3
  - low EMG, rapid eye movements and an N1-like EEG with no spindles for REM
- Ratios between bands are fairly stable across people and recordings. The only measurement in absolute units
  carries little weight. EMG is used only relative to its own recording.
- Wake makes up most epochs, and most of them are daytime. Those are easy: fast activity, high EMG, active EOG.
  The model's main errors should be the ones that are hard by nature: N1 against wake and REM, light N2 against
  N1, and N2 against N3 near the 20% limit.

## Checks done
- `python3 check.py` passes: H = 60, all shapes valid.
- `proto.py` (run with `run.py`) feeds in epochs I built by hand for each stage. All 9 get the expected label,
  with N1 against REM the least certain. This only shows the weights are put together correctly. It says nothing
  about accuracy on real data: no real data was seen, and nothing was tuned on these epochs.
