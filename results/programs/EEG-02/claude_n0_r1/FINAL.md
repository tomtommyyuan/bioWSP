# Hand-set seizure detector (CHB-MIT, 4-s windows)

`weights.py` builds a model with a linear part and 14 ReLU hidden units. Every weight was set by hand; nothing was
fitted. Only the `ictal` logit has weights and the `non_ictal` logit is 0, so the score is the `ictal` logit.

## Linear evidence (W0)
- **Rise over the file's own baseline** (`*_rel_db`) carries most of the weight. These features compare each window
  with its own recording, so they should carry over to patients the model has never seen; absolute amplitude
  depends on age and electrodes. Line length (0.18/dB) and theta (0.22/dB) weigh most, then alpha (0.14), beta
  (0.08), rms and delta (0.04). Ictal discharges are mostly 3 to 12 Hz rhythms that make the signal much larger.
  The channel **mean** weighs about 4 times more than the channel max, because seizures usually involve many
  channels while artefacts often hit only one.
- **Gamma rise counts against** (-0.08/dB mean), since it is mostly muscle.
- **Rhythmicity**: lower spectral entropy (-6 mean, -2 min) and lower Hjorth complexity (-0.3 mean, -0.2 min)
  raise the score.
- Absolute line length and theta power get only a very small weight (0.02/dB).
- The bias is centred on typical background values. That puts the score near -4.5 for an ordinary window and
  above 0 for a clear seizure.

## Penalties and interactions (hidden ReLUs)
Each unit is silent over the range where seizures are plausible and switches on only for the usual sources of
false alarms:
- line length or theta more than 14 dB above baseline: the slope is flattened, because this is likely saturation
  or artefact;
- delta rising more than theta, and rms rising more than line length: movement, eye movement, sleep slow waves;
- gamma rising more than beta, gamma rel above 12 dB, mobility above 16 Hz: muscle;
- channel max more than 8 dB above the channel mean, for line length or rms: one channel jumping (electrode pop);
- absolute delta or rms of the loudest channel above 50 dB: saturation;
- mobility below 2.5 Hz: drift or dead signal;
- a small soft-AND bonus when a large rise comes together with low entropy.

## Checks
`python3 check.py` passes. `scenarios.py` (run with `python3 run.py scenarios.py`) scores windows I made up by
hand to look like typical cases. These are not data:

| scenario | score |
|---|---|
| background | -4.5 |
| sleep slow waves | -3.3 |
| eye blinks | -3.9 |
| electrode pop | -3.8 |
| arousal | -2.0 |
| muscle | -3.1 |
| movement | +0.3 |
| mild focal seizure | +0.45 |
| seizure with muscle | +3.1 |
| clear rhythmic seizure | +4.7 |

So the made-up seizures rank above the made-up artefacts. Movement artefacts remain the closest competitor.

## Why I expect it to work, and its limits
Detectors built on line length and rhythmic 3 to 12 Hz power, compared against each patient's baseline, are the
standard patient-independent approach for CHB-MIT. I expect a large rise in theta, alpha and line length together
with a falling spectral entropy to pick out a small fraction of windows that is rich in seizures. The artefact
penalties should push out the most common non-ictal windows that are just as large.

Limits: focal seizures with a low amplitude, and seizures that mostly show attenuation or fast activity, will
score low. Patients with frequent high-amplitude artefacts will produce false alarms. Because the model has never
seen data, I expect a modest AUPRC well above the 0.0047 prevalence, not a well-tuned one. The score > 0
threshold is only a rough guess.
