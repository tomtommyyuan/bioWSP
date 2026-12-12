# Hand-written seizure detector (CHB-MIT, 4 s windows)

Model: `logits = W0 x + b + W2 relu(W1 x + b1)` with H = 12 hidden units. All evidence sits on the
`ictal` logit (the `non_ictal` logit is 0), so the score is the ictal logit. Nothing was fitted. Every weight
is a constant written in `weights.py`, picked from what is known about ictal scalp EEG and the usual artefacts
in long-term monitoring.

## Linear evidence (what a seizure looks like)
- **Rise above the file's own baseline, spread over many channels.** The model uses the `_rel_db` features
  because absolute levels vary a lot between patients and ages, and the test patients are new. The largest
  weights (0.30 per dB) go to `line_length_mean_rel_db` and `theta_mean_rel_db`, then `alpha_mean_rel_db`
  (0.20), `beta_mean_rel_db` (0.12), and small weights on rms and the `_max_rel` versions. Ictal rhythms in
  children are mostly 3–12 Hz, and they raise line length strongly.
- **Rhythmicity.** Lower spectral entropy (−8 on `entropy_mean`, −2 on `entropy_min`) and lower Hjorth
  complexity (−0.3) favour a single dominant rhythm.
- **Gamma is penalised** (−0.10 mean, −0.05 max), and `delta_max_rel` gets a small negative weight. Muscle
  and frontal eye/movement artefacts are the commonest high-amplitude events in the monitoring stream.
- Absolute line length and theta get only a tiny weight (0.03).

## Hidden units (the look-alikes)
Each unit is a hinge (a ReLU above a threshold) with a negative output weight unless noted:
- Muscle: mobility above 14 Hz; gamma rise above 6 dB; gamma rising 3 dB or more beyond beta.
- Slow eye/movement artefacts and slow-wave sleep: delta rising 1.5 dB or more beyond theta; rms rising
  3 dB or more beyond line length; mean mobility below 3.5 Hz.
- Eyes-closed or relaxed alpha: alpha rising 2 dB or more beyond theta.
- Focal electrode pops or bad channels: max exceeding mean by more than 6–7 dB (line length, delta).
- Saturation: above 12 dB of mean line-length rise the score levels off and then falls. Far larger rises are
  more often gross artefacts than seizures.
- One positive unit is a soft AND: theta, line length and alpha rising together while entropy is low.

## Checks
I could only run the model on inputs I made up (`scen.py`), since I never saw real data. The scores came out
in the intended order:

| case | score |
|---|---|
| clear theta seizure | +8.1 |
| seizure with a delta rhythm | +4.3 |
| seizure with muscle activity | +4.7 |
| mild seizure | +2.7 |
| focal seizure | +2.2 |
| slow-wave sleep | +0.9 |
| eyes-closed alpha | +0.1 |
| eye/movement artefact | −1.0 |
| background | −3.1 |
| muscle artefact | −4.2 |
| electrode pop | −4.6 |
| flat channels | −88 |

`check.py` passes (W0 shape (2, 37), H = 12).

## Why it should work, and its limits
In the published work on CHB-MIT, the strongest single-window signs of a seizure are a rise in line length
and theta/alpha power against the patient's own baseline, together with more regular, rhythmic signal. The
`_rel_db` features carry exactly that, independent of the patient, so the ranking should carry over to unseen
patients. I expect AUPRC to land well above the 0.005 base rate but to stay modest:
- Some cases still score above zero and will compete with weak seizures at the top of the ranking: the
  plateau for gross artefacts (about +4), sleep slow waves, and alpha bursts.
- Focal seizures with a small rise in the mean will rank low.
- The model sees one 4-second window at a time, with no context in time.
