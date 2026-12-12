# Hand-written sleep-stage classifier: summary

## What the model does
`weights.py` builds a one-hidden-layer model (H = 32, W0 = 0). Nothing was fitted: every number
is a written-down physiological expectation.

1. **Markers (hidden layer, 13 x 2 ReLUs).** Each marker is a fixed linear combination of inputs,
   clipped to a plausible range via `lo + relu(z-lo) - relu(z-hi)`. The clipping keeps flat
   channels (-40 dB) and artefacts from pushing the logits without limit.
   - Chin EMG relative to the recording median (`emg_rel_uv`). Wake is above it, sleep below,
     and REM (atonia) is lowest. I also use phasic EMG (`emg_max_rel - emg_rel`).
   - Beta/delta ratio in dB, mostly from Pz-Oz. This is a monotone depth index:
     W > N1 ≈ REM > N2 > N3.
   - Pz alpha minus theta: the posterior alpha of relaxed wake, which theta replaces in N1/REM.
   - Pz sigma minus alpha, and Fpz sigma minus theta: sleep spindles (N2). REM has none.
   - Delta minus theta (both channels, Pz weighted): delta in deep NREM, theta in N1/REM.
   - Slow-wave share on Fpz-Cz and Pz-Oz, which is the R&K stage 3/4 criterion itself, plus Pz
     delta power.
   - EOG mobility, variance and kurtosis. Wake has fast, large EOG. REM has sharp isolated
     rapid eye movements (high kurtosis). N1 has slow rolling movements. N3 has slow frontal
     delta picked up by the EOG electrodes. N2 is quiet.
2. **Output layer.** A hand-specified linear discriminant: Gaussian naive Bayes with one shared
   spread per marker. For each marker I wrote a typical value per stage (`MEANS`), a
   within-stage spread and a trust factor below 1 for markers that are uncertain or overlap
   with others. The logit is `sum g*(mu*z - mu^2/2)/sigma^2`.
3. **Vetoes (3 x 2 ReLUs).** One-sided capped penalties:
   - chin tone above the recording median argues against N2, N3 and REM;
   - fast Pz-Oz EEG argues against N3 (and a little against N2);
   - fast EOG argues against N3.
4. **Bias.** Half the log class share. This compromise between accuracy and macro-F1 lets the
   rare stages (N1, N3, REM) win when the evidence is clear, without flooding them with wake.

## Why I expect it to work
The markers are the ones human scorers use: alpha versus theta for W/N1, spindles for N2, slow
waves for N3, and atonia plus rapid eye movements for REM. I used ratios between bands or
channels and the recording-relative EMG wherever I could, so the markers depend little on gain
or on the subject's age.

Fpz-Cz is close to the eyes. Blinks survive the 0.5–2 Hz filter as large "slow waves", and wake
is 69% of the epochs. So the slowness markers lean on Pz-Oz, and the vetoes stop artefact-heavy
wake from being called N3. That failure showed up in my own stress test, and the change fixed it.

## How it was checked
Only on inputs I built myself (`proto_test.py`, `stress_test.py`), never on real data:
- **Prototypes.** Hand-built epochs for each stage (wake with eyes closed, open and drowsy;
  N1; light and typical N2; light and typical N3; REM with and without eye movements) all come
  out as the intended stage.
- **Stress cases that pass:** wake with heavy artefacts, wake with low EMG, N2 with
  uninformative EMG, N2 with K-complexes, and REM without eye movements.
- **Stress cases that fail, both by small margins:**
  - REM with only weak atonia came out as N1.
  - N1 with leftover alpha came out as W.

  These are borderline in human scoring too.

`python3 check.py` passes.

## Weaknesses
- The per-stage values are informed guesses. The EMG scale and the EOG levels are the least
  certain.
- N1 will be the weakest stage: it overlaps with drowsy wake and with REM.
- Naive Bayes counts correlated markers more than once. The trust factors only partly correct
  for this.
