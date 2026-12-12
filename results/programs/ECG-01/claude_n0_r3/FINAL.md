# Hand-written heartbeat-type classifier

`weights.py` builds a one-hidden-layer model (H = 23, W0 = 0). The weights were set by hand and never trained.
`normal` always gets logit 0. Each ectopic class adds up "evidence" from ReLU ramps and subtracts a threshold
(b: S −2.2, V −3.0, F −2.0). A beat is called ectopic only when its evidence passes the threshold. Most ramps
are capped (two ReLUs with opposite signs), so one extreme value can't decide the class by itself.

The model mostly uses the **local** features: the RR ratios, the QRS correlation and width ratio against the
20 neighbouring beats, and the P-window correlation. These are relative to each patient's own rhythm and beat
shape, so they should carry over to new patients better than absolute amplitudes. That matters for
bundle-branch-block patients, whose beats are wide but count as `normal`.

Evidence per class (from the cardiology of ectopic beats):
- **Ventricular ectopic**: the QRS shape differs from the neighbours (corr < 0.95, weight 1.0 per 0.1, capped)
  and is wider (width ratio > 1.1, weight 1.0 per 0.2, capped). Weaker evidence: the beat comes early
  (rr_prev_ratio < 0.95), a compensatory pause follows (rr_next_ratio > 1.05), there's no matching P wave, the
  absolute QRS is over about 115 ms, or the beat is late (escape). Typical, subtle, late-coupled, bigeminal and
  run PVCs all come out as V on the prototypes.
- **Supraventricular ectopic**: the beat comes early (weight 1.2 per 0.1 of RR ratio below 0.95, capped at
  0.65) but the QRS looks normal. Changes in QRS shape or width count against S. A short *next* interval also
  counts against S: after a premature atrial beat the sinus node resets and the next interval is normal or
  longer. That is the only cue I have for telling S apart from the irregular rhythm of atrial fibrillation.
  An altered P window gives a small bonus.
- **Fusion**: "bump" units that peak for an in-between shape (corr around 0.85, width ratio around 1.35) and fall
  back to zero for clearly ventricular shapes. Strong prematurity counts against fusion (fusion beats come
  late in the cycle), and a normal-looking P wave counts for it.

## Checks
- `python3 check.py` passes.
- `proto.py` runs the model on 20 example beats I made up (`python3 run.py proto.py`); they aren't real data.
  Clean, sinus-arrhythmia, post-PVC, BBB and mildly noisy normal beats come out `normal`. Typical and aberrant
  S beats come out S. All five V shapes come out V. Typical fusion beats come out F.

## Known weaknesses
- In atrial fibrillation, a beat with a short interval before it and a long one after it is labelled S. This
  will be the main source of S false positives.
- Very subtle S beats (RR ratio around 0.8) and runs of S beats are called normal.
- Very noisy normal beats can be called V.
- Fusion is the hardest class. Its precision will probably be low, and beats between fusion and V are
  close calls.

There was no scoring before the hidden test, so I don't know how well any of these thresholds work on real data.
