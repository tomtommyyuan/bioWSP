# Final model: hand-set evidence scores

`weights.py` builds a one-hidden-layer model with H = 30, with W0 = 0. Each pair of hidden ReLUs makes a
**clipped ramp**, `relu(s(x-a)) - relu(s(x-a)-1)`: an evidence term that is 0 at value `a`, 1 at value `c`, and
saturates past that, so no single extreme measurement can take over the decision. W2 adds these terms with
hand-picked weights to give one evidence score per class. `normal` is the reference class with logit 0, so a
beat is called ectopic only when the evidence for that class beats its negative bias.

The model relies mainly on the **local, patient-relative** features (RR ratios, `qrs_corr_local`,
`qrs_width_ratio`, `p_corr_local`). The test patients are different people, and absolute amplitudes and widths
vary a lot from one patient to the next (bundle-branch-block beats are wide but count as `normal`). Relative
features carry over between patients much better.

Evidence terms (in `RAMPS`):
- timing: premature (`rr_prev_ratio` 0.88→0.72), strongly premature (0.75→0.60), slightly early (1.0→0.9),
  late (1.05→1.25), followed by a pause (`rr_next_ratio` 1.05→1.25), and short-then-long
  (`rr_next_ratio − rr_prev_ratio` 0.15→0.45);
- QRS shape: mildly different (`qrs_corr_local` 0.98→0.90), strongly different (0.90→0.60), very different
  (0.75→0.50); slightly wider than neighbours (`qrs_width_ratio` 1.05→1.25), much wider (1.15→1.5), narrower;
- absolute width: `qrs_width_ms` 100→140 and `r_halfwidth_ms` 35→60, both with modest weight;
- atrial activity: different from neighbours (`p_corr_local` 0.75→0.30).

How each class is scored (`SCORES`):
- **Ventricular ectopic**: a QRS that looks strongly different from the patient's usual beat and is much wider
  than its neighbours. Absolute width, prematurity and a compensatory pause add support. A late beat or a QRS
  narrower than its neighbours counts against it (this covers the normal beats in ventricular bigeminy).
- **Supraventricular ectopic**: a premature beat (strongly premature counts extra) with a short-long RR pattern
  and an abnormal P window. Its QRS must still match the usual beat: any shape change or widening is a strong
  penalty. The prematurity threshold and bias are set fairly strict to limit false positives in atrial
  fibrillation and sinus arrhythmia, where irregular RR intervals are labelled `normal`.
- **Fusion**: a QRS in between (mildly but not very different shape, slightly but not much wider), with timing
  close to the expected sinus beat. Strong prematurity or a late beat counts against it. A very different shape
  goes to the ventricular class instead.

## Testing done
There was no data, so I could not score the model. `check.py` passes. `proto_test.py` (run with `run.py`) feeds
in beats I wrote by hand: a typical normal beat, sinus arrhythmia, a noisy beat, a bundle-branch-block beat,
atrial fibrillation beats, the normal beats in bigeminy, and typical and subtle premature atrial beats, PVCs and
fusion beats. For each beat I checked that the class called matches the clinical rule above. The only thresholds
I changed were the prematurity threshold and bias for the supraventricular class: in that run, an atrial
fibrillation beat that was just short was being called supraventricular, so I made the rule stricter. These
checks only confirm the logic, not how well it does on real beats.

## Expected weaknesses
- Atrial fibrillation beats with a short-then-long RR pattern will still be called supraventricular. The 17
  features carry no rhythm context that could tell them apart.
- Supraventricular beats that are only a little premature, and beats in runs (where the local median RR is
  itself short), will be missed.
- Fusion is hard by nature, so its F1 will probably be low.
- When ectopic beats make up most of the 20 neighbouring beats, the local reference shape is distorted, which
  weakens the shape-correlation evidence.
