# Hand-set heartbeat classifier

## What the model does
`weights.py` builds a one-hidden-layer model (H = 10) with no linear term (W0 = 0). Each hidden unit is a single
hinge on one feature, `relu(±(x − threshold))`. The thresholds and output weights are written by hand, based on
how ectopic beats are known to look. `normal` is the reference class with logit 0, and the other three classes get
a negative bias plus evidence from the hinges. Most of the evidence comes from the *local* features (relative to the
patient's own rhythm and beat shape), so the model works the same way for sinus rhythm, bundle-branch block and
different lead amplitudes.

| unit | hinge | meaning |
|---|---|---|
| d / d2 | 0.97 − qrs_corr_local, 0.75 − qrs_corr_local | QRS shape differs from the neighbours (any amount / clearly) |
| wr / wr2 | qrs_width_ratio − 1.1, − 1.6 | QRS wider / much wider than the neighbours |
| pe / ps | 0.92 − rr_prev_ratio, 0.95 − rr_prev_ratio | prematurity |
| nx / ns | rr_next_ratio − 1.05, 1.0 − rr_next_ratio | pause after the beat / next interval also short |
| pc | 0.80 − p_corr_local | P-wave window differs from the neighbours |
| wa | qrs_width_ms − 130 | QRS wide in absolute terms (small weight) |

- **Ventricular ectopic** (bias −3): shape difference (d, plus more from d2), widening, prematurity, a
  compensatory pause, and a little from absolute width. A typical PVC (corr 0.5, width ×1.8, early, pause) scores
  about +10. A late-coupled PVC with a clearly abnormal shape still wins on shape alone.
- **Supraventricular ectopic** (bias −2.6): strong weight on prematurity (rr_prev_ratio below about 0.83, earlier
  if a pause follows) and a small bonus for an abnormal P window. It is penalised when the QRS shape or width
  departs from the neighbours (that points to a ventricular beat), and when the next interval is also short. That
  last pattern is irregular-rhythm (atrial fibrillation-like) variability rather than one premature beat.
- **Fusion** (bias −2.5): a band on the shape score. It rises with a moderate shape difference (corr below about
  0.85–0.87, more readily if the QRS is somewhat wider) and falls again once the shape is clearly ventricular
  (d2, wr2). It is also suppressed by prematurity and by a pause. Fusion happens when a ventricular focus fires at
  about the time of the sinus beat, so the beat is on time and its shape is between normal and PVC.
- The classes were tuned so that, as the shape score increases, the winner moves normal → fusion → ventricular for
  on-time beats, and normal → ventricular for early beats.

## Checks done
`python3 check.py` passes. `proto_test.py` (run with `python3 run.py proto_test.py`) feeds the model 16
hand-constructed prototype beats, such as normal, sinus arrhythmia, noisy normal, AF normal, LBBB normal, SVEB with
and without T-wave overlap, early/late/inverted PVCs and mild-to-strong fusion. All 16 come out as intended. This
is only a check against my own prototypes, not against real data.

## Why I expect it to work, and where it will fail
- PVCs differ strongly from their neighbours in QRS shape and width, and they are usually early with a
  compensatory pause, so VEB should get high recall and precision.
- SVEBs keep a normal QRS but come early, so the prematurity hinge combined with the normal-shape requirement
  should separate them. The expected weak spots are: normal beats in atrial fibrillation or marked sinus arrhythmia
  (false SVEB); atrial premature beats that are hardly premature (missed SVEB); and aberrated APCs (called VEB).
- Fusion is the hardest class. Noisy normal beats with a lowered shape correlation will fall into the fusion band,
  and some fusion beats look almost normal or almost ventricular. I expect a modest fusion F1.
- In bigeminy-heavy stretches the 20-beat median template is partly ventricular, which weakens the local shape
  cues. The small absolute-width term only partly makes up for this.
