# Final model: hand-set rule network for AAMI beat classes

`weights.py` (sha256 4d522e13e87b) is a one-hidden-layer model, H = 14, W0 = 0. Each hidden ReLU unit is a
clinical "evidence" detector with a hand-chosen threshold. The output layer adds the evidence up into a score per
class. `normal` is fixed at 0, so a beat is called abnormal only when some class's evidence beats its own bias.
No weight was fitted; every number was chosen by hand.

## Hidden units (all relative to the patient's own neighbouring beats)
| unit | fires when | meaning |
|---|---|---|
| prem / prem2 | rr_prev_ratio < 0.90 / < 0.80 | premature beat |
| pause | rr_next_ratio > 1.08 | pause after the beat (compensatory) |
| short_long | rr_next_ratio − rr_prev_ratio > 0.15 | short-then-long ectopic timing (sinus arrhythmia changes gradually) |
| late | rr_prev_ratio > 1.10 | late beat (after a pause, or the normal beat in bigeminy) |
| next_short | rr_next_ratio < 0.90 | an early beat follows (the normal beat before a PVC) |
| morph / morph2 / morph3 | qrs_corr_local < 0.97 / 0.85 / 0.60 | QRS shape differs from the neighbours: a little / clearly / grossly |
| wide / wide2 | qrs_width_ratio > 1.12 / 1.40 | QRS wider than the neighbours |
| abs_wide | qrs_width_ms > 130 | absolutely wide QRS |
| p_bad / p_good | p_corr_local < 0.7 / > 0.7 | P-wave window unlike / like the neighbours' |

## Class scores
- **Supraventricular ectopic**: prematurity (prem, prem2), short_long and an abnormal P wave add evidence. Any
  change in QRS shape or width counts strongly against it, because a supraventricular beat goes down the normal
  conduction path and keeps the normal QRS. In practice the beat must be at least about 15–18% early with a
  normal QRS.
- **Ventricular ectopic**: mainly driven by QRS shape (morph, morph2) and width (wide, wide2, abs_wide).
  Prematurity and a pause after the beat add only a little, so timing alone can't produce this call. Being late,
  or being followed by an early beat, counts against it, so that normal beats in bigeminy or after pauses are
  not called ventricular.
- **Fusion**: a bump in QRS similarity. A moderately changed shape scores for it and a grossly changed shape
  scores against it. A normal P wave helps. Clear prematurity, a pause after the beat, lateness or a following
  early beat all count against it. That leaves on-time beats whose shape lies between normal and ventricular.

## Why I expect it to work, and how the thresholds were chosen
Every input to the rules is measured relative to the patient's own neighbouring beats, so the rules don't depend
on lead placement, bundle-branch block or heart rate. The class counts suggest the hidden test set has only about
360 supraventricular beats among 37.7k (about 3,000 in the whole database, minus 1,242 in training and 1,419 in
dev). It should also have only about 35 fusion beats, but roughly 3,200 ventricular ones.

The dev set's supraventricular beats are almost all from a single patient (1,419 beats in 3 patients). That
looks like a record where the atrial beats make up most of the rhythm, so they are not premature relative to
their neighbours, and dev supraventricular recall is low. For that reason I deliberately set the
supraventricular threshold for precision, not dev recall: normal beats called supraventricular went from 177
to 63 (0.65% of normal beats). On test, false alarms on normal beats would otherwise swamp the few real
supraventricular beats. Fusion is predicted rarely, for the same precision reason.

## Dev results (6 of 10 evaluations used)
| run | change | macro-F1 | N F1 | S F1 | V F1 | F F1 |
|---|---|---|---|---|---|---|
| 1 | first version | 0.444 | 0.942 | 0.397 | 0.301 | 0.133 |
| 2 | stricter V, looser S | 0.469 | 0.945 | 0.470 | 0.335 | 0.125 |
| 3 | V mostly from shape, S penalised more for shape change | 0.475 | 0.946 | 0.471 | 0.357 | 0.125 |
| 4 | strict S (for test precision) | 0.440 | 0.944 | 0.337 | 0.355 | 0.125 |
| 5 | **final**: + late / next_short penalties, S bias −1.0 | **0.451** | 0.945 | 0.344 | 0.389 | 0.125 |
| 6 | more sensitive V (bias −1.6), reverted | 0.448 | 0.945 | 0.343 | 0.371 | 0.133 |

Final model on dev (run 5): accuracy 0.888. Recall / precision: N 0.987 / 0.906, S 0.217 / 0.830,
V 0.778 / 0.259, F 0.143 / 0.111.

Confusion matrix (rows = true class, columns = predicted N, S, V, F):
```
N  9617   63   56    7
S   970  308  141    0
V    19    0   70    1
F     3    0    3    1
```
Ventricular precision on dev is low only because dev has just 90 ventricular beats. 56 false alarms on normal
beats is 0.57% of them; with about 3,200 ventricular beats in the test set, I'd expect ventricular precision
there to be much higher.

I picked run 5 over run 3, which had the higher dev macro-F1 (0.475). Run 3 called 1.8% of normal beats
supraventricular, and I expect that to cost more on test than it gains. This is a judgement about the test set,
not something dev shows.
