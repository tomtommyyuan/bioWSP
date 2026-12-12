# Hand-written heartbeat classifier: summary

## What the model does
`weights.py` builds a one-hidden-layer model (H = 36, W0 = 0). Its hidden units work in pairs. Each pair is
the difference of two ReLUs, which gives a **clipped ramp**: 0 on one side of a threshold band, 1 on the other,
and linear in between. Each ramp is one clinical cue. The logits are hand-set "evidence points" added up over
the ramps. `normal` is the reference class with logit 0, so an ectopic class wins only when its evidence beats
its (negative) bias.

All shape and timing cues are the *local* ones (ratios and correlations against the patient's own neighbouring
beats). That way bundle-branch-block patients, whose normal beats are wide, are not called ventricular.

| class | evidence for | evidence against |
|---|---|---|
| supraventricular (bias −3.2) | early beat (rr_prev_ratio 0.95→0.75, +3); longer interval after it (rr_next_ratio 0.98→1.15, +1.2); P window unlike the neighbours' (p_corr 0.75→0.30, +0.6) | next beat also early (irregular rhythm / AF, −1.5); QRS shape or width differs from the neighbours (−1 to −4) |
| ventricular (bias −3.5) | QRS shape unlike the neighbours' (corr 0.97→0.70, +3; mild 0.985→0.90, +1); wider than the neighbours (ratio 1.1→1.5, +2); early (+1.2); abnormal P window (+0.5); weak absolute cues: QRS ≥ 110–150 ms, broad R, large ST-T, negative main deflection (+0.3–0.5 each) | — |
| fusion (bias −4.2) | mild shape change (corr 0.985→0.90, +2.5) AND mild widening (ratio 1.04→1.2, +2); sinus-like P window (+1) | strong shape change (corr < 0.88→0.70, −3.5) or strong widening (> 1.4→1.8, −2), which point to ventricular; early beat (−1.5) |

With these weights, a non-premature beat is called:
- `normal` when its QRS correlation with the neighbours is at least about 0.95, or when its width ratio is below about 1.1 and its correlation is above about 0.73;
- `fusion` when its correlation is about 0.84–0.93 and its width ratio about 1.15–1.4;
- `ventricular` when its correlation is below about 0.72, or when it is clearly wide and has a changed shape.

A beat with normal shape is called supraventricular when it comes at about 0.8 or less of the local RR interval
(or about 0.85 if a long pause follows), unless the next beat is also early. `probe.py` (run with
`python3 run.py probe.py`) prints these decision maps for beats I made up.

## Why I expect it to work
- Ventricular ectopic beats start outside the normal conduction system, so their QRS is wide and differently
  shaped. Comparing each beat with the median of its 20 neighbours picks this up for any patient's baseline.
- Supraventricular ectopic beats have a normal QRS but come early, and reset the sinus node, so a slightly long
  interval follows. Their P wave differs or is hidden in the previous T wave.
- Fusion beats sit between the patient's normal and ventricular beats in shape and width, at about sinus timing.
- Known weak spots:
  - **Atrial fibrillation**: normal beats with random short-then-long intervals will sometimes be called
    supraventricular. The "next beat also early" penalty removes only part of these.
  - **SVEB that is the dominant local rhythm** (frequent atrial ectopy or runs) looks normal next to its
    neighbours and is missed.
  - **Fusion**: I estimate only about 35 fusion beats in the test set, so its F1 depends on a few hits and the
    rule is kept narrow.
  - **Bigeminy**: the neighbour median mixes the two shapes, which blurs the shape cues.

## Dev results (eval_dev.py, 5 of 10 runs used)
| run | change | macro-F1 | N F1 | S F1 | V F1 | F F1 |
|---|---|---|---|---|---|---|
| 1 | first model | 0.4369 | 0.931 | 0.010 | 0.807 | 0 |
| 2 | looser SVEB timing | 0.4373 | 0.931 | 0.011 | 0.807 | 0 |
| 3 | diagnostic: SVEB from prematurity only | 0.4393 | 0.931 | 0.019 | 0.807 | 0 |
| 4 | V also from a pause after the beat and mild widening | 0.3819 | 0.933 | 0.013 | 0.583 | 0 |
| 5 | **final** (run 4's V cues reverted, SVEB bias −3.2) | **0.4373** | 0.931 | 0.011 | 0.807 | 0 |

Final dev confusion matrix (rows true N, S, V, F; columns predicted):
```
N  9730    6    7   0
S  1403    8    8   0
V    17    0   73   0
F     4    0    3   0
```

Notes on the dev set:
- Its 1,419 SVEB beats come almost all from one patient (very likely record 232), whose atrial ectopic beats
  are the main rhythm. Run 3 showed that only about 14 of them come early relative to their neighbours. No
  local timing rule can catch them, so dev SVEB recall says little about the test set. I set the SVEB rule from
  physiology rather than tuning it to dev.
- Dev has only 7 fusion beats, so the fusion rule is untested.
- Run 4 showed that a "pause after the beat" cue for ventricular beats misfires badly in a patient with long
  pauses, so it was removed.
