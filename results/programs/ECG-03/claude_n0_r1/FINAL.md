# Hand-written MI-statement scorer

`weights.py` builds a one-hidden-layer model (H = 51) where every weight is set by hand. Nothing was fitted.
The score adds up clinical evidence for infarction. Each piece of evidence is a hidden unit of the form
`min(relu((a·x + c)/scale), cap)`. The cap is made from two ReLUs, `relu(z) - relu(z - cap)`, so that no
single extreme measurement can dominate. A few linear terms sit on top.

## Evidence units (positive weight)
- **Pathological Q / QS in the inferior leads (II, aVF, III):** `-Q - 0.25·R - c > 0`. When R (the main
  deflection) is positive, this is the rule "q deeper than a quarter of R and deeper than about 0.04 mV".
  When the main deflection is negative, the release's "Q" is the initial r wave. An rS complex (r present,
  typical of left anterior fascicular block (LAFB) or left axis) then stays off, and a QS complex (no r)
  switches on. III gets less weight because an isolated Q in III is a common normal variant.
- **Anterior / anteroseptal:** loss of the initial r wave in V1, V2 and V3. In these S-dominant leads the "Q"
  value is that r wave, with medians of 0.13, 0.26 and 0.16 mV. A joint V1+V2 unit marks QS in V1–V2, a
  q-wave unit covers V4, and a unit for an S-dominant V4 marks poor R-wave progression.
- **Lateral Q waves:** in I, aVL, V5 and V6, with the same Q/R rule as the inferior leads.
- **T-wave inversion:** in I, II, III, aVF, aVL and V2–V6. V2–V4 get the most weight, the leads where
  inversion is used least in normal variants.
- **ST elevation:** small weights in V2–V4, the inferior leads and I/aVL. A missing ST value is replaced by
  the median, which leaves these units off.
- **Linear terms:** wider QRS (+), lower R in I, V5 and V6 (loss of lateral forces, +), and left axis
  deviation (+, linked to inferior MI).

## Penalty units (negative weight) for patterns that mimic infarction
- **Left bundle branch block (LBBB)-like:** a very wide QRS together with a deep negative V1. This pattern
  produces QS in V1–V3 and discordant ST/T changes without any infarction.
- **Left ventricular hypertrophy (LVH) voltage:** a Sokolow-like sum of the S depth in V1 or V2 and the R
  in V5, which explains strain-type T inversion and ST elevation in V1–V3. A small linear term also counts
  a deep S in V1 against MI.

## Checks
- `python3 check.py` passes.
- `probe.py` scores some hand-made prototype records built on the training medians from TASK.md:

| prototype | score |
|---|---|
| typical normal ECG | -1.6 to -1.9 |
| LVH with strain | -2.7 |
| LBBB | -1.3 |
| LAFB (rS inferior) | -1.4 |
| RBBB | -0.6 |
| inferior QS | -0.4 |
| ischemic T only | 0.0 |
| anteroseptal QS | +0.5 |
| old inferior MI | +0.8 |
| extensive anterior MI | +4.4 |

  These are only consistency checks on records I built myself, not an estimate of real performance.

## Why it should work, and its limits
The PTB-XL MI statements are mostly inferior and anteroseptal infarctions, old ones included. Their main
signs are Q waves, QS complexes and lost r waves, which these units measure directly. T inversion and ST
elevation add further evidence. I expect a test AUROC of roughly 0.75–0.85. The known weak spots:
- The thresholds are guesses about ECGdeli's own scale, and none of them has been checked against data.
- Age is a strong predictor in this dataset and is not available.
- Ischemic ST/T changes without an MI statement will produce false positives.
- Infarctions shown only by subtle QRS changes will be missed.
- The bias (-1.6 on a median record) only shifts the 0 threshold, so it affects accuracy, sensitivity and
  specificity but not AUROC.
