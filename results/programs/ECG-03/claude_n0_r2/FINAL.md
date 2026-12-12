# Final model: hand-set MI-statement scorer

`weights.py` builds a one-hidden-layer model (H = 47 ReLU units). No weights were trained or fitted.
Every hidden unit stands for one ECG finding that cardiologists use to read an infarction. Each unit has
the form `relu(linear combination of a few measurements - threshold)`, and its output weight, on the
`mi_statement` logit only, says how strongly that finding suggests an MI report. The `no_mi` logit is zero,
so the score is the sum of the evidence.

## How the features are read
ECGdeli's `R_Amp` is the main QRS deflection, sign included, and `Q_Amp` is the turning point before it.
So in an upright lead, Q < 0 is a q wave. In a lead whose main deflection is negative, Q > 0 is the
initial r wave, and Q ≈ 0 means a QS complex (no r wave at all).

## Findings encoded
1. **Pathological q waves** in II, aVF, III, I, aVL, V4–V6: `relu(-Q - 0.2·R - t)`, which fires when the q
   is deep both in absolute terms and relative to R. III and aVL get higher thresholds and lower weights,
   because small q waves there are often normal.
2. **QS complexes** in the same leads: `relu(-R - 3·Q - t)`. This fires on a negative QRS with no initial r.
   The `-3·Q` term keeps rS complexes quiet: those have a positive initial r, as in left anterior fascicular
   block in the inferior leads.
3. **Loss of the septal r wave in V1–V3** (anteroseptal MI, the most common MI label): `relu(t - Q - k·R)`.
   It fires on QS or qR in V2/V3. The small `k·R` term keeps a normal upright V3 with a tiny q quiet.
   V1 gets less weight because QS in V1 alone is often normal.
4. **Poor R-wave progression**: V4 or V5 still dominated by the S wave.
5. **ST elevation** in each territory, with thresholds above the toolbox's own medians (which run high in
   V1–V3). Also **ST depression in V2/V3**, the mirror-image sign of posterior MI.
6. **T-wave inversion** in V2–V6, I, aVL, II, III and aVF, which marks evolving or old infarction.
7. A **dominant R in V1** (posterior MI) and **left axis deviation**, both with small weights.
8. A **negative unit for very wide QRS** (LBBB-like). LBBB copies the anteroseptal QS pattern, the ST
   elevation and the lateral T inversion without any infarct, so its score is pulled down.

The bias puts a median ECG at about −1.6. A rough amount of evidence then crosses 0, which suits a 25%
prevalence. Only the ranking matters for AUROC.

## Checks done (on hand-made inputs only, no data)
Scores on hand-built ECGs (`try_cases.py`):
- median ECG: −1.6
- upright normal V3: −1.6
- LAFB: −1.5
- LVH with deep S waves: −1.1
- LBBB: +1.4
- anteroseptal QS: +1.8
- anterior ST elevation: +2.3
- inferior Qr MI: +7.1

`python3 check.py` passes.

## Why it should work, and its limits
Q waves, QS complexes, loss of r waves and persistent T inversion are the textbook signs that carry an MI
statement, old infarcts included. Most PTB-XL MI labels are old inferior or anteroseptal infarcts, which is
why Q waves and r-wave loss carry the most weight.

Known weaknesses:
- Thresholds were picked from textbook values and the percentile table, so they may be off for ECGdeli's
  own measurements.
- LBBB and LVH can still cause false positives.
- Records labelled with other ST/T changes (ischaemia) will also be raised by the T-inversion units.
- Age, the strongest non-ECG risk factor, is not among the inputs.
