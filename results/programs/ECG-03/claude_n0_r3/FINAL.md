# Hand-written MI-statement model

`weights.py` builds a one-hidden-layer model (H = 27 ReLU units). I set every weight by hand from ECG criteria for infarction. Nothing was fitted. The MI score is the sum over the units of (output weight × ReLU activation), plus a small linear term for corrected QT and an intercept. The intercept puts a record with all-median values at a logit of about −1.6, which matches the 25% prevalence.

## Units
1. **Pathological Q / QS detector**, `relu(-Q - r·R - m)`, in II, aVF, III (inferior wall), I, aVL, V5, V6 (lateral wall) and V4 (anterior wall). ECGdeli's "R" is the main QRS deflection whatever its sign, and "Q" is the turning point before it, so one formula covers all three patterns:
   - **qR:** the unit fires when the q is deeper than about 25–30% of R (plus a margin).
   - **QS:** R is negative and there is no initial r (Q ≈ 0), so the unit fires.
   - **rS:** R is negative but there is a real initial r (Q > 0), so the unit stays silent. This keeps the inferior leads in left anterior fascicular block (left axis) from scoring as an inferior infarction.
   
   The inferior leads get the largest weights because inferior MI is the most common MI statement in PTB-XL. Lead III and aVL get smaller weights with larger margins, because isolated Q waves there are often normal.
2. **Anteroseptal QS:** fires when the initial r in V1–V3 is absent or tiny (`relu(c - Q - k·R)`). A separate unit with a negative weight on a positive main deflection in V2 offsets false firing from RBBB R′ waves and early transition.
3. **T-wave inversion** (`relu(-T)`) in I, aVL, II, aVF, III and V2–V6, with moderate weights so that ischaemia without an MI statement does not outrank Q-wave patterns.
4. **ST elevation,** summed over the inferior, anterior and lateral lead groups. The thresholds sit well above the medians and the weights are small, because ECGdeli's ST values are noisy.
5. **Confounders, with negative weights:**
   - **Very wide QRS (> 180 ms in ECGdeli's measure):** LBBB and intraventricular conduction delay produce QS in V1–V3 and lateral T inversion without an infarction.
   - **Sokolow–Lyon LVH voltage** (S in V1 + R in V5 > 3 mV): LVH causes poor r progression and strain T waves.

## Why I expect it to work
Infarction statements, both from cardiologists and from device programs, rest mostly on Q waves and loss of R in the affected leads, followed by ST/T changes. The units encode those criteria directly and make room for the sign convention of this release. They are also built to stay silent for the most common look-alikes: LAFB, LBBB/IVCD, RBBB and LVH.

## What was and wasn't tested
- **Checker:** `check.py` passes.
- **Hand-built cases** (`probe.py`, starting from the median record): the inferior, anteroseptal, anterior and lateral MI patterns score above the median record, LAFB scores at the median, and LBBB, RBBB and LVH are pushed down by their penalty units.
- **Weak spots seen in those cases:**
  - LBBB still scores above the ASMI pattern after its penalty.
  - The pure-QS inferior case scores only modestly.
  - The lateral case scores below zero, though above the median.
- **No real data:** the model has never seen a real record, so I have no estimate of its AUROC on the test set.
- **Accuracy figures at the 0 cut-off are the least reliable.** The intercept and the overall scale are guesses, so the share of records predicted positive could be far from 25%. Ranking (AUROC) should hold up better.
