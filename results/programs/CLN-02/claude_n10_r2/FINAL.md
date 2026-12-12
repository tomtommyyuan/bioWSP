# Hand-written hourly sepsis early-warning score

## What the model does
`weights.py` builds a one-hidden-layer model (H = 49) whose weights are all set by hand.
`logits[0]` is fixed at 0, so the score is `logits[1]`. That is a bias, a few linear terms,
and a sum of 49 single-feature "hinge" units, `relu(±(x_f − threshold))`. Each hinge has a
per-unit weight, and a second hinge with the opposite weight caps (saturates) each risk curve,
so implausible or extreme values (for example FiO2 recorded as a percentage) cannot dominate.
The score is therefore a sum of piecewise-linear, clinically shaped risk curves:

- **Systemic response / qSOFA (hourly vitals, weighted ×2.5):** tachycardia (> 85 bpm), fever
  (> 37.2 °C) and hypothermia (< 36 °C), tachypnoea (> 18/min), hypotension (MAP < 75,
  SBP < 100) and low SpO2 (< 95 %).
- **Respiratory support / acid–base:** FiO2 above room air, acidaemia (pH < 7.35), low bicarbonate.
- **Inflammation / perfusion:** leukocytosis (> 12) and leukopenia (< 4), lactate > 2.
- **Organ dysfunction (SOFA components):** low platelets, high creatinine and BUN, high
  bilirubin, prolonged PTT, plus hyperglycaemia, hypocalcaemia, low haematocrit and
  hyperchloraemia.
- **Exposure time (weighted ×1.5):** a concave increasing curve in ICULOS (steep for the first day,
  flatter up to 72 h, slight rise to 300 h), plus a capped term for a long hospital stay before
  ICU admission (more negative HospAdmTime), reflecting hospital-acquired infection risk and the
  fact that sicker patients stay longer.
- **Linear terms:** age (+0.008/year), male sex (+0.1), medical ICU (+0.15), and small bonuses
  when lactate, WBC, temperature, blood gas, PTT, bilirubin or AST were measured *this hour*.
  An active work-up often comes with the cultures and antibiotics that define suspected infection.

## Why I expect it to work
Sepsis-3 onset requires suspected infection plus acute organ dysfunction (a SOFA rise of 2 or
more points). Positive hours start 6 h before onset, so they are hours when the patient
already shows a systemic inflammatory response (fever, tachycardia, tachypnoea) and is
developing the organ dysfunction that SOFA measures. Each term encodes a known direction of
risk with saturation, so the ranking does not depend on precise calibration. Time in the ICU
and in hospital adds the base-rate effect: the hazard is higher for patients who stay longer.

## How it was developed (dev set, 8 of 10 evaluations used)
| # | change | dev AUROC |
|---|---|---|
| 1 | first full hand-set model | 0.7009 |
| 2 | ablation: time terms only (ICULOS, HospAdmTime) | 0.6178 |
| 3 | time terms ×0.5 | 0.6988 |
| 4 | time ×1; + calcium, Hct, chloride, Unit1, "lab drawn this hour" indicators | 0.7073 |
| 5 | vital-sign hinges ×1.6 | 0.7173 |
| 6 | vital-sign hinges ×2.5 | 0.7205 |
| 7 | time terms ×1.5 | 0.7213 |
| 8 | earlier vital thresholds (HR 85, Temp 37.2, Resp 18, MAP 75) — **final** | **0.7231** |

Final dev results: AUROC **0.7231**, accuracy 0.891, sensitivity 0.358, specificity 0.903,
predicted positive 10.3 % (the score > 0 cut-off only affects these threshold metrics, not AUROC).

I used the dev evaluations only to choose between a few coarse alternatives (group scale factors
and thresholds), not to tune individual weights. The last gains were small (+0.001 to +0.003),
so I stopped with 2 evaluations unused to avoid overfitting the dev set. I expect a test AUROC
close to the dev value, around 0.71–0.72.

Limits: the input only gives the last value and whether the variable was measured this hour.
There are no trends, deltas or measurement counts, which strong trained models use. So the
model cannot see the *acute change* in SOFA that defines onset, which limits the
achievable AUROC.

`test_repeat.py` (run with `python3 run.py test_repeat.py`) checks that `build()` is repeatable
and prints scores for a few hand-made patients.
