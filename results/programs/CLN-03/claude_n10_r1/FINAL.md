# Hand-written in-hospital mortality score (PhysioNet/CinC 2012)

## What the model does
`weights.py` builds a severity score in the style of SAPS/APACHE. Every weight is a log-odds "point" that I set by hand
from what is known about critical care. Nothing was trained or fitted. All weights go into `logits[1]` and
`logits[0]` stays 0, so the score equals `logits[1]`.

**Linear terms (W0):** these inputs are bounded and roughly monotone.
- Age: +0.05 per year.
- ICU type, compared with MICU: CSRU −0.8 (elective cardiac surgery has low mortality), CCU −0.3, SICU −0.1.
- Mechanical ventilation at any time in the 48 h: +0.35 (the weight sits on `MechVent_missing` as −0.35).
- GCS_min: −0.03 per point.

**Hidden ReLU layer (52 units):** each unit measures how far a vital sign or lab value goes past a normal threshold,
in the bad direction: `relu(±(x − t))`. Most terms have a cap: a second unit with the opposite weight flattens the
term beyond a set distance, so charting outliers (wrong units, artefacts, values like −17.8 °C or a pH of 0.7) can
only add a bounded amount. The terms are:
- **Neurological:** the GCS deficit at 48 h, `15 − GCS_last`, at 0.24 per point. In CSRU patients it is reduced by
  5 points, because a low GCS after cardiac surgery is mostly sedation.
- **Renal:** BUN_last above 20; Creatinine_last above 1.5; a low largest single charted urine entry (Urine_max below
  500 mL, which marks oliguria).
- **Perfusion and acid–base:** Lactate max and last above 2; HCO3_min below 21; pH_min below 7.32.
- **Circulation:** HR max and last high; invasive and non-invasive systolic BP at 48 h below 100.
- **Temperature:** hypothermia, Temp_min below 36.
- **Liver and coagulation:** platelets below 120; bilirubin above 1.2; AST above 80; albumin below 3.2.
- **Inflammation:** WBC high or low.
- **Electrolytes:** Na_last above 145; Na_min below 133; K_max above 5.5.
- **Respiratory:** FiO2 at 48 h above 0.45; low PaO2; low SaO2; high respiratory rate.
- **Other:** TroponinT; anaemia (low HCT); hyperglycaemia and hypoglycaemia.

Missing values take normal defaults, so a variable that was never recorded adds nothing.

## Why I expect it to work
Mortality in the ICU follows organ dysfunction and physiological derangement, plus age and the reason for admission.
SAPS-II and APACHE use the same structure and reach AUROC of about 0.80 to 0.85. Thresholds with caps make the score
monotone in severity and robust to the unclean data. The last measured values ("still deranged at 48 h") get extra
weight, because a stay where things did not get better carries more risk.

## Dev results (set B, 4,000 stays)
I ran `eval_dev.py` 7 times out of 10. Each run tested one or two changes chosen from clinical reasoning, not a search.

| run | change | AUROC |
|---|---|---|
| 1 | initial model | 0.8195 |
| 2 | GCS weight 0.12→0.16, lower bias | 0.8244 |
| 3 | age 0.035→0.045, GCS 0.16→0.20 | 0.8289 |
| 4 | BUN 0.02→0.03 | 0.8297 |
| 5 | oliguria term: Urine_max threshold 200→300, weight 0.003→0.004 | 0.8320 |
| 6 | Urine_max 400 / 0.005, GCS 0.24 | 0.8367 |
| 7 | Urine_max 500, age 0.05 (**final**) | **0.8371** |

Final dev scores: AUROC 0.8371, accuracy 0.796, sensitivity 0.694, specificity 0.813, predicted positive 25.9%. The
bias puts the score > 0 cut-off above the 14% death rate, so the model flags more stays than die. This does not affect
AUROC. I stopped once the gains had flattened, to avoid tuning to the dev set. All the adjustments were coarse changes
in the strength of a few well-known predictors (GCS, age, BUN, urine output), so I expect the test AUROC on set C to
be close to the dev AUROC, perhaps a little lower.

`probe.py` is a helper that scores hand-built example patients with `python3 run.py probe.py`. It is not part of the
model.
