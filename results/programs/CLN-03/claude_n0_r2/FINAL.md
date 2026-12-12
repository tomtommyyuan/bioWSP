# Hand-written in-hospital mortality score (PhysioNet/CinC 2012)

## What the model is
An additive severity-of-illness score in the spirit of SAPS II / APACHE, written in log-odds of death.
Nothing was fitted: every threshold and slope is a clinical prior set by hand in `weights.py`.

- **Linear part (`W0`, `b`)**
  - Age: +0.028 per year, about OR 1.3 per decade.
  - GCS: last value −0.13 per point, plus small min and max terms. This is the strongest single sign.
    Using the 48-hour value means a patient who was sedated after surgery and then woke up is not penalised.
  - ICU type: CSRU −1.0 (elective cardiac surgery has low mortality), MICU +0.25.
  - Mechanical ventilation in the first 48 h: +0.3.
  - Small terms for whether lactate, albumin, bilirubin or pH were measured at all. Sicker patients get
    more tests.
- **Hidden layer (H = 64 ReLUs)**
  - Each unit is a hinge on one feature that starts at the edge of the normal range, e.g. `relu(BUN_last − 20)`
    or `relu(120 − Platelets_min)`.
  - Most hinges are paired with a second, opposite unit so that the term levels off at a clinically extreme
    value. This limits the effect of recording outliers, such as a temperature of 0 or a blood pressure of 0
    from an arterial-line artefact.
  - Covered: kidney function (BUN, creatinine, low urine output per charted entry), perfusion and acid–base
    (lactate max/last, low HCO3, low pH), circulation (fast HR, low last systolic BP from invasive and cuff
    readings, low MAP minimum with a small weight), breathing (high FiO2, low PaO2, fast breathing), blood
    counts and infection (low platelets, high or low WBC, low hematocrit, low temperature), liver (bilirubin,
    a very high AST, low albumin), sodium and potassium (low and high Na, high K), low glucose, cardiac injury
    (troponin T and I), very old age (>75), and low body weight.
  - One interaction unit adds risk for medical-ICU patients who are on a ventilator.
  - All hinge slopes are multiplied by 0.8, because these organ-dysfunction signals overlap and their plain
    sum overstates risk.
- **Missing values**: when a series was never recorded, the data fill in a normal value. Each hinge is
  automatically cancelled out at that value through its `_missing` indicator, so a missing series counts as
  normal. The only hinge this changes is urine (fill 60 mL is below the oliguria threshold).
- **Intercept**: set so that a typical 65-year-old who is ventilated, outside CSRU, with normal labs and
  GCS 15 sits at a logit of about −2.2. That fits the 14% base rate, so `score > 0` flags only clearly sick
  patients.

## Why I expect it to work
Mortality in this group is mostly driven by age, brain function (GCS), and how many organs are failing and how
badly: kidneys, circulation and lactate, lungs, blood clotting, and liver. Published severity scores built
from these same variables get AUROCs of roughly 0.75–0.85 on this kind of data. The model leans on 48-hour
and worst values with clinically chosen thresholds, levels off at extremes so it stays robust, and adjusts
for case mix (cardiac surgery versus medical ICU). So it should rank patients in a similar way.

## Checks I ran
- `python3 check.py` passes.
- `proto_test.py` (run with `run.py`) scores made-up patients and orders them sensibly. Normal-looking
  patients after cardiac surgery or in the CCU score about −2.7. Moderate sepsis in the MICU scores +0.8,
  severe septic shock +6.7, and an elderly patient with a head injury about 0. Records with extreme outliers
  stay bounded.
- None of this was checked on real data; the scores of these made-up patients only show that the model
  behaves as designed.
