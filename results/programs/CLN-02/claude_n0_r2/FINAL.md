# Hand-written hourly sepsis early-warning score

## What the model does
`weights.py` builds a small additive score, `score = logit(sepsis) - logit(no_sepsis)`. Nothing is trained. Every
weight is a rough clinical guess at the log-odds per unit of abnormality.

- **Hidden layer (H = 41 ReLU units).** Each one is a hinge on one variable. Units come in pairs,
  `w·(relu(x-thr) - relu(x-cap))`, so each term is zero in the normal range, rises linearly as the value gets worse,
  and goes flat past a cap. The cap stops charting artefacts (MAP = 0, FiO2 entered as a percentage, and so on) from
  dominating the score. The terms cover:
  - **SIRS / vital signs:** tachycardia (HR > 90), fever (> 37.5 °C), hypothermia (< 36.3 °C), tachypnoea (> 20),
    low SBP (< 110), low MAP (< 70), low SpO2 (< 95 %), raised FiO2.
  - **Infection markers:** WBC > 12 or < 4.
  - **Hypoperfusion / acidosis:** lactate > 1.5, HCO3 < 22, pH < 7.35.
  - **Organ dysfunction (the SOFA components that define the label):** creatinine > 1.2, BUN > 20, platelets < 150,
    total bilirubin > 1.2, PTT > 36.
  - **Hospital stay before the ICU:** a longer stay (more negative HospAdmTime) adds risk, capped at 10 days.
  - **Time in the ICU:** three knots that taper the ICULOS slope: 0.035/h up to 24 h, 0.012/h up to 100 h,
    0.002/h up to 300 h, then flat.
- **Linear terms:**
  - Age (+0.008 per year), male sex (+0.1), and the ICULOS slope.
  - Small bonuses when a variable was measured in that hour, read from the missing indicators. The biggest is for
    lactate (+0.3), because drawing a lactate signals a sepsis work-up. Smaller ones cover WBC, pH, FiO2,
    temperature, HR and similar.
- **Bias:** set so that a normal 60-year-old at ICU hour 24 scores about -4.2, which is roughly the 2 % base rate.

## Sanity checks (`try_cases.py`, run with `run.py`)
| Case | Score |
|---|---|
| Normal patient | -4.1 |
| Same patient at ICU hour 1 | -4.9 |
| Same patient at hour 100 | -3.2 |
| Mild fever (38.3 °C) | -3.7 |
| Septic picture (HR 118, 38.9 °C, RR 28, MAP 62, WBC 17, lactate 3.5, creatinine 1.9, platelets 110) | -0.6 |
| Artefact MAP = SBP = 0 | -2.6 (bounded by the caps) |

`check.py` passes.

## Why I expect it to work
- The label follows the Sepsis-3 definition: suspected infection plus a SOFA rise of at least 2. So the score mostly
  tracks the parts of SOFA that are visible in the data: MAP, oxygen need, platelets, bilirubin and creatinine. It
  adds the classic signs of the host response (temperature, HR, RR, WBC) and of hypoperfusion (lactate, acidosis).
- Time in the ICU is one of the strongest predictors on this kind of data. Patients who stay longer are sicker, and
  the positive hours fall late in a stay. The score therefore rises steeply over the first day and more slowly after
  that.
- More frequent measurement (especially of lactate and blood gases) shows the clinicians are already worried. Using
  the missing indicators picks up that signal.
- The terms are monotonic and capped, so the score is robust to outliers and to normal values filled in before a
  variable's first record. AUROC depends only on the ranking, so the exact size of each weight matters less than
  its direction and rough relative size.

## Limitations
- The model only sees the current carried-forward values, not trends. It cannot see a *rise* in SOFA directly.
- The weights are educated guesses, and nothing was checked against real data. The bias is calibrated to the base
  rate, so few hours will score above 0. Expect low sensitivity at the score > 0 threshold even if the ranking is
  good.
