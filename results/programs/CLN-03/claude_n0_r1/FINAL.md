# Hand-written in-hospital mortality score (PhysioNet/CinC 2012)

## What the model does
A severity-of-illness score in the spirit of SAPS II / APACHE. Each part adds log-odds of death, and all of it goes
into `logits[1]` (`logits[0]` = 0), so the score is the total.

- **Linear terms (W0):** age (+0.03 per year); GCS last value (−0.13 per point) and GCS minimum (−0.04 per point,
  smaller because sedation lowers it); any mechanical ventilation (+0.3); ICU type (CSRU −0.7, CCU −0.1, MICU +0.2,
  SICU 0); urine never charted (+0.2).
- **Hidden layer (64 ReLUs = 32 "clipped ramps"):** each lab or vital sign adds risk only outside its normal range.
  The risk rises linearly up to a stated maximum and then stays flat:
  `total * (clip(x, lo, hi) - lo)/(hi - lo)`, or the mirror image when low values are the bad ones. Each ramp uses
  two ReLUs.
  Variables used: BUN (strongest lab), creatinine, lactate (last and max), HCO3 and pH minimum, bilirubin, AST,
  albumin minimum, platelets minimum, high and low WBC, haematocrit minimum, heart rate, systolic and mean blood
  pressure (invasive and non-invasive), respiratory rate, FiO2, PaO2 minimum, temperature (hypothermia), high and low
  sodium, high potassium, hypoglycaemia, low urine output per charted entry, and troponin-T.
- **Bias:** set so that a typical patient (age 65, GCS 15, a few mild abnormalities) sits a little below the 14% base
  rate. Only stays with clearly high scores come out with score > 0.

## Why I expect it to work
- The variables and directions are the ones that well-validated ICU scores (SAPS II, APACHE II/III, SOFA) are built
  on. In published work on this challenge, GCS, BUN, age, lactate, urine output, ICU type and ventilation were the
  most useful predictors, and they get the largest weights here.
- The clipping does two jobs. It gives zero risk inside the normal range, which is how severity scores assign points.
  It also stops the uncleaned outliers in the challenge files (pH entered as 735, urine of 11,000 mL) from taking
  over the score.
- "Never measured" values are filled with normal values, so they add no risk. That is the right default, because
  tests that were never ordered usually mean a less sick patient.
- Invasive blood-pressure minimums are often artefacts (line flushes read as 0), so for invasive pressure I used the
  last value.

## Checks done
`python3 check.py` passes (H = 64). I scored some made-up patients with `probe.py`:
- healthy 50-year-old in CSRU: −4.05
- typical 65-year-old in SICU: −2.28
- 75-year-old septic MICU patient: +2.80
- 70-year-old in coma (GCS 3): −0.21
- otherwise normal patient with outlier values: −3.05 (the outliers add no risk)

There is no real data, so the AUROC is unknown. My guess is that it lands where SAPS-like scores do on this
challenge, roughly 0.80–0.84.
