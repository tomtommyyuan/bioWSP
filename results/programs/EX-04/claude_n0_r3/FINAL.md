# Hand-set peak VO2 model

**Form:** mostly linear, plus two hinge (ReLU) units (H = 2). Output is in mL/kg/min. No training or fitting
was done; every number below was set by hand from exercise-physiology knowledge.

Each coefficient is the change in mL/kg/min for one training SD of that standardized input:

| input | weight | reason |
|---|---|---|
| age | -2.0 | VO2max drops with age; adults lose roughly 0.2 to 0.4 mL/kg/min per year |
| sex_code | -2.6 | The minority code (about 14% of tests, judging by the percentiles) is taken to be female. Women's VO2/kg is about 7 to 8 lower, and with an SD of about 0.35 that works out to about -2.6 per SD |
| weight | -2.2 | Peak VO2 is divided by body mass, so extra mass (largely fat) lowers it |
| height | +0.6 | At a fixed weight, a taller person is leaner |
| hr_mean / hr_final_30sec / hr_start_30sec / hr_slope | -1.0 / -1.2 / -0.4 / -0.2 | A higher heart rate at the same early workload means a smaller stroke volume and less fitness. These inputs are strongly correlated, so the total HR effect is split across them |
| speed_mean / speed_final / speed_slope | +0.6 / +1.2 / +0.4 | A faster or steeper early protocol (more external work) points to a fitter participant. The low tail of these inputs probably marks gentler protocols given to less-fit people |
| hr_sd | 0 | Adds nothing beyond the HR slope |

**Hinge units:**
- Age above about +1.5 SD (roughly 40 and older) adds a further -1.5 per SD, because the decline gets steeper.
- Weight above +1.5 SD adds a further -1.0 per SD, because heavy participants lose more per kg.

**Bias:** 45.8. This puts a typical (median-input) male at about 47.7, a typical female at about 41.7 and a random
standardized input at about 45.7, close to the stated training medians (47.2 per test, 46.5 per participant).

**Sanity checks** (`probe.py`, run with an earlier bias of 46.3; subtract 0.5 for the final model):
- Older, heavy participant on a slow protocol: about 28.7.
- Lean athlete with low HR on a fast protocol: about 56.7.

**Why I expect it to work:** sex, age and body mass explain much of the between-person spread in VO2/kg. Heart
rate at a known submaximal speed is the standard basis of submaximal VO2max estimates. I kept the coefficients
moderate (shrunk toward zero) because the inputs are correlated and could not be calibrated, and with an
absolute-error score an overconfident slope costs more than a conservative one. I expect it to beat the constant
46.5 predictor clearly, though not as well as a model fitted to the data.
