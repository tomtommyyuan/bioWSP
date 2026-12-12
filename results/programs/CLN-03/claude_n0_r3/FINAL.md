# Final model: hand-written severity score (PhysioNet 2012 in-hospital mortality)

`weights.py` builds the model. It has a hidden layer of 57 ReLU units, and every weight was set by hand. The score is a sum of
per-variable risk contributions, roughly on the log-odds scale, in the style of SAPS/APACHE.

## Structure
- **Linear terms (W0)**, used only for bounded inputs:
  - Age: +0.03 per year, about 1.35× the odds per decade.
  - GCS_last: −0.13 per point. GCS_min: −0.03 per point. Together, a GCS of 3 instead of 15 adds about 1.9 logits.
  - Mechanical ventilation at any time: +0.4.
  - ICU type: CSRU −1.1 (elective cardiac surgery has low mortality), CCU −0.2, MICU +0.2, SICU 0.
  - Never having lactate, albumin or bilirubin measured: a small negative weight, because a less acute patient gets
    fewer tests.
- **Clamped piecewise-linear curves (hidden layer)**: each curve is
  `y0 + Σ d_k·relu(x − t_k)` on a single feature. It is flat beyond its outer knots, so extreme or erroneous values
  cannot push the score without limit. Each curve is zero at the "never recorded" default value, so a missing
  variable adds nothing. The curves are:
  - Renal/metabolic: BUN_last up to +1.0 at 100 or more. Low Urine_max per charted entry (oliguria) up to +0.8.
    Urine_last = 0 adds +0.3. Lactate_last up to +1.4 and Lactate_max up to +0.3. HCO3_last below 22 up to +0.7.
    pH_min below 7.33 up to +0.7. Na_last is U-shaped (hypernatraemia up to +0.7, hyponatraemia +0.3).
    Creatinine_max adds a little.
  - Blood, liver and nutrition: WBC_last is U-shaped (leukopenia or leukocytosis, +0.6 each). Low Platelets_min up
    to +0.7. Bilirubin_max up to +0.85. AST_max up to +0.35. Low Albumin_min up to +0.7.
  - Circulation: HR_last of 130 or more adds +0.6. Low invasive and low non-invasive SysABP_last each add up to
    +0.6. Hypothermia (Temp_min) up to +0.6.
  - Breathing: FiO2_last still at 0.8 or above adds +0.5. PaO2_min below 70 up to +0.4. RespRate_last of 35 or more
    adds +0.45.
  - Implausible values: pH below about 6.7 and temperature below about 25 °C are treated as charting errors, and the
    curve drops back to zero there.
- The intercept is −2.3, which gives a typical, otherwise normal 65-year-old MICU patient about 9%. Only the ranking
  affects AUROC. Because the threshold is score > 0, the model will flag only clearly high-risk patients, so
  sensitivity at that threshold will be modest and specificity high.

## Why I expect it to work
The model uses the variables that the 2012 challenge entries and the SAPS/APACHE scores found most predictive: level
of consciousness, age, urea, urine output, lactate and acidosis, ventilation, ICU type, bilirubin, albumin, sodium,
white cell count, platelets, heart rate, blood pressure and temperature. The curve shapes (U-shaped where both
extremes are dangerous, saturating elsewhere) and the rough effect sizes follow published severity scores. It favours
values from late in the 48-hour window (the `_last` values) so that it rewards patients who are recovering. The
clamping and the missing-value design make it robust to outliers and to the many variables that were never recorded.
A hand-set SAPS-like score usually reaches about 0.75–0.82 AUROC on this task. Because I could not fit anything,
the weights are educated guesses: correlated sick-patient signals such as lactate, pH and HCO3 may be counted more
than once, and urine output can only be approximated from per-entry values.

I checked it with `python3 check.py`, which passed with W0 (2, 159) and H = 57. With `try_cases.py` I scored some
patients I made up. The ranking came out as expected: a healthy 40-year-old in the CCU at 3%, a post-CABG patient in
the CSRU at 8%, an older head-bleed patient with GCS 5 at 49%, a septic-shock patient at over 99%, and a patient
whose values were all outliers stayed bounded.
