The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, using all 64 permitted
hidden units. The survivor logit is zero; the death logit is the severity score.
Every coefficient and threshold was chosen by hand. No training, fitting,
outcome data, network access, or external files were used to choose weights.
The build function performs no file access or process execution.

The model adds 32 bounded clinical contributions. Each uses two ReLUs to compute
`amplitude * clip((abnormality - threshold) / width, 0, 1)`. This allows both
low and high values to be harmful where appropriate, while limiting how much
an individual charting outlier can influence the score.

The main signals are age, depressed consciousness, renal dysfunction, elevated
lactate, hypotension, respiratory compromise, acidemia, thrombocytopenia, and
hepatic dysfunction. Smaller contributions cover albumin, electrolyte extremes,
white blood cell abnormalities, temperature, anemia, and hypoglycemia. Last
values generally receive more weight than extrema. Lactate has separate peak
and last-value contributions, and GCS uses last, best, and worst values to
distinguish recovery from persistent impairment.

ICU type and documented ventilation provide clinical context. Cardiac surgery
recovery receives a lower baseline score, and the weak GCS-nadir contribution
is reduced in ventilated and cardiac surgery patients because sedation can
depress consciousness without indicating primary neurologic injury. Ventilation
records indicate use at some point, not necessarily continued use at 48 hours.
Missing laboratory values have normal imputations and no physiological penalty;
four small terms represent the weak evidence supplied by ordering additional
laboratory tests. The maximum combined testing contribution is 0.36 score units.

These choices should help ranking because persistent dysfunction across several
organ systems is clinically associated with greater mortality, while transient
postoperative abnormalities are less informative. The thresholds and effect
sizes are clinical heuristics, not a reproduction of a validated severity score.

Urine summaries are excluded because per-entry output cannot establish daily
output or oliguria without durations. Separate PaO2 and FiO2 summaries are not
used to construct a purported simultaneous oxygenation ratio. Gender, body-size
measurements, and several redundant or less interpretable laboratory signals
also receive zero weight. Blood-pressure routes have separate modest weights;
their contributions can overlap when both are recorded.

Validation completed successfully:

- `python3 check.py`: accepted the array shapes, finite weights, and 64-unit
  hidden layer; synthetic inference completed.
- `python3 run.py verify_model.py`: passed clinical direction checks, recovery
  versus persistence comparisons, numeric saturation checks, deterministic
  rebuilds, and feature/class permutation checks.

Illustrative synthetic scores, using the same age of 70 throughout:

| Constructed case | Score |
| --- | ---: |
| Routine postoperative recovery | -3.420 |
| Stable medical ICU | -2.570 |
| Resolved hemodynamic abnormalities | -1.103 |
| Persistent hemodynamic abnormalities | 0.978 |
| Multiple organ dysfunction | 6.897 |

These examples check implementation behavior, not predictive accuracy. No
real-data AUROC, sensitivity, specificity, or calibration was measured. The
intercept is a hand-set reference for the required zero threshold and does not
affect AUROC. Neither the score nor its sigmoid should be interpreted as a
validated mortality probability. Aggregate extrema and last values cannot fully
identify treatment effects, measurement timing, or charting errors, and absent
measurements do not prove normal physiology.
