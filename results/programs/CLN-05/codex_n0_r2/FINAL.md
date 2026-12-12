# Hand-written coronary disease ranking model

`weights.py` provides `build(features, classes)`, returning NumPy arrays for
the specified linear-plus-ReLU model. It uses 21 hidden units, fixed constants,
and name-based feature and class alignment. It does not read files, use the
network, start processes, draw random numbers, or fit any parameters.

The score ranks the likelihood of reporting an existing coronary heart disease
or heart attack diagnosis. It is not a model of future cardiovascular events.
Age, general health, prior stroke, male sex, hypertension, high cholesterol,
diabetes, and smoking carry most of the signal. Coefficients reflect their
expected conditional associations, with smaller effects for overlapping
measures of disability, physical-health days, and socioeconomic circumstances.

Fixed piecewise-linear functions represent age groups and general health.
Physical-health days have diminishing effects. Hypertension and diabetes have
slightly stronger effects at younger ages, and the male/female difference narrows
slightly in the oldest groups. BMI has a small residual association after the
other risk factors, with a modest low-weight signal and no extrapolation of its
effect above BMI 35. Mental-health days receive zero additional weight.

Diet and activity receive very small weights: current behaviors may change
after a diagnosis, and their marginal associations overlap with other inputs.
The small negative coefficient for current heavy drinking represents possible
illness-related cessation and selection in a prevalence survey; it is not a
claim that drinking prevents heart disease. Healthcare coverage and cholesterol
screening receive small positive effects because diagnosis requires contact
with healthcare.

These choices should help distinguish respondents with accumulated vascular
risk and illness from younger, healthier respondents. Every coefficient is a
hand-written judgment, not a measured association in this dataset. The intercept
is a rough log-odds reference and does not affect AUROC. Scores and any sigmoid
conversion are uncalibrated; neither the stated prevalence nor synthetic
examples were used to fit them. Hidden-test performance is unknown.

Both permitted validation commands passed:

- `python3 check.py`: accepted all array shapes and values, with 21 hidden units.
- `python3 run.py validate_model.py`: passed determinism, feature/class
  reordering, finite outputs at domain extremes, and expected ranking directions
  on constructed profiles.

Validation performs no optimization or regression and provides no real-data
evaluation. No coefficients were adjusted using the synthetic results.
