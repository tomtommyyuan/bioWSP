# Hand-written atrial fibrillation detector

`weights.py` implements `build(features, classes)` using NumPy. It returns the
specified two-logit model with 34 ReLU hidden units. Every coefficient is a
hand-written constant or follows directly from those constants and the supplied
feature/class names. There is no training, fitting, data access, randomness,
network access, or process execution inside `build()`.

## How the score works

The other-rhythm logit is zero. The AF logit starts at -4.5 and adds 17 bounded
contributions. Each contribution uses two ReLU units to implement a clipped
linear ramp. Bounding the contributions limits the influence of extreme feature
values. The resulting score is a ranking score, not a calibrated probability.

The main positive evidence is widespread RR irregularity: elevated RR
coefficient of variation, normalized RMSSD, pNN50, pNN20, and RR histogram
entropy. Median absolute deviation adds robust evidence that the irregularity
affects many beats. Its contribution uses `rr_mad_ms - 0.04 * rr_mean_ms`,
an affine margin above a rate-dependent floor, rather than an exact ratio.

Several deductions address competing explanations:

- A low turning-point ratio and small RMSSD relative to RR standard deviation
  suggest smooth variation, as in respiratory sinus arrhythmia.
- Very high turning-point ratios and RMSSD approaching twice the standard
  deviation suggest alternating intervals, as in bigeminy.
- Large standard deviation with small median absolute deviation suggests sparse
  ectopic beats or detection errors.
- Low histogram entropy relative to interval dispersion suggests concentration
  in a few interval lengths, as can occur with repeating ectopy or variable
  conduction. Histogram entropy alone does not measure temporal randomness.
- Reproducible, larger pre-beat waveforms modestly lower the score, providing
  supporting evidence of organized atrial activation.
- Extremely high RR variability receives a small, bounded deduction because
  detection errors can cause it.

Beat count and median RR have no direct weights. Heart rate alone does not
identify AF. Windows with median-imputed measurements receive the score of
those measurements; a missing signal is not taken as evidence of another rhythm.

## Rationale and limitations

AF commonly produces irregular ventricular timing and lacks consistent sinus
P waves. Combining robust spread, successive changes, interval diversity, and
turning points should help distinguish that pattern from regular rhythms,
smooth sinus variability, and periodic ectopy. The waveform evidence has
smaller weights because uncalibrated gain, overlapping T waves, flutter waves,
and noise can confound it.

The available summary measurements cannot reliably separate every case of AF,
variable-conduction flutter, frequent ectopy, noise, or a window containing a
rhythm transition. Some genuine AF can have modest variability or organized
pre-beat signal. The thresholds and zero-score operating point are heuristic,
and neither discrimination nor calibration has been measured on real data.

## Validation

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  execution checks: `W0` is `(2, 14)` and the hidden layer has 34 units.
- `python3 run.py synthetic_checks.py` passed deterministic reconstruction,
  feature/class reordering, finite extreme-input scores, and basic directional
  checks on hand-specified rhythm examples.
- Illustrative scores were 4.0143 for clear AF-like irregularity, 0.3832 for
  modest AF-like irregularity, -8.1302 for regular sinus rhythm, and -3.1265
  for near-alternating RR intervals.

The synthetic checks did not fit or select weights and do not estimate AUPRC,
AUROC, or clinical performance. No real windows or hidden-test feedback were used.
